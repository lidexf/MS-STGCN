import numpy as np
import pywt
from torch.utils.data import Subset
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import multiprocessing
import time

#%%

def modwt_reconstruct(X, wavelet='db4', level=3):
    T, N,F = X.shape
    reconstructed_signals = np.zeros((T,N, level+1))#[T,N,F] F对应小波分解频率
    for i in range(N):
        coeffs = pywt.wavedec(X[:,i,0], wavelet, level=level)
        for j in range(level+1):#过滤掉最高频的信号
            coeffs_for_reconstruction = [np.zeros_like(c) if k != j else coeffs[k] for k, c in enumerate(coeffs)]
            reconstructed_signal = pywt.waverec(coeffs_for_reconstruction, wavelet)
            if len(reconstructed_signal) < T:
                reconstructed_signal = np.pad(reconstructed_signal, (0, T - len(reconstructed_signal)), 'edge')#0代表在数组 前端（左侧）填充的元素数量，T - len(reconstructed_signal)代表在数组右侧填充的数量，edge使用最后一个值进行填充。

            reconstructed_signals[:, i,j] = reconstructed_signal[:T]#[T,N,F]
    X_out= np.concatenate((reconstructed_signals,X),axis=-1)

    return X_out


        
class GraphDataset3(Dataset):
    def __init__(self, wavelet_file, decomposition_sequence,future_sequence):
        """
        :param wavelet_file: 预计算的小波特征文件路径
        :param data_seq: 原始时间序列数据 [T, N, 1]，用于提取 y
        :param future_sequence: 未来预测步长
        """
        self.X_transformed = torch.tensor(np.load(wavelet_file)['wavelet_data'], dtype=torch.float32)  # 直接加载小波数据
        self.Y = torch.tensor(np.load(wavelet_file)['target'], dtype=torch.float32)  # 直接
        self.TE = torch.tensor(np.load(wavelet_file)['TE'], dtype=torch.float32)  # 直接
        self.future_sequence = future_sequence
        self.samples = self.X_transformed.shape[0]
        self.decomposition_sequence=decomposition_sequence
        print(f"Loaded precomputed wavelet features from {wavelet_file}, total samples: {self.samples}")

    def __len__(self):
        return self.samples

    def __getitem__(self, idx):
        X = self.X_transformed[idx][:,:,:].permute(1, 2, 0)  #[T,N,F]-> [N, F, 12] [4:28,:,:]
        y = self.Y[idx].permute(1,0)#[T,N]->[N,T]
        te= self.TE[idx][:,:,:]#[T,N,2]
        return X, y,te



def original_load_data3(batch_size,decomposition_sequence, future_sequence,train_file,val_file,test_file):
    
    train_dataset = GraphDataset3(train_file,decomposition_sequence, future_sequence)
    val_dataset = GraphDataset3(val_file,decomposition_sequence,future_sequence)
    test_dataset = GraphDataset3(test_file,decomposition_sequence,future_sequence)
    
    mean=np.load(train_file)['mean']
    std=np.load(train_file)['std']
    
    # **调整 num_workers，优化数据加载**
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=10, pin_memory=True,prefetch_factor=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True, num_workers=10, pin_memory=True,prefetch_factor=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=10, pin_memory=True,prefetch_factor=4)


    return train_loader, val_loader, test_loader, mean, std



class w_transform_GraphDataset():
    def __init__(self, data_seq, num_of_hours,future_sequence):
        self.data_seq = data_seq  # 直接传入已经加载的数据
        self.historical_sequence = num_of_hours * 12  # 假设每小时12个点
        self.future_sequence = future_sequence
        self.num_samples = self.data_seq.shape[0] - self.historical_sequence - self.future_sequence + 1
        self.num_nodes = self.data_seq.shape[1]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 加载历史和未来的片段
        X = self.data_seq[idx:idx + self.historical_sequence]
        y = self.data_seq[idx + self.historical_sequence:idx + self.historical_sequence + self.future_sequence]

        X = X[:,:,:].transpose(1, 2, 0)  # [T,N,F]->[N, F, T]
        y = y[:,:,0].transpose(1, 0)  # [T,N, F] -> [T, N]->[N,T]

        X = torch.tensor(X, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32)

        return X, y
        
        
def w_transform_load_data(graph_signal_matrix_filename,num_of_hours, batch_size,future_sequence):
    # 读取原始数据
    data_seq = np.load(graph_signal_matrix_filename)['data'][:,:,0]  # 仅保留流量数据
    data_seq = np.expand_dims(data_seq, axis=-1)#[T,N,1]
    #%% 数据集划分----41天训练集/8天验证集/10天测试集
    train_size = int(data_seq.shape[0]*0.7)
    val_size = int(data_seq.shape[0]*0.15)


    train_data = data_seq[:train_size]
    val_data = data_seq[train_size:train_size+val_size]
    test_data = data_seq[train_size+val_size:]
    #%% 分别对训练数据集和验证数据集做异常数据处理，测试集作为对比数据不做异常值处理


    mean = train_data.mean()
    std = train_data.std()
    
    train_data_adjust = (train_data-mean)/std
    val_data_adjust = (val_data-mean)/std
    test_data_adjust = (test_data-mean)/std

    #%% 生成每个数据集的样本数据和标签数据
    train_dataset = w_transform_GraphDataset(train_data_adjust,num_of_hours,future_sequence)
    val_dataset= w_transform_GraphDataset(val_data_adjust,num_of_hours,future_sequence)
    test_dataset = w_transform_GraphDataset(test_data_adjust,num_of_hours,future_sequence)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, mean, std



def load_data_merge(graph_signal_matrix_filename,num_of_hours, batch_size,future_sequence):
    # 读取原始数据
    data_seq = np.load(graph_signal_matrix_filename)['data'][:,:,0]  # 仅保留流量数据
    data_seq = np.expand_dims(data_seq, axis=-1)#[T,N,1]
    #%% 数据集划分----41天训练集/8天验证集/10天测试集
    train_size = int(data_seq.shape[0]*0.7)
    val_size = int(data_seq.shape[0]*0.15)


    train_data = data_seq[:train_size]
    val_data = data_seq[train_size:train_size+val_size]
    test_data = data_seq[train_size+val_size:]
    #%% 分别对训练数据集和验证数据集做异常数据处理，测试集作为对比数据不做异常值处理
    train_data_correct = zero_processing(train_data)
    #val_data_correct = zero_processing(val_data)
    

    mean = train_data_correct.mean()
    std = train_data_correct.std()
    
    train_data_adjust = (train_data_correct-mean)/std
    val_data_adjust = (val_data-mean)/std
    test_data_adjust = (test_data-mean)/std

    #%% 对三个数据集的X进行3级小波分解 
    train_data_adjust_wave = modwt_reconstruct(train_data_adjust, wavelet='db4', level=3)
    val_data_adjust_wave = modwt_reconstruct(val_data_adjust, wavelet='db4', level=3)
    test_data_adjust_wave = modwt_reconstruct(test_data_adjust, wavelet='db4', level=3)
    
    #%% 生成每个数据集的样本数据和标签数据
    train_dataset = GraphDataset(train_data_adjust_wave,num_of_hours,future_sequence)
    val_dataset= GraphDataset(val_data_adjust_wave,num_of_hours,future_sequence)
    test_dataset = GraphDataset(test_data_adjust_wave,num_of_hours,future_sequence)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader,mean,std




def original_load_data(graph_signal_matrix_filename,num_of_hours, batch_size,future_sequence):
    # 读取原始数据
    data_seq = np.load(graph_signal_matrix_filename)['data'][:,:,0]  # 仅保留流量数据
    data_seq = np.expand_dims(data_seq, axis=-1)#[T,N,1]
    #%% 数据集划分----41天训练集/8天验证集/10天测试集
    train_size = int(data_seq.shape[0]*0.7)
    val_size = int(data_seq.shape[0]*0.15)


    train_data = data_seq[:train_size]
    val_data = data_seq[train_size:train_size+val_size]
    test_data = data_seq[train_size+val_size:]
    #%% 分别对训练数据集和验证数据集做异常数据处理，测试集作为对比数据不做异常值处理


    mean = train_data.mean()
    std = train_data.std()
    
    train_data_adjust = (train_data-mean)/std
    val_data_adjust = (val_data-mean)/std
    test_data_adjust = (test_data-mean)/std

    #%% 对三个数据集的X进行3级小波分解 
    train_data_adjust_wave = modwt_reconstruct(train_data_adjust, wavelet='db4', level=3)
    val_data_adjust_wave = modwt_reconstruct(val_data_adjust, wavelet='db4', level=3)
    test_data_adjust_wave = modwt_reconstruct(test_data_adjust, wavelet='db4', level=3)
    #%% 生成每个数据集的样本数据和标签数据
    train_dataset = GraphDataset(train_data_adjust_wave,num_of_hours,future_sequence)
    val_dataset= GraphDataset(val_data_adjust_wave,num_of_hours,future_sequence)
    test_dataset = GraphDataset(test_data_adjust_wave,num_of_hours,future_sequence)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, mean, std




def wavelet_load_data(graph_signal_matrix_filename,num_of_hours, batch_size,future_sequence):
    # 读取原始数据
    data_seq = np.load(graph_signal_matrix_filename)['data'][:,:,0]  # 仅保留流量数据
    data_seq = np.expand_dims(data_seq, axis=-1)#[T,N,1]
    #%% 数据集划分----41天训练集/8天验证集/10天测试集
    train_size = int(data_seq.shape[0]*0.7)
    val_size = int(data_seq.shape[0]*0.15)
    test_size = data_seq.shape[0]-train_size-val_size


    train_data = data_seq[:train_size]
    val_data = data_seq[train_size:train_size+val_size]
    test_data = data_seq[train_size+val_size:]


    train_data_Y = train_data.copy()
    val_data_Y = val_data.copy()
    test_data_Y = test_data.copy()
    
    train_data = zero_processing(train_data)
    val_data = zero_processing(val_data)
    test_data = zero_processing(test_data)#仅对训练集，验证集，测试集的样本数据处理


    mean = train_data.mean()
    std = train_data.std()
    
    train_data_adjust_X = (train_data-mean)/std
    val_data_adjust_X = (val_data-mean)/std
    test_data_adjust_X = (test_data-mean)/std

    train_data_norm_Y = (train_data_Y-mean)/std
    val_data_norm_Y = (val_data_Y-mean)/std
    test_data_nrom_Y = (test_data_Y-mean)/std


    #%% 对三个数据集的X进行3级小波分解
    train_data_adjust_X_wave = modwt_reconstruct(train_data_adjust_X, wavelet='db4', level=3)
    val_data_adjust_X_wave = modwt_reconstruct(val_data_adjust_X, wavelet='db4', level=3)
    test_data_adjust_X_wave = modwt_reconstruct(test_data_adjust_X, wavelet='db4', level=3)
    #%% 生成每个数据集的样本数据和标签数据
    train_X = GraphDataset_X(train_data_adjust_X_wave,num_of_hours,future_sequence)
    val_X = GraphDataset_X(val_data_adjust_X_wave,num_of_hours,future_sequence)
    test_X = GraphDataset_X(test_data_adjust_X_wave,num_of_hours,future_sequence)

    train_Y = GraphDataset_Y(train_data_norm_Y,num_of_hours,future_sequence)
    val_Y = GraphDataset_Y(val_data_norm_Y,num_of_hours,future_sequence)
    test_Y = GraphDataset_Y(test_data_nrom_Y,num_of_hours,future_sequence)

    train_dataset = TrainDataset(train_X,train_Y)
    val_dataset = TrainDataset(val_X,val_Y)
    test_dataset = TrainDataset(test_X,test_Y)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


    return train_loader, val_loader, test_loader, mean, std







