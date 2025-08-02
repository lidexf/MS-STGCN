
import numpy as np
import pywt
import torch
import time
import yaml

def modwt_reconstruct_cpu(X, wavelet='db4', level=3):
    """ 使用 CPU 进行小波变换 """
    T, N, F = X.shape
    reconstructed_signals = np.zeros((T, N, level + 1))  # 用 NumPy 数组

    for i in range(N):
        # 小波分解
        coeffs = pywt.wavedec(X[:, i, 0], wavelet, level=level)

        for j in range(level + 1):
            coeffs_for_reconstruction = [np.zeros_like(c) if k != j else c for k, c in enumerate(coeffs)]
            reconstructed_signal = pywt.waverec(coeffs_for_reconstruction, wavelet)

            if len(reconstructed_signal) < T:
                reconstructed_signal = np.pad(reconstructed_signal, (0, T - len(reconstructed_signal)), mode='edge')

            reconstructed_signals[:, i, j] = reconstructed_signal[:T]

    return np.concatenate((reconstructed_signals, X), axis=-1)  # 确保返回 NumPy 数组

# def modwt_reconstruct_cpu(X, wavelet='db4', level=2):
#     """ 使用 CPU 进行小波变换 """
#     T, N, F = X.shape
#     reconstructed_signals = np.zeros((T, N, level + 1))  # 用 NumPy 数组

#     for i in range(N):
#         # 小波分解
#         coeffs = pywt.swt(X[:, i, 0], wavelet, level=level)
#         coeffs=[coeffs[0][0],coeffs[0][1]]
#         for j in range(level + 1):
#             coeffs_for_reconstruction = [np.zeros_like(c) if k != j else c for k, c in enumerate(coeffs)]
#             reconstructed_signal = pywt.iswt(coeffs_for_reconstruction, wavelet)
            
#             if len(reconstructed_signal) < T:
#                 reconstructed_signal = np.pad(reconstructed_signal, (0, T - len(reconstructed_signal)), mode='edge')

#             reconstructed_signals[:, i, j] = reconstructed_signal[:T]

#     return np.concatenate((reconstructed_signals, X), axis=-1)  # 确保返回 NumPy 数组

def modwt_decomposition(X, wavelet='db4', level=3):
    """ 使用 CPU 进行小波变换 """
    T, N, F = X.shape
    reconstructed_signals = np.zeros((T, N, level + 1))  # 用 NumPy 数组

    for i in range(N):
        # 小波分解
        coeffs = pywt.swt(X[:, i, 0], wavelet, level=level)
        coeffs=[coeffs[0][0],coeffs[0][1],coeffs[1][1],coeffs[2][1]]
        for j in range(level + 1):
            reconstructed_signals[:, i, j] = coeffs[j]

    return np.concatenate((reconstructed_signals, X), axis=-1)  # 确保返回 NumPy 数组



def precompute_wavelet_decomposition(data_seq, decomposition_sequence,future_sequence):
    """
    计算整个数据集的小波分解并保存到文件
    :param data_seq: 原始时间序列数据，形状 [T, N, 1]
    :param save_path: 存储路径
    """
    samples = data_seq.shape[0] - 7*288-decomposition_sequence - future_sequence + 1
    X_transformed = np.empty((samples, 24, data_seq.shape[1], 4), dtype=np.float32)
    Y = np.empty((samples, future_sequence, data_seq.shape[1]), dtype=np.float32)

    for i in range(samples):
        part_future=modwt_reconstruct_cpu(data_seq[i:i+3*decomposition_sequence,:,0:1])[decomposition_sequence:2*decomposition_sequence,:,0:1]
        X = np.concatenate(
            [data_seq[i +7*288+decomposition_sequence - 2 * decomposition_sequence: i + 7*288+decomposition_sequence], part_future],
            axis=0)
        X_wavelet = modwt_reconstruct_cpu(X, wavelet='db4', level=2)
        X_transformed[i] = X_wavelet[2*decomposition_sequence-12:2*decomposition_sequence+12, :, :]  # 只存储最后12步
        Y[i]=data_seq[7*288+decomposition_sequence+i:7*288+decomposition_sequence+future_sequence+i,:,0]
        if i % 20 == 0:
            print(f"Precomputed sample {i}/{samples}: 小波分解形状 {X_wavelet.shape},target {Y[i].shape}")
    return X_transformed,Y




def smooth_twice(x, window_size=8):
    """
    对输入序列进行两次滑动平均（每次都会在边界进行均值填充）

    参数:
        x : 输入 1D numpy array
        window_size : 滑动窗口大小（默认8）

    返回:
        x_final2 : 二次平滑后的结果
    """
    pad_size = window_size - 1

    # 第一次平滑
    left_pad_val = np.mean(x[:pad_size // 2])
    right_pad_val = np.mean(x[-pad_size // 2:])
    x_padded = np.concatenate([
        np.full(pad_size, left_pad_val),
        x,
        np.full(pad_size, right_pad_val)
    ])
    x_avg = np.convolve(x_padded, np.ones(window_size) / window_size, mode='valid')
    x_final = x_avg[pad_size // 2 : pad_size // 2 + len(x)]

    # 第二次平滑
    left_pad_val2 = np.mean(x_final[:pad_size // 2])
    right_pad_val2 = np.mean(x_final[-pad_size // 2:])
    x_padded2 = np.concatenate([
        np.full(pad_size, left_pad_val2),
        x_final,
        np.full(pad_size, right_pad_val2)
    ])
    x_avg2 = np.convolve(x_padded2, np.ones(window_size) / window_size, mode='valid')
    x_final2 = x_avg2[pad_size // 2 : pad_size // 2 + len(x)]
    #h1=x_final-x_final2
    return x_final,x_final2



def trend_fluct(x):
    T,N,_=x.shape
    trend_event_signals = np.zeros((T,N, 3))#[T,N,F] F对应小波分解频率
    for i in range(N):
            trend,trend2=smooth_twice(x[:,i,0])
            event=x[:,i,0]-trend
            trend_event_signals[:,i,0]=trend2
            trend_event_signals[:,i,1]=event#最高频
            trend_event_signals[:,i,2]=trend-trend2#次稳定趋势减最稳定趋势
    X_out= np.concatenate((trend_event_signals,x),axis=-1)

    return X_out


def precompute_wavelet_decomposition(data_seq,TE,decomposition_sequence,future_sequence):
    """
    计算整个数据集的小波分解并保存到文件
    :param data_seq: 原始时间序列数据，形状 [T, N, 1]
    :param save_path: 存储路径
    """
    samples = data_seq.shape[0] -decomposition_sequence - future_sequence + 1
    X_transformed = np.empty((samples, 12, data_seq.shape[1], 3), dtype=np.float32)
    Y = np.empty((samples, future_sequence, data_seq.shape[1]), dtype=np.float32)
    te = np.empty((samples, 24, data_seq.shape[1],2), dtype=np.float32)
    for i in range(samples):
        X=data_seq[i:decomposition_sequence+i]
        X_trend_event = trend_fluct(X)
        X_transformed[i] = X_trend_event[decomposition_sequence-12:, :, :]  # 只存储最后12步
        te[i]=TE[decomposition_sequence-12+i:decomposition_sequence+12+i]
        Y[i] =data_seq[decomposition_sequence+i:decomposition_sequence + future_sequence+i,:,0]
        if i % 20 == 0:
            print(f"Precomputed sample {i}/{samples}: 小波分解形状 {X_transformed[i].shape},target {Y[i].shape}")
    return X_transformed,Y,te
    
def precompute_wavelet_decomposition(data_seq,TE,decomposition_sequence,future_sequence):
    """
    计算整个数据集的小波分解并保存到文件
    :param data_seq: 原始时间序列数据，形状 [T, N, 1]
    :param save_path: 存储路径
    """
    samples = data_seq.shape[0] -decomposition_sequence - future_sequence + 1
    X_transformed = np.empty((samples, 12, data_seq.shape[1], 4), dtype=np.float32)
    Y = np.empty((samples, future_sequence, data_seq.shape[1]), dtype=np.float32)
    te = np.empty((samples, 24, data_seq.shape[1],2), dtype=np.float32)
    for i in range(samples):
        X=data_seq[i:decomposition_sequence+i]
        X_trend_event = trend_fluct(X)#[T,N,4]
        X_transformed[i] = X_trend_event[decomposition_sequence-12:, :, :]  # 只存储最后12步
        te[i]=TE[decomposition_sequence-12+i:decomposition_sequence+12+i]
        Y[i] =data_seq[decomposition_sequence+i:decomposition_sequence + future_sequence+i,:,0]
        if i % 20 == 0:
            print(f"Precomputed sample {i}/{samples}: 小波分解形状 {X_transformed[i].shape},target {Y[i].shape}")
    return X_transformed,Y,te
    
def precompute_wavelet_decomposition(data_seq,TE,decomposition_sequence,future_sequence):
    """
    计算整个数据集的小波分解并保存到文件
    :param data_seq: 原始时间序列数据，形状 [T, N, 1]
    :param save_path: 存储路径
    """
    samples = data_seq.shape[0] -decomposition_sequence - future_sequence + 1
    X_transformed = np.empty((samples, 864, data_seq.shape[1], 4), dtype=np.float32)
    Y = np.empty((samples, future_sequence, data_seq.shape[1]), dtype=np.float32)
    te = np.empty((samples, 864+288, data_seq.shape[1],2), dtype=np.float32)
    for i in range(samples):
        X=data_seq[i:decomposition_sequence+i]
        X_trend_event = trend_fluct(X)#[T,N,4]
        X_transformed[i] = X_trend_event  # 只存储最后12步
        te[i]=TE[i:decomposition_sequence+future_sequence+i]
        Y[i] =data_seq[decomposition_sequence+i:decomposition_sequence + future_sequence+i,:,0]
        if i % 20 == 0:
            print(f"Precomputed sample {i}/{samples}: 小波分解形状 {X_transformed[i].shape},target {Y[i].shape}")
    return X_transformed,Y,te
    


def time_slice_event(x):
    T, N, F = x.shape
    result = np.zeros((N, 288), dtype=np.float64)
    count = np.zeros((N, 288), dtype=np.int32)

    for t in range(T):
        for n in range(N):
            time_slice = int(x[t, n, 2])
            value = x[t, n, 1]
            result[n, time_slice] += value
            count[n, time_slice] += 1

    with np.errstate(divide='ignore', invalid='ignore'):
        mean_wave = np.divide(result, count, where=count != 0)#逐个元素相除
    mean_wave[np.isnan(mean_wave)] = 0  # 可选：没有数据的时间片设为0
    extra = mean_wave[:, 277:288]  # shape [N, 11]
    expanded_mean_wave = np.concatenate([extra, mean_wave], axis=1)  # shape [N, 11 + 288] = [N, 299]
    
    return expanded_mean_wave
    
def prepare_data(graph_signal_matrix_filename,decomposition_sequence,train_path,val_path,test_path,time_poling_path):
    data_seq = np.load(graph_signal_matrix_filename)['data'][:, :, 0]  # 只保留流量数据
    data_seq = np.expand_dims(data_seq, axis=-1)  # [T, N, 1]
    
    num_step = data_seq.shape[0]
    TE = np.zeros([num_step, 2])
    TE[:,1] = np.array([i % 288 for i in range(num_step)])#处在一天中的第几个5分钟时间段
    TE[:,0] = np.array([(i // 288) % 7 for i in range(num_step)])#[T,2] 处在一周中的第几天
    TE_tile = np.repeat(np.expand_dims(TE, 1), data_seq.shape[1], 1)#[T,N,2]
    
    # 数据集划分
    train_size = int((data_seq.shape[0]/288)*0.7)*288
    val_size = int((data_seq.shape[0]/288)*0.15)*288

    train_data,trainTE = data_seq[:train_size],TE_tile[:train_size]
    val_data,valTE= data_seq[train_size:train_size + val_size],TE_tile[train_size:train_size + val_size]
    test_data,testTE = data_seq[train_size + val_size:],TE_tile[train_size + val_size::]

    mean = train_data.mean()
    std = train_data.std()
    train_data = (train_data - mean) / std
    val_data = (val_data - mean) / std
    test_data = (test_data - mean) / std
    
    trend_event=trend_fluct(train_data)#[T,N,2] trend event time slice
    Time_poling=np.concatenate((trend_event[:,:,:2],trainTE[:,:,1:]),axis=-1)#[T,N,2] [T,N,1] [T,N,3] trend event time slice

    Initialize_Time_poling=time_slice_event(Time_poling)#[N,299]
    train_wavelet,train_Y, train_te=precompute_wavelet_decomposition(train_data, trainTE,decomposition_sequence,future_sequence)
    val_wavelet,val_Y,val_te = precompute_wavelet_decomposition(val_data,valTE, decomposition_sequence,future_sequence)
    test_wavelet,test_Y,test_te = precompute_wavelet_decomposition(test_data,testTE, decomposition_sequence,future_sequence)
    np.savez(train_path, target=train_Y, wavelet_data=train_wavelet, TE=train_te,mean=mean,std=std)
    print(f'Saved precomputed wavelet features to {train_path}')
    np.savez(val_path, target=val_Y, wavelet_data=val_wavelet,TE=val_te)
    print(f'Saved precomputed wavelet features to {val_path}')
    np.savez(test_path, target=test_Y, wavelet_data=test_wavelet,TE=test_te)
    print(f'Saved precomputed wavelet features to {test_path}')
    np.savez(time_poling_path, Time_poling_init=Initialize_Time_poling)
    print(f'Saved precomputed wavelet features to {time_poling_path}')




with open("PEMSD8_config.yaml", "r") as f:
    config = yaml.safe_load(f)
    
graph_signal_matrix_filename=config["graph_signal_matrix_filename"]
decomposition_sequence=config["decomposition_sequence"]
train_file=config["train_file"]
val_file= config["val_file"]
test_file=  config["test_file"]
future_sequence = config["future_sequence"]
time_poling_path = config['time_poling_path']


prepare_data(graph_signal_matrix_filename,decomposition_sequence,train_file,val_file,test_file,time_poling_path)






