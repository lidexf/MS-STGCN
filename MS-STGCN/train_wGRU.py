import importlib
import MEGCRN4
importlib.reload(MEGCRN4)
from MEGCRN4 import *
import numpy as np
import torch
import math
import pandas as pd
import random
import torch.nn.init as init
import time
import yaml
import GCNw_Data_processing2
importlib.reload(GCNw_Data_processing2)
from GCNw_Data_processing2 import *
import torch.optim as optim
import copy

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# 确保 CUDA 随机种子也设置（如果你在使用 GPU）
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
    
with open("PEMSD4_config.yaml", "r") as f:
    config = yaml.safe_load(f)
    
dataset_name=config["dataset_name"]
num_of_vertices = config['num_of_vertices']
graph_signal_matrix_filename = config['graph_signal_matrix_filename']
hidden_size =  config['hidden_size']
output_size =  config['output_size']
learning_rate = config['learning_rate']
batch_size =  config['batch_size']
dim_in =  config['dim_in']
dim_out =  config['dim_out']
epochs =  config['epochs']
k =  config['k']
embed_dim =  config['embed_dim']
decomposition_sequence=config['decomposition_sequence']
Model =  config['Model']
train_file=config['train_file']
val_file=config['val_file']
test_file=config['test_file']
future_sequence = config['future_sequence']
time_poling_path = config['time_poling_path']
time_poling_init=np.load(time_poling_path)['Time_poling_init']

model_name=f'MEGCRN_{dataset_name}_cheb_k{k}_dim_out{dim_out}_epochs{epochs}'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Wavelet_GRU2(DEVICE,time_poling_init,k, embed_dim,dim_in,dim_out,hidden_size, output_size, num_of_vertices)
model_name='MEGCRN_PEMS04_cheb_k6_dim_out64_epochs80_trend_event_adf_no_wave_elu'

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(total_params)



for p in model.parameters():
    if p.dim() > 1:
        nn.init.xavier_uniform_(p)
    else:
        nn.init.uniform_(p)


train_loader, val_loader, test_loader, mean, std = original_load_data3(batch_size,decomposition_sequence, future_sequence,train_file,val_file,test_file)#不做异常处理
mean = torch.tensor(mean, dtype=torch.float32).to(DEVICE)
std = torch.tensor(std, dtype=torch.float32).to(DEVICE)


def train(model, train_loader, val_loader, epochs, patience=15):
    model = model.to(DEVICE)
    optimizer = optim.RMSprop(model.parameters(), lr=learning_rate)
    criterion = nn.L1Loss()

    best_loss = float('inf')
    best_model = None
    early_stop_counter = 0

    for epoch in range(epochs):
        start_time = time.time()  # 开始计时

        model.train()
        train_loss = 0.0
        for batch, (X, Y, TE) in enumerate(train_loader):
            X, Y, TE = X.to(DEVICE), Y.to(DEVICE), TE.to(DEVICE)
            optimizer.zero_grad()
            output = model(X, TE)  # [b, T, N, 2]
            Y = Y * std + mean
            loss = criterion(output, Y)
            if torch.isnan(loss):
                print("NaN loss detected!")
                break
            loss = loss.float()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

            if (batch + 1) % 20 == 0:
                avg_train_loss = train_loss / 20
                print(f'Epoch: {epoch + 1} | Batch: {batch + 1} | Training Loss: {avg_train_loss:.4f}')
                train_loss = 0.0

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, Y, TE in val_loader:
                X, Y, TE = X.to(DEVICE), Y.to(DEVICE), TE.to(DEVICE)
                output = model(X, TE)
                Y = Y * std + mean
                val_loss += criterion(output, Y).item()

        val_loss /= len(val_loader)

        end_time = time.time()  # 结束计时
        epoch_time = end_time - start_time  # 计算耗时
        print(f"Epoch {epoch + 1} finished in {epoch_time:.2f} seconds.")

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            torch.save(best_model, f'model/{dataset_name}/{model_name}.pkl')
            print('Current Best model saved.')
            early_stop_counter = 0
            print(f'Epoch: {epoch + 1} | Validation Loss: {val_loss}')
            with open(f'./experiments/{Model}/{dataset_name}/{model_name}_validation_loss_log.txt', 'a') as log_file:
                log_file.write(f'{epoch + 1},{val_loss}\n')
        else:
            early_stop_counter += 1

        if early_stop_counter >= patience:
            print(f'Early stopping at epoch {epoch + 1}')
            break

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total trainable parameters: {total_params}')




def test(model, test_loader, mean, std, DEVICE):
    model.eval()
    predictions = []
    actuals = []

    with torch.no_grad():
        for test_X, test_y ,TE in test_loader:  # 使用 test_loader
            # 将输入和目标移到 GPU
            test_X, test_y,TE = test_X.to(DEVICE), test_y.to(DEVICE),TE.to(DEVICE)

            outputs = model(test_X,TE)  # 前向传播

            # 收集输出和真实值
            predictions.append(outputs.cpu().numpy())  # 将结果移回 CPU
            actuals.append(test_y.cpu().numpy())  # 将真实值移回 CPU

    # 合并结果
    predictions = np.concatenate(predictions)#[b,N,T]
    actuals = np.concatenate(actuals)
    

    # 反归一化
    #predictions_inv = predictions * std.item() + mean.item()
    #actuals_inv = actuals * std.item() + mean.item()
    predictions_inv = predictions
    actuals_inv = actuals * std.item() + mean.item()
    
    np.save('./experiments/{}/{}/{}_true.npy'.format(Model,dataset_name,model_name), actuals_inv)
    np.save('./experiments/{}/{}/{}_pred.npy'.format(Model,dataset_name,model_name), predictions_inv)

    # 创建布尔掩码，排除真实值等于 0 的元素
    mask = actuals_inv >= 1
    predictions_filtered = np.where(mask, predictions_inv, np.nan)
    actuals_filtered = np.where(mask, actuals_inv, np.nan)
    #评估每个时间步的预测效果
    MAE,RMSE,MAPE=[],[],[]
    for t in range(predictions_inv.shape[2]):
        mae=np.mean(np.abs(predictions_inv[:,:,t] - actuals_inv[:,:,t]))
        rmse=np.sqrt(np.mean((predictions_inv[:,:,t] - actuals_inv[:,:,t]) ** 2))
        mape = np.nanmean(np.abs((predictions_filtered[:, :, t] - actuals_filtered[:, :, t]) / actuals_filtered[:, :, t]))
        MAE.append(mae)
        RMSE.append(rmse)
        MAPE.append(mape)
    data = {
            'MAE': MAE,
            'RMSE': RMSE,
            'MAPE': MAPE
            }
    df = pd.DataFrame(data)
    df.to_csv('./experiments/{}/{}/{}.csv'.format(Model,dataset_name,model_name), index=False)
    mape = np.nanmean(np.abs((predictions_filtered - actuals_filtered) / actuals_filtered))
    rmse = np.sqrt(np.mean((predictions_inv - actuals_inv) ** 2))
    mae = np.mean(np.abs(predictions_inv - actuals_inv))

    # 打印结果
    print(f'mae: {mae:.4f}')
    print(f'rmse: {rmse:.4f}')
    print(f'mape: {mape:.4f}')
    print(f'mean:{mean}')
    print(f'std:{std}')

    return mape, rmse, mae
    

train(model, train_loader, val_loader, epochs)
model_dict = torch.load('model/{}/{}.pkl'.format(dataset_name,model_name), map_location='cpu')
model.load_state_dict(model_dict)
model = model.to(DEVICE).float()  # Move model to GPU
mape, rmse, mae=test(model, test_loader, mean, std, DEVICE)





