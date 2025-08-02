import torch
import torch.nn as nn
import torch.nn.functional as F
import importlib
import pywt

import torch
import torch.nn as nn
import numpy as np
#%%
class MultiHeadAttentionLayer(nn.Module):
    def __init__(self, seq_len,hidden_size, num_heads, device):
        super(MultiHeadAttentionLayer, self).__init__()
        self.device = device
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        
        # 确保 hidden_size 可以被 num_heads 整除
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"

        # 定义多个头的查询、键、值的线性映射
        self.query = nn.Linear(hidden_size, hidden_size).to(self.device)
        self.key = nn.Linear(hidden_size, hidden_size).to(self.device)
        self.value = nn.Linear(hidden_size, hidden_size).to(self.device)
        
        # 最后的输出线性变换
        #self.fc_out = nn.Linear(hidden_size,hidden_size).to(self.device)
        
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        b, f, h = x.shape
        
        # 确保输入数据在GPU上
        x = x.to(self.device)

        # 通过线性变换计算查询、键、值
        Q = self.query(x)  # [b, F, hidden_size]
        K = self.key(x)    # [b, F, hidden_size]
        #V = self.value(x)  # [b, F, hidden_size]

        # 将查询、键、值分割成多个头
        Q = Q.view(b, f, self.num_heads, self.head_dim).transpose(1, 2)  # [b, num_heads, F, head_dim]
        K = K.view(b, f, self.num_heads, self.head_dim).transpose(1, 2)  # [b, num_heads, F, head_dim]
        V = x.view(b, f, self.num_heads, self.head_dim).transpose(1, 2)  # [b, num_heads, F, head_dim]

        # 计算注意力权重
        attention_weights = self.softmax(torch.matmul(Q, K.transpose(-1, -2)) / (self.head_dim ** 0.5))  # [b, num_heads, F, F]

        # 计算注意力输出
        output = torch.matmul(attention_weights, V)  # [b, num_heads, F, head_dim]

        # 合并多个头的输出
        output = output.transpose(1, 2).contiguous().view(b, f, self.hidden_size)  # [b, F, hidden_size]

        # 最终线性映射
        #output = self.fc_out(output)

        return output

class Wavelet_GRU(nn.Module):
    def __init__(self, DEVICE,seq_len,num_heads,k, embed_dim,dim_in,dim_out,hidden_size, output_size, level, num_of_vertices,dropout_prob=0.5):
        super(Wavelet_GRU, self).__init__()
        self.seq_len=seq_len
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_of_vertices = num_of_vertices
        self.embed_dim = embed_dim
        self.level = level+1
        self.DEVICE = DEVICE
        self.dim_in=dim_in
        self.dim_out = dim_out
        self.cheb_k=k
        self.node_embeddings = nn.Parameter(torch.randn(self.num_of_vertices, self.embed_dim), requires_grad=True)
        self.gru_x1 = nn.GRU(self.dim_out, hidden_size, num_layers=2, batch_first=True).to(self.DEVICE)
        self.gru_x2 = nn.GRU(self.dim_out, hidden_size, num_layers=2, batch_first=True).to(self.DEVICE)
        self.gru_x3 = nn.GRU(self.dim_out, hidden_size, num_layers=2, batch_first=True).to(self.DEVICE)
        self.gru_x4 = nn.GRU(self.dim_out, hidden_size, num_layers=2, batch_first=True).to(self.DEVICE)
        self.dropout = nn.Dropout(dropout_prob)

        self.Theta = nn.Parameter(torch.FloatTensor(self.cheb_k,  self.dim_in, self.dim_out))#bfkio
        self.bias=nn.Parameter(torch.FloatTensor(self.dim_out))
        self.attention=MultiHeadAttentionLayer(seq_len,hidden_size, num_heads, DEVICE)

        self.conv = nn.Conv2d(in_channels=self.level, out_channels=self.output_size, kernel_size=(self.hidden_size, 1), stride=(1, 1)).to(self.DEVICE)

    def forward(self, input, h1, h2, h3, h4):
        b, N, _, T = input.shape
        input=input[:,:,:4,:]
        supports = F.softmax(F.relu(torch.einsum('nd,dm->nm',self.node_embeddings, self.node_embeddings.permute(1,0))), dim=1)#[F,N,N]
        support_set = [torch.eye(self.num_of_vertices).to(supports.device), supports]#[单位阵，supports]
        for k in range(2, self.cheb_k):
            support_set.append(torch.matmul(2 * supports, support_set[-1]) - support_set[-2])
        supports = torch.stack(support_set, dim=0)#[k,N,N]    

        input=input.permute(0,3,2,1).unsqueeze(-1)
        x_gcn=torch.einsum('knm,btfmi->btfkni',supports,input)
        x_g=torch.einsum('btfkni,kio->btfno',x_gcn,self.Theta)
        x_g = x_g + self.bias.view(1, 1, 1, 1, self.dim_out) # 将 self.bias 调整为与 x_g 形状兼容
        x_g=x_g.permute(0,3,2,1,4)#[b,N,F,T,dim_out]
        x_g=F.relu(x_g)
        
        x1 = x_g[:, :, 0, :, :].reshape(b * N, T, self.dim_out).to(self.DEVICE)  # [b*N,T,self.dim_out]
        x2 = x_g[:, :, 1, :, :].reshape(b * N, T, self.dim_out).to(self.DEVICE)  # [b*N,T,self.dim_out]
        x3 = x_g[:, :, 2, :, :].reshape(b * N, T, self.dim_out).to(self.DEVICE)  # [b*N,T,self.dim_out]
        x4 = x_g[:, :, 3, :, :].reshape(b * N, T, self.dim_out).to(self.DEVICE)  # [b*N,T,self.dim_out]
        x1_input = x1
        x2_input = x2
        x3_input = x3
        x4_input = x4

        level_gru1, h1 = self.gru_x1(x1, h1)  # [b*N,T,h]
        level_gru2, h2 = self.gru_x2(x2, h2)  # [b*N,T,h]
        level_gru3, h3 = self.gru_x3(x3, h3)  # [b*N,T,h]
        level_gru4, h4 = self.gru_x4(x4, h4)  # [b*N,T,h]
        if self.training:
            level_gru4 = self.dropout(level_gru4)
        level_gru1 = level_gru1 + x1_input
        level_gru2 = level_gru2 + x2_input  # 假设x2_input已经与level_gru2维度匹配
        level_gru3 = level_gru3 + x3_input  # 同上
        level_gru4 = level_gru4 + x4_input  # 同上

        gru_outputs = torch.stack((level_gru1[:, -1, :], level_gru2[:, -1, :], level_gru3[:, -1, :], level_gru4[:, -1, :]), dim=1)  # [b*N, F, hidden_size]
        #gru_outputs=gru_outputs.unsqueeze(-1)
        attention_output = self.attention(gru_outputs).unsqueeze(-1)  # [b*N, F, hidden_size,1]
        output = self.conv(attention_output).reshape(b, N, self.output_size).to(self.DEVICE)  # [b*N,12,1]

        return output

    def init_state(self, batch_size, num_of_vertices):
        h1 = torch.zeros(2, batch_size * num_of_vertices, self.hidden_size).float().to(self.DEVICE)  # [b*N,h]
        h2 = torch.zeros(2, batch_size * num_of_vertices, self.hidden_size).float().to(self.DEVICE)
        h3 = torch.zeros(2, batch_size * num_of_vertices, self.hidden_size).float().to(self.DEVICE)
        h4 = torch.zeros(2, batch_size * num_of_vertices, self.hidden_size).float().to(self.DEVICE)        
        return h1, h2, h3, h4




class wGRU(nn.Module):
    def __init__(self,DEVICE,seq_len,num_heads,k, embed_dim,dim_in,dim_out,hidden_size, output_size, level, num_of_vertices):
        super(wGRU, self).__init__()
        self.DEVICE = DEVICE  # 设备类型
        self.num_of_vertices = num_of_vertices
        self.wGCGRU = Wavelet_GRU(DEVICE,seq_len,num_heads,k, embed_dim,dim_in,dim_out,hidden_size, output_size, level, num_of_vertices).to(self.DEVICE)

    def forward(self, input):
        input = input.to(self.DEVICE)  # 将输入数据移动到 GPU
        batch_size, num_of_vertices, num_of_features, num_of_timesteps = input.shape  # [b, N, F, T]
        h1, h2, h3, h4 = self.wGCGRU.init_state(batch_size, self.wGCGRU.num_of_vertices)
        output = self.wGCGRU(input, h1, h2, h3, h4)  # [b, N, T, H] -> [b, N, P]
        return output

