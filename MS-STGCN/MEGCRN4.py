import torch
import torch.nn as nn
import torch.nn.functional as F
import importlib
import pywt

import torch
import torch.nn as nn
import numpy as np

class Chomp1d(nn.Module):
    """
    extra dimension will be added by padding, remove it
    """
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):#[b,F,N,T]
        return x[:, :, :, :-self.chomp_size].contiguous()

class TemporalAttention(nn.Module):
    def __init__(self, heads, dims):
        super(TemporalAttention, self).__init__()
        features = heads * dims
        self.h = heads
        self.d = dims

        self.qfc = FeedForward([features,features])
        self.kfc = FeedForward([features,features])
        self.vfc = FeedForward([features,features])
        self.ofc = FeedForward([features,features])
        
        self.ln = nn.LayerNorm(features, elementwise_affine=False)#每个样本、每个时间步、每个节点”独立地对其 F 个特征进行归一化
        self.ff = FeedForward([features,features,features], True)

    def forward(self, x,te, Mask=True):
        '''
        x: [B,T,N,F]
        te: [B,T,N,F]
        return: [B,T,N,F] te[B,12,1,128]
        '''
        x = x+te

        query = self.qfc(x) #[B,T,N,F]
        key = self.kfc(x) #[B,T,N,F]
        value = self.vfc(x) #[B,T,N,F]

        query = torch.cat(torch.split(query, self.d, -1), 0).permute(0,2,1,3) # [k*B,N,T,d]
        key = torch.cat(torch.split(key, self.d, -1), 0).permute(0,2,3,1) # [k*B,N,d,T]
        value = torch.cat(torch.split(value, self.d, -1), 0).permute(0,2,1,3) # [k*B,N,T,d]

        attention = torch.matmul(query, key) # [k*B,N,T,T]
        attention /= (self.d ** 0.5) # scaled

        if Mask:
            batch_size = x.shape[0]
            num_steps = x.shape[1]
            num_vertexs = x.shape[2]
            mask = torch.ones(num_steps, num_steps).to(x.device) # [T,T]
            mask = torch.tril(mask) # [T,T] 保留下三小及对角线部分
            mask = torch.unsqueeze(torch.unsqueeze(mask, dim=0), dim=0) # [1,1,T,T]
            mask = mask.repeat(self.h * batch_size, num_vertexs, 1, 1) # [k*B,N,T,T]
            mask = mask.to(torch.bool)
            zero_vec = (-2 ** 15 + 1)*torch.ones_like(attention).to(x.device) # [k*B,N,T,T]
            attention = torch.where(mask, attention, zero_vec)#把attention上三角的元素赋值为zero_vec对应位置的元素

        attention = F.softmax(attention, -1) # [k*B,N,T,T]

        value = torch.matmul(attention, value) # [k*B,N,T,d]

        value = torch.cat(torch.split(value, value.shape[0]//self.h, 0), -1).permute(0,2,1,3) # [B,T,N,F]
        value = self.ofc(value)
        value += x

        value = self.ln(value)

        return self.ff(value)


class TemporalConvNet(nn.Module):
    def __init__(self, features, kernel_size=2, dropout=0.2, levels=1):
        super(TemporalConvNet, self).__init__()
        layers = []
        for i in range(levels):
            dilation_size = 2 ** i
            padding = (kernel_size - 1) * dilation_size

            conv = nn.Conv2d(features, features, (1, kernel_size), dilation=(1, dilation_size), padding=(0, padding))
            chomp = Chomp1d(padding)
            relu = nn.ReLU()
            drop = nn.Dropout(dropout)

            layers += [nn.Sequential(conv, chomp, relu, drop)]
        self.tcn = nn.Sequential(*layers)
    
    def forward(self, xh):  # [b,T,N,F]
        xh = self.tcn(xh.transpose(1,3)).transpose(1,3)
        return xh
        
class Adaptive_Fusion(nn.Module):
    def __init__(self, heads, dims):
        super(Adaptive_Fusion, self).__init__()
        features = heads * dims
        self.h = heads
        self.d = dims

        self.qlfc = FeedForward([features,features])
        self.khfc = FeedForward([features,features])
        self.vhfc = FeedForward([features,features])
        self.ofc = FeedForward([features,features])
        
        self.ln = nn.LayerNorm(features, elementwise_affine=False)
        self.ff = FeedForward([features,features,features], True)

    def forward(self, xl, xh,te, Mask=False):
        '''
        xl: [B,T,N,F]
        xh: [B,T,N,F]
        te: [B,T,N,F]
        return: [B,T,N,F]
        '''
        xl+=te
        xh+=te
        query = self.qlfc(xl) # [B,T,N,F]
        keyh = torch.relu(self.khfc(xh)) # [B,T,N,F]
        valueh = torch.relu(self.vhfc(xh)) # [B,T,N,F]

        query = torch.cat(torch.split(query, self.d,-1), 0).permute(0,2,1,3) # [k*B,N,T,d]
        keyh = torch.cat(torch.split(keyh, self.d,-1), 0).permute(0,2,3,1) # [k*B,N,d,T]
        valueh = torch.cat(torch.split(valueh, self.d,-1), 0).permute(0,2,1,3) # [k*B,N,T,d]

        attentionh = torch.matmul(query, keyh) # [k*B,N,T,T] 计算每个样本，每个时间步，高频特征与低频特征的相似情况
        
        if Mask:
            batch_size = xl.shape[0]
            num_steps = xl.shape[1]
            num_vertexs = xl.shape[2]
            mask = torch.ones(num_steps, num_steps).to(xl.device) # [T,T]
            mask = torch.tril(mask) # [T,T] 保留下三角
            mask = torch.unsqueeze(torch.unsqueeze(mask, dim=0), dim=0) # [1,1,T,T]
            mask = mask.repeat(self.h * batch_size, num_vertexs, 1, 1) # [k*B,N,T,T]
            mask = mask.to(torch.bool)
            zero_vec = (-2 ** 15 + 1)*torch.ones_like(attentionh).to(xl.device) # [k*B,N,T,T]
            attentionh = torch.where(mask, attentionh, zero_vec)
        
        attentionh /= (self.d ** 0.5) # scaled
        attentionh = F.softmax(attentionh, -1) # [k*B,N,T,T]

        value = torch.matmul(attentionh, valueh) #[k*B,N,T,T] matmul [k*B,N,T,d]->[k*B,N,T,d] 计算每个样本，每个时间步，低频特征与高频特征的相似情况，如果相似度较高，那么就

        value = torch.cat(torch.split(value, value.shape[0]//self.h, 0), -1).permute(0,2,1,3) # [B,T,N,F]
        value = self.ofc(value)
        value = value + xl

        value = self.ln(value)

        return self.ff(value)

class FeedForward(nn.Module):
    def __init__(self, fea, res_ln=False):
        super(FeedForward, self).__init__()
        self.res_ln = res_ln
        self.L = len(fea) - 1
        self.linear = nn.ModuleList([nn.Linear(fea[i], fea[i+1]) for i in range(self.L)])
        self.ln = nn.LayerNorm(fea[self.L], elementwise_affine=False)

    def forward(self, inputs):
        x = inputs
        for i in range(self.L):
            x = self.linear[i](x)#[b,T,N,1]->[b,T,N,128]
            if i != self.L-1:
                x = F.relu(x)
        if self.res_ln:
            x += inputs
            x = self.ln(x)
        return x    

class TemEmbedding(nn.Module):
    def __init__(self, D):#d=128
        super(TemEmbedding, self).__init__()
        self.ff_te = FeedForward([295,D,D])

    def forward(self, TE, T=288):
        '''
        TE: [B,T,2]
        return: [B,T,N,D]
        '''
        # temporal embedding
        dayofweek = torch.empty(TE.shape[0], TE.shape[1], 7).to(TE.device) # [B,24,7]
        timeofday = torch.empty(TE.shape[0], TE.shape[1], T).to(TE.device) # [B,24,288]
        for i in range(TE.shape[0]):
            dayofweek[i] = F.one_hot(TE[..., 0][i].to(torch.int64) % 7, 7)#[T]->[T, 7]
        for j in range(TE.shape[0]):
            timeofday[j] = F.one_hot(TE[..., 1][j].to(torch.int64) % 288, T)#[T]->[T, 288]
        TE = torch.cat((dayofweek, timeofday), dim=-1) # [B,T,295]
        TE = TE.unsqueeze(dim=2) # [B,T,1,295]
        TE = self.ff_te(TE) #[b,24,1,295]->[b,24,1,128]

        return TE # [B,T,N,F]
        
class Wavelet_GRU(nn.Module):
    def __init__(self, DEVICE,time_poling_init,k, embed_dim,dim_in,dim_out, output_size, num_of_vertices):
        super(Wavelet_GRU, self).__init__()
        self.output_size = output_size
        self.num_of_vertices = num_of_vertices
        self.embed_dim = embed_dim
        self.DEVICE = DEVICE
        self.dim_in=dim_in
        self.dim_out = dim_out
        self.cheb_k=k
        self.node_embeddings = nn.Parameter(torch.randn(self.num_of_vertices, self.embed_dim), requires_grad=True)
        self.temporal_att = TemporalAttention(int(self.dim_out/8),8)
        self.te_emb = TemEmbedding(self.dim_out)
        self.Theta = nn.Parameter(torch.FloatTensor(self.cheb_k,  self.dim_in, self.dim_out))#bfkio
        self.bias=nn.Parameter(torch.FloatTensor(self.dim_out))
        self.pre_l = nn.Conv2d(12, 12, (1,1))
        self.h_p = FeedForward([1,self.dim_out])
        self.end_emb = FeedForward([self.dim_out, self.dim_out, 1])
        self.adp_f = Adaptive_Fusion(int(self.dim_out/8),8)
        
        self.Time_Poling =   nn.Parameter(torch.tensor(time_poling_init, dtype=torch.float32), requires_grad=True)#[N,299]
        

    def forward(self, input,TE):#[b,T,N,2]
        b, N, _, T = input.shape
        input=input[:,:,:1,:]
        supports = F.softmax(F.relu(torch.einsum('nd,dm->nm',self.node_embeddings, self.node_embeddings.permute(1,0))), dim=-1)#[N,N]
        support_set = [torch.eye(self.num_of_vertices).to(supports.device), supports]#[单位阵，supports]
        for k in range(2, self.cheb_k):
            support_set.append(torch.matmul(2 * supports, support_set[-1]) - support_set[-2])
        supports_f = torch.stack(support_set, dim=0)#[k,N,N]

        input=input.unsqueeze(-1)#[b,N,F,T,dim_in]
        input=input.permute(0,2,1,4,3)#[b,F,N,dim_in,T]
        x_l=torch.einsum('knm,bmit->bknit',supports_f,input[:,0,:,:,:])
        x_l_out=torch.einsum('bknit,kio->bnot',x_l,self.Theta)
        x_l_out = x_l_out + self.bias.view(1, 1,self.dim_out,1) # 将 self.bias 调整为与 x_g 形状兼容
        x_l_out=x_l_out.unsqueeze(1)#[b,F,N,dim_out,T]

        
        x1 = x_l_out[:, 0, :, :,:].permute(0,3,1,2)  # [b,N,self.dim_out,T]->[b,T,N,self.dim_out]

        x1_input = x1
        te = self.te_emb(TE[:,:,0,:])#[b,24,2]->[b,24,1,128]

        xl = self.temporal_att(x1,te[:,:12,:,:])+x1_input # [B,T,N,F]
        hat_y_l = self.pre_l(xl)#[b,12,N,64]->[b,12,N,64]

        y_te = (TE[:,-1,:,1:] + 11).to(torch.int)
#[b,N,1]->[b,N,1] 提取最后一个时间步对应的时间片位置，减去11得到标签所处窗口位置 共288-11个窗口。
        x_flat = y_te[..., 0]  # shape [b, N]
        offsets = torch.arange(-11, 1).reshape(1, 1, 12).to(x_flat.device)  # shape [1,1,12]
        y_te2 = x_flat.unsqueeze(-1) + offsets  # 不用 np.newaxis
        Event_in = self.Time_Poling[None, :, :].expand(b, N, 299)
        index = y_te2.long().to(Event_in.device)
        h_in = torch.gather(Event_in, dim=2, index=index).transpose(1,2)[..., None]  # [b,12,N,1]
        
        hat_y_h=self.h_p(h_in)#[b,12,N,1]->[b,12,N,64]
        hat_y = self.adp_f(hat_y_l, hat_y_h)#[b,12,N,64]
        output=self.end_emb(hat_y).squeeze(-1).permute(0,2,1)#[b,N,12]
        
        return output



class Wavelet_GRU2(nn.Module):
    def __init__(self, DEVICE,time_poling_init,k, embed_dim,dim_in,dim_out,hidden_size, output_size, num_of_vertices):
        super(Wavelet_GRU2, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_of_vertices = num_of_vertices
        self.embed_dim = embed_dim
        self.DEVICE = DEVICE
        self.dim_in=dim_in
        self.dim_out = dim_out
        self.cheb_k=k
        self.node_embeddings = nn.Parameter(torch.randn(2,self.num_of_vertices, self.embed_dim), requires_grad=True)
        self.temporal_att = TemporalAttention(int(self.dim_out/8),int(self.dim_out/8))
        self.te_emb = TemEmbedding(self.dim_out)
        self.Theta = nn.Parameter(torch.FloatTensor(2,self.cheb_k,  self.dim_in, self.dim_out))#bfkio
        self.bias=nn.Parameter(torch.FloatTensor(2,self.dim_out))
        self.pre_l = nn.Conv2d(12, 12, (1,1))
        self.pre_h = nn.Conv2d(12, 12, (1,1))

        self.h_p = FeedForward([1,self.dim_out])
        self.temporal_conv=TemporalConvNet(self.dim_out)
        self.end_emb = FeedForward([self.dim_out, self.dim_out, 1])
        self.adp_f = Adaptive_Fusion(int(self.dim_out/8), int(self.dim_out/8))
        
        self.Time_Poling =   nn.Parameter(torch.tensor(time_poling_init, dtype=torch.float32), requires_grad=True)#[N,299]

    def forward(self, input,TE):#[b,T,N,2]

        b, N, _, T = input.shape
        input=input[:,:,[0,2],:]
        supports = F.softmax(F.relu(torch.einsum('fnd,fdm->fnm',self.node_embeddings, self.node_embeddings.permute(0,2,1))), dim=2)#[F,N,N]
        supports_ff=[]
        for f in range(2):
            support_set = [torch.eye(self.num_of_vertices).to(supports.device), supports[f]]#[单位阵，supports]
            for k in range(2, self.cheb_k):
                support_set.append(torch.matmul(2 * supports[f], support_set[-1]) - support_set[-2])
            supports_f = torch.stack(support_set, dim=0)#[k,N,N]    
            supports_ff.append(supports_f)  
        supports_ff=torch.stack(supports_ff,dim=0)

        input=input.unsqueeze(-1)#[b,N,F,T,dim_in]
        input=input.permute(0,2,1,4,3)#[b,F,N,dim_in,T]
        x_l=torch.einsum('knm,bmit->bknit',supports_ff[0],input[:,0,:,:,:])
        x_l_out=torch.einsum('bknit,kio->bnot',x_l,self.Theta[0])
        x_l_out = x_l_out + self.bias[0].view(1, 1,self.dim_out,1) # 将 self.bias 调整为与 x_g 形状兼容
        x_l_out=x_l_out.unsqueeze(1)#[b,F,N,dim_out,T]
        
        x_h=torch.einsum('knm,bfmit->bfknit',supports_ff[1],input[:,1:2,:,:,:])
        x_h_out=torch.einsum('bfknit,kio->bfnot',x_h,self.Theta[1])#[b,F,N,dim_out,T]
        x_h_out = x_h_out + self.bias[1].view(1,1, 1,self.dim_out,1) # 将 self.bias 调整为与 x_g 形状兼容
        x_out=torch.cat((x_l_out,x_h_out),dim=1)#[b,F,N,dim_out,T]
        x_out=x_out.permute(0,2,1,4,3)#[b,N,F,T,dim_out]
        x_out=F.relu(x_out)
        
        x1 = x_out[:, :, 0, :, :].permute(0,2,1,3).to(self.DEVICE)  # [b,N,T,self.dim_out]->[b,T,N,self.dim_out]
        x2 = x_out[:, :, 1, :, :].permute(0,2,1,3).to(self.DEVICE)  # [b,N,T,self.dim_out]
        
        x1_input = x1
        x2_input = x2
        te = self.te_emb(TE[:,:,0,:])#[b,24,2]->[b,24,1,128]

        xl = self.temporal_att(x1,te[:,:12,:,:])+x1_input # [B,T,N,F]
        xh = self.temporal_conv(x2)+x2_input# [B,T,N,F]
        hat_y_l = self.pre_l(xl)#[b,12,N,64]->[b,12,N,64]
        hat_y_h = self.pre_h(xh)#[b,12,N,64]->[b,12,N,64]

        y_te = (TE[:,-1,:,1:] + 11).to(torch.int)
#[b,N,1]->[b,N,1] 提取最后一个时间步对应的时间片位置，减去11得到标签所处窗口位置 共288-11个窗口。
        x_flat = y_te[..., 0]  # shape [b, N]
        offsets = torch.arange(-11, 1).reshape(1, 1, 12).to(x_flat.device)  # shape [1,1,12]
        y_te2 = x_flat.unsqueeze(-1) + offsets  # 不用 np.newaxis
        index = y_te2.long()
        Event_in = self.Time_Poling[None, :, :].expand(b, N, 299)
        h_in = torch.gather(Event_in, dim=2, index=index).permute(0,2,1) #[b,N,12]
        h_in=h_in.unsqueeze(-1)
        hat_y_h2=self.h_p(h_in)#[b,12,N,64]
        hat_y = self.adp_f(hat_y_l, hat_y_h+hat_y_h2,te[:,-12:,:,:])#[b,12,N,64]
        hat_y=self.end_emb(hat_y).squeeze(-1).permute(0,2,1)#[b,N,12]
        

        return hat_y



