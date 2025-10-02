import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ConditionalGRU(nn.Module):
    def __init__(self, input_size, hidden_size, condition_size, batch_first=True):
        super(ConditionalGRU, self).__init__()
        self.hidden_size = hidden_size
        self.condition_size = condition_size
        self.batch_first = batch_first

        self.gru_cell = nn.GRUCell(input_size, hidden_size)
        # 改进：使用独立的线性层处理输入和条件，而不是直接在隐藏状态上相加
        self.input_proj = nn.Linear(input_size, input_size)
        self.cond_proj = nn.Linear(condition_size, input_size)

    def forward(self, x, cond):
        if self.batch_first:
            x = x.transpose(0, 1)

        batch_size = x.size(1)
        seq_len = x.size(0)

        h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        
        if cond.dim() == 3:
            cond = cond[:, 0, :] # Assuming condition is constant, take the first time step

        # 改进：将条件映射到与输入相同的维度，然后与输入融合
        cond_mapped = self.cond_proj(cond)

        outputs = []
        for t in range(seq_len):
            x_t = x[t]
            # 改进：融合输入和条件
            fused_input = self.input_proj(x_t) + cond_mapped
            h_t = self.gru_cell(fused_input, h_t)
            outputs.append(h_t)

        outputs = torch.stack(outputs, dim=0)

        if self.batch_first:
            outputs = outputs.transpose(0, 1)

        return outputs, h_t.unsqueeze(0)

class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Arguments:
            x: Tensor, shape ``[seq_len, batch_size, embedding_dim]``
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


def peak_loss(predicted, ground_truth, beta=3, gamma=5):
    if len(predicted.shape) == 2:
        prev_grad = ground_truth[:, 1:-1] - ground_truth[:, :-2] # [N, L-2]
        next_grad = ground_truth[:, 2:] - ground_truth[:, 1:-1] # [N, L-2]
        prev_grad_p = predicted[:, 1:-1] - predicted[:, :-2] # [N, L-2]
        next_grad_p = predicted[:, 2:] - predicted[:, 1:-1] # [N, L-2]
        weight = torch.abs(next_grad - prev_grad) # [N, L-2]
        base_loss = F.mse_loss(predicted[:, 1:-1], ground_truth[:, 1:-1], reduction='none')
        base_loss *= (2 * torch.sigmoid(beta * torch.abs(predicted[:, 1:-1] - ground_truth[:, 1:-1])) - 1) ** gamma
        loss = torch.mean(weight * base_loss)
    else:
        prev_grad = ground_truth[1:-1] - ground_truth[:-2]
        next_grad = ground_truth[2:] - ground_truth[1:-1]
        prev_grad_p = predicted[1:-1] - predicted[:-2]
        next_grad_p = predicted[2:] - predicted[1:-1]
        weight = torch.abs(next_grad - prev_grad)
        base_loss = F.mse_loss(predicted[1:-1], ground_truth[1:-1], reduction='none')
        base_loss *= (2 * torch.sigmoid(beta * torch.abs(predicted[1:-1] - ground_truth[1:-1])) - 1) ** gamma
        loss = torch.mean(weight * base_loss)
    return loss


def weighted_focal_mse_loss(inputs, targets, weights=None, activate='sigmoid', beta=3, gamma=5):
    loss = (inputs - targets) ** 2
    loss *= (torch.tanh(beta * torch.abs(inputs - targets))) ** gamma if activate == 'tanh' else \
        (2 * torch.sigmoid(beta * torch.abs(inputs - targets)) - 1) ** gamma
    if weights is not None:
        loss *= weights.expand_as(loss)
    loss = torch.mean(loss)
    return loss

def cosine_similarity_loss(y_pred, y_true, epsilon=1e-8):
    """
    基于余弦相似度的损失函数，最小化余弦相似度的负值。
    
    :param y_pred: 预测值，形状 (L,)
    :param y_true: 真实值，形状 (L,)
    :param epsilon: 一个小常数，防止除零错误
    :return: 损失值
    """
    # 计算余弦相似度
    dot_product = torch.dot(y_pred, y_true)
    norm_pred = torch.norm(y_pred)
    norm_true = torch.norm(y_true)
    cosine_sim = dot_product / (norm_pred * norm_true + epsilon)
    
    # 损失是 1 减去余弦相似度，越小越好
    loss = 1 - cosine_sim
    return loss

def pearson_correlation(x, y, dim=0, epsilon=1e-8):
    """
    计算数值稳定的皮尔森相关系数
    
    参数:
        x: 第一个输入张量
        y: 第二个输入张量
        dim: 计算相关系数的维度
        epsilon: 数值稳定性的小常数
        
    返回:
        皮尔森相关系数，范围在[-1, 1]
    """
    # 计算每个张量在指定维度上的均值
    mean_x = torch.mean(x, dim=dim, keepdim=True)
    mean_y = torch.mean(y, dim=dim, keepdim=True)
    
    # 计算中心化后的张量
    xm = x - mean_x
    ym = y - mean_y
    
    # 计算协方差
    # 使用 torch.sum 而不是 torch.dot 以支持批处理
    cov_xy = torch.sum(xm * ym, dim=dim)
    
    # 计算标准差
    # 添加 epsilon 以确保数值稳定性
    std_x = torch.sqrt(torch.sum(xm ** 2, dim=dim) + epsilon)
    std_y = torch.sqrt(torch.sum(ym ** 2, dim=dim) + epsilon)
    
    # 计算皮尔森相关系数
    corr = cov_xy / (std_x * std_y)
    
    # 确保结果在[-1, 1]范围内（处理数值误差）
    return torch.clamp(corr, min=-1.0, max=1.0)


def top2_gating(logits):
    # 获取Top-2专家
    top2_logits, top2_indices = torch.topk(logits, k=5, dim=-1)  # [N, L, 2]
    # 对Top-2权重进行softmax归一化
    top2_weights = F.softmax(top2_logits, dim=-1)  # [N, L, 2]
    
    # 创建稀疏权重矩阵
    weights = torch.zeros_like(logits)  # [N, L, 6]
    
    # 使用scatter_将Top-2权重填入对应位置
    weights.scatter_(-1, top2_indices, top2_weights)
    
    return weights

class PeakRMSELoss(nn.Module):
    """
    峰值RMSE损失函数，对峰值区域的误差给予更高的权重
    
    参数:
        window_size (int): 峰值周围的窗口大小
        peak_weight (float): 峰值区域的权重倍数
        threshold (float): 判定为峰值的阈值比例（相对于最大值）
    """
    def __init__(self, window_size=5, peak_weight=5.0, threshold=0.8):
        super().__init__()
        self.window_size = window_size
        self.peak_weight = peak_weight
        self.threshold = threshold
        
    def forward(self, pred, target):
        """
        计算峰值RMSE损失
        
        参数:
            pred (torch.Tensor): 预测值，形状为 [L]
            target (torch.Tensor): 目标值，形状为 [L]
            
        返回:
            torch.Tensor: 峰值RMSE损失
        """
        # 找出目标中的峰值位置
        max_val = torch.max(torch.abs(target))
        peak_mask = torch.abs(target) > (max_val * self.threshold)
        
        # 扩展峰值区域（考虑窗口）
        expanded_peak_mask = peak_mask.clone()
        for i in range(1, self.window_size + 1):
            # 向前扩展
            shifted_forward = torch.roll(peak_mask, shifts=-i, dims=0)
            # 向后扩展
            shifted_backward = torch.roll(peak_mask, shifts=i, dims=0)
            expanded_peak_mask = expanded_peak_mask | shifted_forward | shifted_backward
        
        # 计算平方误差
        squared_error = (pred - target) ** 2
        
        # 分别计算峰值区域和非峰值区域的RMSE
        peak_error = torch.sqrt(torch.mean(squared_error[expanded_peak_mask])) if expanded_peak_mask.sum() > 0 else torch.tensor(0.0, device=pred.device)
        non_peak_error = torch.sqrt(torch.mean(squared_error[~expanded_peak_mask])) if (~expanded_peak_mask).sum() > 0 else torch.tensor(0.0, device=pred.device)
        
        # 加权组合
        loss = self.peak_weight * peak_error + non_peak_error
        
        return loss

# 测试
if __name__ == "__main__":
    L = 256  # 序列长度
    y_pred = torch.randn(L)
    y_true = torch.randn(L)
    loss = cosine_similarity_loss(y_pred, y_true)
    print("损失值:", loss.item())


