import torch
import torch.nn as nn
import torch.nn.functional as F


class SmoothQuadraticLoss(nn.Module):
    """
    平滑二次损失函数
    
    在误差小于阈值时使用二次损失，大于阈值时使用线性损失，
    确保在阈值处平滑过渡（一阶导数连续）。
    
    公式:
    L(y, y_hat) = 0.5 * (y - y_hat)^2                  if |y - y_hat| <= delta
                  delta * (|y - y_hat| - 0.5 * delta)  if |y - y_hat| > delta
    
    参数:
        delta (float): 二次区域和线性区域之间的阈值
        reduction (str): 'none' | 'mean' | 'sum'
            'none': 不进行降维
            'mean': 返回所有元素的均值
            'sum': 返回所有元素的和
    """
    def __init__(self, delta=1.0, reduction='mean'):
        super(SmoothQuadraticLoss, self).__init__()
        self.delta = delta
        self.reduction = reduction
        
    def forward(self, pred, target):
        """
        计算平滑二次损失
        
        参数:
            pred (torch.Tensor): 预测值
            target (torch.Tensor): 目标值
            
        返回:
            torch.Tensor: 计算得到的损失值
        """
        # 计算预测值和目标值之间的差异
        diff = pred - target
        abs_diff = torch.abs(diff)
        
        # 应用平滑二次损失公式
        quadratic_mask = (abs_diff <= self.delta).float()
        linear_mask = (abs_diff > self.delta).float()
        
        # 二次区域损失: 0.5 * diff^2
        quadratic_loss = 0.5 * diff.pow(2) * quadratic_mask
        
        # 线性区域损失: delta * (|diff| - 0.5 * delta)
        linear_loss = self.delta * (abs_diff - 0.5 * self.delta) * linear_mask
        
        # 合并两种损失
        loss = quadratic_loss + linear_loss
        
        # 根据reduction参数进行降维
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss


class WeightedSmoothQuadraticLoss(nn.Module):
    """
    带权重的平滑二次损失函数
    
    允许为不同样本或特征分配不同的权重，
    在处理不平衡数据或某些特征更重要的情况下很有用。
    
    参数:
        delta (float): 二次区域和线性区域之间的阈值
        reduction (str): 'none' | 'mean' | 'sum'
    """
    def __init__(self, delta=1.0, reduction='mean'):
        super(WeightedSmoothQuadraticLoss, self).__init__()
        self.delta = delta
        self.reduction = reduction
        
    def forward(self, pred, target, weight=None):
        """
        计算带权重的平滑二次损失
        
        参数:
            pred (torch.Tensor): 预测值
            target (torch.Tensor): 目标值
            weight (torch.Tensor, optional): 每个样本或特征的权重
            
        返回:
            torch.Tensor: 计算得到的损失值
        """
        # 计算预测值和目标值之间的差异
        diff = pred - target
        abs_diff = torch.abs(diff)
        
        # 应用平滑二次损失公式
        quadratic_mask = (abs_diff <= self.delta).float()
        linear_mask = (abs_diff > self.delta).float()
        
        # 二次区域损失: 0.5 * diff^2
        quadratic_loss = 0.5 * diff.pow(2) * quadratic_mask
        
        # 线性区域损失: delta * (|diff| - 0.5 * delta)
        linear_loss = self.delta * (abs_diff - 0.5 * self.delta) * linear_mask
        
        # 合并两种损失
        loss = quadratic_loss + linear_loss
        
        # 应用权重（如果提供）
        if weight is not None:
            loss = loss * weight
        
        # 根据reduction参数进行降维
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss


class FocalSmoothQuadraticLoss(nn.Module):
    """
    结合Focal Loss思想的平滑二次损失函数
    
    通过引入gamma参数，对难样本（误差较大的样本）赋予更高的权重，
    使模型更关注这些样本，提高对难样本的学习能力。
    
    参数:
        delta (float): 二次区域和线性区域之间的阈值
        gamma (float): Focal Loss的聚焦参数，越大对难样本的关注越多
        alpha (float): 平衡因子，用于调整正负样本的权重
        reduction (str): 'none' | 'mean' | 'sum'
        scale_by_delta (bool): 是否使用delta对focal权重进行缩放
    """
    def __init__(self, delta=1.0, gamma=2.0, alpha=None, reduction='mean', scale_by_delta=True):
        super(FocalSmoothQuadraticLoss, self).__init__()
        self.delta = delta
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.scale_by_delta = scale_by_delta
        
    def forward(self, pred, target, weight=None):
        """
        计算Focal平滑二次损失
        
        参数:
            pred (torch.Tensor): 预测值
            target (torch.Tensor): 目标值
            weight (torch.Tensor, optional): 额外的样本权重
            
        返回:
            torch.Tensor: 计算得到的损失值
        """
        # 计算预测值和目标值之间的差异
        diff = pred - target
        abs_diff = torch.abs(diff)
        
        # 应用平滑二次损失公式
        quadratic_mask = (abs_diff <= self.delta).float()
        linear_mask = (abs_diff > self.delta).float()
        
        # 二次区域损失: 0.5 * diff^2
        quadratic_loss = 0.5 * diff.pow(2) * quadratic_mask
        
        # 线性区域损失: delta * (|diff| - 0.5 * delta)
        linear_loss = self.delta * (abs_diff - 0.5 * self.delta) * linear_mask
        
        # 合并两种损失
        base_loss = quadratic_loss + linear_loss
        
        # 计算Focal权重
        # 将误差归一化到[0,1]区间，以便应用focal loss思想
        if self.scale_by_delta:
            # 使用delta进行缩放，使得abs_diff/delta在[0,∞)范围内
            normalized_error = abs_diff / self.delta
        else:
            # 使用sigmoid将误差映射到(0,1)区间
            normalized_error = torch.sigmoid(abs_diff)
        
        # 应用focal loss的核心思想：(1-p)^gamma，这里p是归一化后的误差
        # 对于较大误差的样本，focal_weight会更大
        focal_weight = (normalized_error) ** self.gamma
        
        # 应用alpha平衡因子（如果提供）
        if self.alpha is not None:
            # 这里可以根据需要定义alpha的应用方式
            # 例如，可以基于误差大小应用不同的alpha值
            alpha_weight = torch.ones_like(base_loss) * self.alpha
            focal_weight = alpha_weight * focal_weight
        
        # 应用focal权重到基础损失
        loss = base_loss * focal_weight
        
        # 应用额外的样本权重（如果提供）
        if weight is not None:
            loss = loss * weight
        
        # 根据reduction参数进行降维
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss


class PearsonCorrelationLoss(nn.Module):
    """
    基于Pearson相关系数的损失函数
    
    最大化预测值和目标值之间的相关性。
    Pearson相关系数范围在[-1, 1]之间，1表示完全正相关，
    -1表示完全负相关，0表示无相关性。
    
    参数:
        reduction (str): 'none' | 'mean' | 'sum'
        epsilon (float): 用于数值稳定性的小常数
        abs_correlation (bool): 是否使用相关系数的绝对值
    """
    def __init__(self, reduction='mean', epsilon=1e-8, abs_correlation=False):
        super(PearsonCorrelationLoss, self).__init__()
        self.reduction = reduction
        self.epsilon = epsilon
        self.abs_correlation = abs_correlation
        
    def forward(self, pred, target):
        """
        计算基于Pearson相关系数的损失
        
        参数:
            pred (torch.Tensor): 预测值，形状为 [batch_size, sequence_length]
            target (torch.Tensor): 目标值，形状为 [batch_size, sequence_length]
            
        返回:
            torch.Tensor: 计算得到的损失值
        """
        # 确保输入是二维的 [batch_size, sequence_length]
        if pred.dim() == 1:
            pred = pred.unsqueeze(0)
        if target.dim() == 1:
            target = target.unsqueeze(0)
            
        batch_size = pred.size(0)
        
        # 计算每个样本的Pearson相关系数
        pred_mean = pred.mean(dim=1, keepdim=True)
        target_mean = target.mean(dim=1, keepdim=True)
        
        pred_centered = pred - pred_mean
        target_centered = target - target_mean
        
        pred_std = torch.sqrt(torch.sum(pred_centered ** 2, dim=1) + self.epsilon)
        target_std = torch.sqrt(torch.sum(target_centered ** 2, dim=1) + self.epsilon)
        
        correlation = torch.sum(pred_centered * target_centered, dim=1) / (pred_std * target_std + self.epsilon)
        
        # 处理相关系数
        if self.abs_correlation:
            # 使用相关系数的绝对值，最大化正相关或负相关
            loss = 1.0 - torch.abs(correlation)
        else:
            # 直接使用负相关系数，最大化正相关
            loss = -correlation
        
        # 根据reduction参数进行降维
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss


def pearson_correlation(pred, target, epsilon=1e-8):
    """
    计算Pearson相关系数
    
    参数:
        pred (torch.Tensor): 预测值
        target (torch.Tensor): 目标值
        epsilon (float): 用于数值稳定性的小常数
        
    返回:
        torch.Tensor: Pearson相关系数
    """
    # 确保输入是二维的 [batch_size, sequence_length]
    if pred.dim() == 1:
        pred = pred.unsqueeze(0)
    if target.dim() == 1:
        target = target.unsqueeze(0)
        
    # 计算每个样本的Pearson相关系数
    pred_mean = pred.mean(dim=1, keepdim=True)
    target_mean = target.mean(dim=1, keepdim=True)
    
    pred_centered = pred - pred_mean
    target_centered = target - target_mean
    
    pred_std = torch.sqrt(torch.sum(pred_centered ** 2, dim=1) + epsilon)
    target_std = torch.sqrt(torch.sum(target_centered ** 2, dim=1) + epsilon)
    
    correlation = torch.sum(pred_centered * target_centered, dim=1) / (pred_std * target_std + epsilon)
    
    return correlation.mean()


class WeightedPearsonCorrelationLoss(nn.Module):
    """
    带权重的Pearson相关系数损失函数
    
    允许为序列中的不同时间点分配不同的权重，
    在某些时间点更重要的情况下很有用。
    
    参数:
        reduction (str): 'none' | 'mean' | 'sum'
        epsilon (float): 用于数值稳定性的小常数
        abs_correlation (bool): 是否使用相关系数的绝对值
    """
    def __init__(self, reduction='mean', epsilon=1e-8, abs_correlation=False):
        super(WeightedPearsonCorrelationLoss, self).__init__()
        self.reduction = reduction
        self.epsilon = epsilon
        self.abs_correlation = abs_correlation
        
    def forward(self, pred, target, weight=None):
        """
        计算带权重的Pearson相关系数损失
        
        参数:
            pred (torch.Tensor): 预测值，形状为 [batch_size, sequence_length]
            target (torch.Tensor): 目标值，形状为 [batch_size, sequence_length]
            weight (torch.Tensor, optional): 每个时间点的权重，形状为 [batch_size, sequence_length]
            
        返回:
            torch.Tensor: 计算得到的损失值
        """
        # 确保输入是二维的 [batch_size, sequence_length]
        if pred.dim() == 1:
            pred = pred.unsqueeze(0)
        if target.dim() == 1:
            target = target.unsqueeze(0)
            
        batch_size = pred.size(0)
        
        # 如果没有提供权重，则使用均匀权重
        if weight is None:
            weight = torch.ones_like(pred)
        elif weight.dim() == 1:
            weight = weight.unsqueeze(0)
        
        # 归一化权重，使其和为1
        weight_sum = weight.sum(dim=1, keepdim=True)
        normalized_weight = weight / (weight_sum + self.epsilon)
        
        # 计算加权均值
        pred_mean = (pred * normalized_weight).sum(dim=1, keepdim=True)
        target_mean = (target * normalized_weight).sum(dim=1, keepdim=True)
        
        # 计算加权中心化数据
        pred_centered = pred - pred_mean
        target_centered = target - target_mean
        
        # 计算加权协方差和标准差
        weighted_cov = (pred_centered * target_centered * normalized_weight).sum(dim=1)
        weighted_pred_var = (pred_centered ** 2 * normalized_weight).sum(dim=1)
        weighted_target_var = (target_centered ** 2 * normalized_weight).sum(dim=1)
        
        # 计算加权相关系数
        correlation = weighted_cov / (torch.sqrt(weighted_pred_var * weighted_target_var) + self.epsilon)
        
        # 处理相关系数
        if self.abs_correlation:
            # 使用相关系数的绝对值，最大化正相关或负相关
            loss = 1.0 - torch.abs(correlation)
        else:
            # 直接使用负相关系数，最大化正相关
            loss = -correlation
        
        # 根据reduction参数进行降维
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss


def freq_loss (pred, target):
    loss_feq = (torch.fft.rfft(pred) - torch.fft.rfft(target)).abs().mean()
    return loss_feq


class WingLoss(nn.Module):
    """
    Wing Loss损失函数
    
    Wing Loss对小误差使用类似L1的线性惩罚，对大误差使用对数惩罚，
    在人脸关键点检测等精细回归任务中表现优异。
    
    公式:
    L(y, y_hat) = w * ln(1 + |y - y_hat|/epsilon)         if |y - y_hat| < w
                  |y - y_hat| - C                         if |y - y_hat| >= w
    
    其中C = w - w * ln(1 + w/epsilon)，确保在|y - y_hat| = w处连续。
    
    参数:
        w (float): 控制线性和非线性区域的分界点
        epsilon (float): 控制曲线的曲率
        reduction (str): 'none' | 'mean' | 'sum'
    """
    def __init__(self, w=10.0, epsilon=2.0, reduction='mean'):
        super(WingLoss, self).__init__()
        self.w = w
        self.epsilon = epsilon
        self.reduction = reduction
        # 预计算常数C，确保损失函数在w处连续
        self.C = self.w - self.w * torch.log(torch.tensor(1.0 + self.w / self.epsilon))
        
    def forward(self, pred, target, weight=None):
        """
        计算Wing Loss
        
        参数:
            pred (torch.Tensor): 预测值
            target (torch.Tensor): 目标值
            weight (torch.Tensor, optional): 样本权重
            
        返回:
            torch.Tensor: 计算得到的损失值
        """
        # 计算预测值和目标值之间的差异
        diff = torch.abs(pred - target)
        
        # 应用Wing Loss公式
        wing_mask = (diff < self.w).float()
        other_mask = (diff >= self.w).float()
        
        # 对于小误差区域，使用对数函数
        wing_loss = self.w * torch.log(1.0 + diff / self.epsilon) * wing_mask
        
        # 对于大误差区域，使用线性函数
        other_loss = (diff - self.C) * other_mask
        
        # 合并两种损失
        loss = wing_loss + other_loss
        
        # 应用权重（如果提供）
        if weight is not None:
            loss = loss * weight
        
        # 根据reduction参数进行降维
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss


class AdaptiveWingLoss(nn.Module):
    """
    自适应Wing Loss损失函数
    
    对Wing Loss的改进版本，通过引入自适应参数，
    使损失函数能够根据目标值的大小自动调整惩罚强度。
    
    参数:
        w (float): 控制线性和非线性区域的分界点
        epsilon (float): 控制曲线的曲率
        theta (float): 控制自适应权重的参数
        alpha (float): 控制自适应权重的参数
        reduction (str): 'none' | 'mean' | 'sum'
    """
    def __init__(self, w=14.0, epsilon=1.0, theta=0.5, alpha=2.1, reduction='mean'):
        super(AdaptiveWingLoss, self).__init__()
        self.w = w
        self.epsilon = epsilon
        self.theta = theta
        self.alpha = alpha
        self.reduction = reduction
        # 预计算常数A和C
        self.A = self.w * (1.0 / (1.0 + torch.pow(self.theta / self.epsilon, self.alpha - 1.0)))
        self.C = self.w - self.A
        
    def forward(self, pred, target, weight=None):
        """
        计算自适应Wing Loss
        
        参数:
            pred (torch.Tensor): 预测值
            target (torch.Tensor): 目标值
            weight (torch.Tensor, optional): 样本权重
            
        返回:
            torch.Tensor: 计算得到的损失值
        """
        # 计算预测值和目标值之间的差异
        diff = torch.abs(pred - target)
        
        # 计算自适应权重
        # 对于目标值较大的区域，给予更高的权重
        omega = torch.pow(self.theta / (target + self.theta), self.alpha)
        
        # 应用自适应Wing Loss公式
        wing_mask = (diff < self.w).float()
        other_mask = (diff >= self.w).float()
        
        # 对于小误差区域，使用自适应对数函数
        wing_loss = self.A * torch.log(1.0 + torch.pow(diff / self.epsilon, self.alpha - 1.0)) * wing_mask
        
        # 对于大误差区域，使用线性函数
        other_loss = (diff - self.C) * other_mask
        
        # 合并两种损失并应用自适应权重
        loss = (wing_loss + other_loss) * omega
        
        # 应用额外的权重（如果提供）
        if weight is not None:
            loss = loss * weight
        
        # 根据reduction参数进行降维
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss
