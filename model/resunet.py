import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock1D(nn.Module):
    """带有残差连接的1D卷积块"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super(ResidualBlock1D, self).__init__()
        if mid_channels is None:
            mid_channels = out_channels
            
        # 主路径：双卷积
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels)
        )
        
        # 残差路径：如果输入输出通道数不同，使用1x1卷积进行调整
        self.skip_connection = nn.Sequential()
        if in_channels != out_channels:
            self.skip_connection = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
            
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        residual = self.skip_connection(x)
        out = self.double_conv(x)
        out += residual  # 添加残差连接
        return self.relu(out)

class ResDown1D(nn.Module):
    """带有残差连接的下采样模块"""
    def __init__(self, in_channels, out_channels):
        super(ResDown1D, self).__init__()
        self.maxpool = nn.MaxPool1d(kernel_size=2)
        self.res_block = ResidualBlock1D(in_channels, out_channels)
    
    def forward(self, x):
        x = self.maxpool(x)
        x = self.res_block(x)
        return x

class ResUp1D(nn.Module):
    """带有残差连接的上采样模块"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(ResUp1D, self).__init__()
        self.bilinear = bilinear
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='linear', align_corners=True)
            self.res_block = ResidualBlock1D(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose1d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.res_block = ResidualBlock1D(in_channels, out_channels)
    
    def forward(self, x1, x2):
        """
        x1: 来自下采样路径的上层输出（较低分辨率）
        x2: 跳跃连接中来自相应编码器层的特征（较高分辨率）
        """
        x1 = self.up(x1)
        # 若上采样后长度与 x2 不一致，做适当 padding
        diff = x2.size(2) - x1.size(2)
        if diff > 0:
            x1 = F.pad(x1, (diff // 2, diff - diff // 2))
        elif diff < 0:
            x2 = F.pad(x2, (-diff // 2, -diff + diff // 2))
        # 在通道维度上拼接
        x = torch.cat([x2, x1], dim=1)
        return self.res_block(x)

class OutConv1D(nn.Module):
    """最后的 1x1 卷积，将通道数映射到目标类别数"""
    def __init__(self, in_channels, out_channels):
        super(OutConv1D, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        return self.conv(x)

class ResUNet1D(nn.Module):
    """
    带有残差连接的1D U-Net网络
    输入张量形状为 (B, C, L)，
    最终输出形状为 (B, n_classes, L)。
    """
    def __init__(self, n_channels=126, n_classes=126, bilinear=True, use_dropout=False, dropout_rate=0.1):
        super(ResUNet1D, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.use_dropout = use_dropout

        # 编码器路径
        self.inc = ResidualBlock1D(n_channels, 64)
        self.down1 = ResDown1D(64, 128)
        self.down2 = ResDown1D(128, 256)
        self.down3 = ResDown1D(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = ResDown1D(512, 1024 // factor)
        
        # 解码器路径
        self.up1 = ResUp1D(1024, 512 // factor, bilinear)
        self.up2 = ResUp1D(512, 256 // factor, bilinear)
        self.up3 = ResUp1D(256, 128 // factor, bilinear)
        self.up4 = ResUp1D(128, 64, bilinear)
        self.outc = OutConv1D(64, n_classes)

        # 可选的dropout层
        if use_dropout:
            self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        x1 = self.inc(x)       # (B, 64, L)
        x2 = self.down1(x1)    # (B, 128, L/2)
        x3 = self.down2(x2)    # (B, 256, L/4)
        x4 = self.down3(x3)    # (B, 512, L/8)
        x5 = self.down4(x4)    # (B, 1024/f, L/16)
        
        if self.use_dropout:
            x5 = self.dropout(x5)
        
        x = self.up1(x5, x4)   # (B, 512/f, L/8)
        if self.use_dropout:
            x = self.dropout(x)
        
        x = self.up2(x, x3)    # (B, 256/f, L/4)
        if self.use_dropout:
            x = self.dropout(x)
        
        x = self.up3(x, x2)    # (B, 128/f, L/2)
        if self.use_dropout:
            x = self.dropout(x)
        
        x = self.up4(x, x1)    # (B, 64, L)
        if self.use_dropout:
            x = self.dropout(x)
        
        logits = self.outc(x)  # (B, n_classes, L)
        
        return logits

# 示例：创建模型并测试前向传播
if __name__ == '__main__':
    B, C, L = 4, 126, 256  # Batch 大小为 4，通道数 126，序列长度为 256
    model = ResUNet1D(n_channels=C, n_classes=10, bilinear=True, use_dropout=True)  # 假设最后分类类别数为 10
    x = torch.randn(B, C, L)
    output = model(x)
    print("输出形状：", output.shape)  # 期望输出形状 (B, 10, L)