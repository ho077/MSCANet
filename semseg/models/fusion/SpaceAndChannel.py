import torch
import torch.nn as nn
class SpatialAttentionFusionBlock(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttentionFusionBlock, self).__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd."
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        # 学习两个模态的权重
        self.alpha = nn.Parameter(torch.tensor(0.5))  # SAR 模态权重
        self.beta = nn.Parameter(torch.tensor(0.5))  # OPT 模态权重

    def forward(self, x):
        # x 是一个列表 [opt_features, sar_features]
        opt, sar = x
        # 分别计算 opt 和 sar 的池化特征
        opt_max_pool = torch.max(opt, dim=1, keepdim=True).values
        opt_avg_pool = torch.mean(opt, dim=1, keepdim=True)
        sar_max_pool = torch.max(sar, dim=1, keepdim=True).values
        sar_avg_pool = torch.mean(sar, dim=1, keepdim=True)

        # 分别生成 opt 和 sar 的空间注意力图
        opt_pool = torch.cat([opt_max_pool, opt_avg_pool], dim=1)
        sar_pool = torch.cat([sar_max_pool, sar_avg_pool], dim=1)
        opt_attention = self.sigmoid(self.conv(opt_pool))
        sar_attention = self.sigmoid(self.conv(sar_pool))

        # 加权融合空间注意力图
        fused_attention = self.alpha * sar_attention + self.beta * opt_attention
        # 对两个模态特征进行加权
        fused_feature = (opt + sar) * fused_attention
        return fused_feature

class ChannelAttentionFusionBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttentionFusionBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        # 学习两个模态的权重
        self.alpha = nn.Parameter(torch.tensor(0.5))  # SAR 模态权重
        self.beta = nn.Parameter(torch.tensor(0.5))  # OPT 模态权重

    def forward(self, x):
        # x 是一个列表 [opt_features, sar_features]
        opt, sar = x
        b, c, _, _ = opt.size()
        
        # 分别计算 opt 和 sar 的池化特征
        opt_avg_out = self.fc(self.avg_pool(opt).view(b, c))
        opt_max_out = self.fc(self.max_pool(opt).view(b, c))
        sar_avg_out = self.fc(self.avg_pool(sar).view(b, c))
        sar_max_out = self.fc(self.max_pool(sar).view(b, c))

        # 分别生成 opt 和 sar 的通道注意力图
        opt_attention = self.sigmoid(opt_avg_out + opt_max_out).view(b, c, 1, 1)
        sar_attention = self.sigmoid(sar_avg_out + sar_max_out).view(b, c, 1, 1)

        # 加权融合通道注意力图
        fused_attention = self.alpha * sar_attention + self.beta * opt_attention
        # 对两个模态特征进行加权融合
        fused_feature = (opt + sar) * fused_attention
        return fused_feature

