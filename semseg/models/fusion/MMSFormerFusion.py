import torch
import torch.nn as nn
import torch.nn.init as init
from torch import Tensor

class ChannelAttentionBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(ChannelAttentionBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

        # Initialize linear layers with Kaiming initialization
        for m in self.fc:
            if isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x, H, W):
        B, _, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return (x * y.expand_as(x)).flatten(2).transpose(1, 2)

class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x: Tensor, H, W) -> Tensor:
        B, _, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)

    
class CustomDWConv(nn.Module):
    def __init__(self, dim, kernel):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel, 1, padding='same', groups=dim)

        # Apply Kaiming initialization with fan-in to the dwconv layer
        init.kaiming_normal_(self.dwconv.weight, mode='fan_in', nonlinearity='relu')

    def forward(self, x: Tensor, H, W) -> Tensor:
        B, _, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


class CustomPWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.pwconv = nn.Conv2d(dim, dim, 1)
        self.bn = nn.BatchNorm2d(dim)

        # Initialize pwconv layer with Kaiming initialization
        init.kaiming_normal_(self.pwconv.weight, mode='fan_in', nonlinearity='relu')

    def forward(self, x: Tensor, H, W) -> Tensor:
        B, _, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.bn(self.pwconv(x))
        return x.flatten(2).transpose(1, 2)



class MixFFN(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.fc1 = nn.Linear(c1, c2)
        self.pwconv1 = CustomPWConv(c2)
        self.dwconv3 = CustomDWConv(c2, 3)
        self.dwconv5 = CustomDWConv(c2, 5)
        self.dwconv7 = CustomDWConv(c2, 7)
        self.pwconv2 = CustomPWConv(c2)
        self.fc2 = nn.Linear(c2, c1)

        # Initialize fc1 layer with Kaiming initialization
        init.kaiming_normal_(self.fc1.weight, mode='fan_in', nonlinearity='relu')
        init.kaiming_normal_(self.fc2.weight, mode='fan_in', nonlinearity='relu')
        
    def forward(self, x: Tensor, H, W) -> Tensor:
        x = self.fc1(x)
        x = self.pwconv1(x, H, W)
        x1 = self.dwconv3(x, H, W)
        x2 = self.dwconv5(x, H, W)
        x3 = self.dwconv7(x, H, W)
        return self.fc2(F.gelu(self.pwconv2(x + x1 + x2 + x3, H, W)))


# class FusionBlock(nn.Module):
#     def __init__(self, channels, reduction=16, num_modals=2):
#         super(FusionBlock, self).__init__()
#         self.channels = channels
#         self.reduction = reduction
#         self.num_modals = num_modals

#         self.liner_fusion_layers = nn.ModuleList([
#             nn.Linear(self.channels[0]*self.num_modals, self.channels[0]),
#             nn.Linear(self.channels[1]*self.num_modals, self.channels[1]),
#             nn.Linear(self.channels[2]*self.num_modals, self.channels[2]),
#             nn.Linear(self.channels[3]*self.num_modals, self.channels[3]),
#         ])
        
#         self.mix_ffn = nn.ModuleList([
#             MixFFN(self.channels[0], self.channels[0]),
#             MixFFN(self.channels[1], self.channels[1]),
#             MixFFN(self.channels[2], self.channels[2]),
#             MixFFN(self.channels[3], self.channels[3]),
#         ])

#         self.channel_attns = nn.ModuleList([
#             ChannelAttentionBlock(self.channels[0]),
#             ChannelAttentionBlock(self.channels[1]),
#             ChannelAttentionBlock(self.channels[2]),
#             ChannelAttentionBlock(self.channels[3]),
#         ])

#         # Initialize linear fusion layers with Kaiming initialization
#         for linear_layer in self.liner_fusion_layers:
#             init.kaiming_normal_(linear_layer.weight, mode='fan_in', nonlinearity='relu')

#     def forward(self, x, layer_idx):
#         B, C, H, W = x[0].shape
#         x = torch.cat(x, dim=1)
#         x = x.flatten(2).transpose(1, 2)
#         x_sum = self.liner_fusion_layers[layer_idx](x)
#         x_sum = self.mix_ffn[layer_idx](x_sum, H, W) + self.channel_attns[layer_idx](x_sum, H, W)
#         return x_sum.reshape(B, H, W, -1).permute(0, 3, 1, 2)
    
class FusionBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        """
        FusionBlock 用于融合两个模态的特征。

        Args:
            channel (list): 每一层的通道数 。
            reduction (int): 通道注意力的缩减比。
        """
        super(FusionBlock, self).__init__()
        self.channel = channel
        self.reduction = reduction

        # 定义线性融合层，适用于两模态输入
        self.linear_fusion = nn.Linear(2 * self.channel, self.channel)
        # 定义每层的混合前馈网络
        self.mix_ffn = MixFFN(self.channel, self.channel)

        
        # 定义每层的通道注意力模块
        self.channel_attns = ChannelAttentionBlock(self.channel)

        # 初始化线性融合层权重

        init.kaiming_normal_(self.linear_fusion.weight, mode='fan_in', nonlinearity='relu')

    def forward(self, x):
        """
        前向传播。

        Args:
            x (list): 包含两个模态特征的列表 [x1, x2]，每个张量的形状为 (B, C, H, W)。

        Returns:
            Tensor: 融合后的特征，形状为 (B, C, H, W)。
        """
        # 提取输入模态
        x1, x2 = x
        B, C, H, W = x1.shape

        # 将两个模态特征在通道维度拼接
        x_concat = torch.cat([x1, x2], dim=1)  # 维度变为 (B, 2*C, H, W)

        # 将特征展开到序列形式
        x_concat = x_concat.flatten(2).transpose(1, 2)  # 维度变为 (B, H*W, 2*C)

        # 通过线性融合层，将维度从 2*C 降为 C
        x_fused = self.linear_fusion(x_concat)  # 维度变为 (B, H*W, C)

        # 混合前馈网络与通道注意力模块
        x_fused = self.mix_ffn(x_fused, H, W) + self.channel_attns(x_fused, H, W)

        # 恢复张量形状 (B, C, H, W)
        return x_fused.reshape(B, H, W, -1).permute(0, 3, 1, 2)