from functools import partial

import torch
import torch.nn as nn

import numpy as np
import sys
sys.path.insert(0, 'E:\\code\\python\\MMSFormer')
# print(sys.path)
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models import checkpoint_seq
from timm.layers import trunc_normal_, DropPath
from timm.models import register_model
from semseg.models.backbones import *
import torch.nn.functional as F
import pywt
from semseg.models.decoder import prediction_decoder
from semseg.models.inceptioncovnext import inceptionnext_tiny as inception_tiny
import torch.nn.init as init
from torch import Tensor
from functools import partial


class WaveletDenoise(nn.Module):
    def __init__(self, in_channels,wavelet='haar', mode='symmetric', threshold=0.1,threshold_mode="soft"):
        """
        初始化小波去噪模块。
        :param wavelet: 使用的小波类型 (如 'db1', 'haar', 等)。
        :param mode: 边界处理模式 (如 'symmetric', 'periodization', 等)。
        :param threshold: 阈值，用于高频系数的去噪处理。
        """   
        super().__init__()     
        self.in_channels = in_channels
        self.wavelet = wavelet
        self.mode = mode
        self.threshold = threshold
        self.threshold_mode=threshold_mode
        
    def forward(self, x):
        """
        对 3 通道 SAR 图像进行去噪。
        :param x: 输入图像 (N, C, H, W)，3 通道的 SAR 图像 (C=3)，且三个通道相同。
        :return: 去噪后的图像 (N, C, H, W)。
        """
        batch_size, channels, height, width = x.size()

        # 处理批量中的每张图像
        output = torch.zeros_like(x)  # 初始化去噪后的图像
        for i in range(batch_size):
            # 转为 NumPy 格式处理单通道
            img_np = x[i, 0].cpu().detach().numpy()
            
            # 小波分解
            coeffs = pywt.dwt2(img_np, wavelet=self.wavelet, mode=self.mode)
            cA, (cH, cV, cD) = coeffs
            # self.threshold = np.median(np.abs(coeffs[-1][-1])) / 0.6745
            # 使用 pywt.threshold 进行阈值化
            cH = pywt.threshold(cH, value=self.threshold, mode=self.threshold_mode)
            cV = pywt.threshold(cV, value=self.threshold, mode=self.threshold_mode)
            cD = pywt.threshold(cD, value=self.threshold, mode=self.threshold_mode)

            # 小波重构
            coeffs_denoised = (cA, (cH, cV, cD))
            img_denoised = pywt.idwt2(coeffs_denoised, wavelet=self.wavelet, mode=self.mode)

            # 将去噪后的图像赋值到所有通道
            for c in range(channels):
                output[i, c, :, :] = torch.tensor(img_denoised, device=x.device)
        return output



class InceptionDWConv2d(nn.Module):
    """ Inception depthweise convolution
    """

    def __init__(self, in_channels, square_kernel_size=3, band_kernel_size=11, branch_ratio=0.125):
        super().__init__()

        gc = int(in_channels * branch_ratio)  # channel numbers of a convolution branch
        self.dwconv_hw = nn.Conv2d(gc, gc, square_kernel_size, padding=square_kernel_size // 2, groups=gc)
        self.dwconv_w = nn.Conv2d(gc, gc, kernel_size=(1, band_kernel_size), padding=(0, band_kernel_size // 2),
                                  groups=gc)
        self.dwconv_h = nn.Conv2d(gc, gc, kernel_size=(band_kernel_size, 1), padding=(band_kernel_size // 2, 0),
                                  groups=gc)
        self.split_indexes = (in_channels - 3 * gc, gc, gc, gc)

    def forward(self, x):
        if isinstance(x, list):
            x = torch.stack(x)
        x_id, x_hw, x_w, x_h = torch.split(x, self.split_indexes, dim=1)
        return torch.cat(
            (x_id, self.dwconv_hw(x_hw), self.dwconv_w(x_w), self.dwconv_h(x_h)),
            dim=1,
        )
    
def to_2tuple(x):
    if isinstance(x, int):
        return x, x
    elif isinstance(x, tuple):
        assert len(x) == 2
        return x
    else:
        raise ValueError('Value should be either an int or tuple of length 2.')






class conv_block(nn.Module):
    """
    Convolution Block 
    """
    def __init__(self, in_ch, out_ch):
        super(conv_block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True))

    def forward(self, x):
        return self.conv(x)

class up_conv(nn.Module):
    """
    Up Convolution Block
    """
    def __init__(self, in_ch, out_ch):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.up(x)

class unet_decoder(nn.Module):
    """
    UNet Decoder
    """
    def __init__(self, feature_channels, num_classes):
        """
        Args:
            feature_channels: List of input channels of the 4 features (e.g., [64, 128, 256, 512])
            num_classes: Number of output classes (output channels)
        """
        super(unet_decoder, self).__init__()
        
        # 解码阶段
        self.up4 = up_conv(feature_channels[3], feature_channels[2])
        self.up_conv4 = conv_block(feature_channels[2] + feature_channels[2], feature_channels[2])
        
        self.up3 = up_conv(feature_channels[2], feature_channels[1])
        self.up_conv3 = conv_block(feature_channels[1] + feature_channels[1], feature_channels[1])
        
        self.up2 = up_conv(feature_channels[1], feature_channels[0])
        self.up_conv2 = conv_block(feature_channels[0] + feature_channels[0], feature_channels[0])
        
        # 最终卷积层
        self.final_conv = nn.Conv2d(feature_channels[0], num_classes, kernel_size=1, stride=1, padding=0)

        # 上采样到原图分辨率
        self.up_to_original = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)

    def forward(self, features):
        """
        Args:
            features: List of 4 feature maps in order [f1, f2, f3, f4] (from smallest to largest resolution)
        """
        f1, f2, f3, f4 = features
        
        # f4 -> f3
        d4 = self.up4(f4)
        d4 = torch.cat((f3, d4), dim=1)
        d4 = self.up_conv4(d4)
        
        # f3 -> f2
        d3 = self.up3(d4)
        d3 = torch.cat((f2, d3), dim=1)
        d3 = self.up_conv3(d3)
        
        # f2 -> f1
        d2 = self.up2(d3)
        d2 = torch.cat((f1, d2), dim=1)
        d2 = self.up_conv2(d2)

        # 上采样到原图分辨率
        out = self.up_to_original(d2)

        # 输出最终特征图
        out = self.final_conv(out)
        return out



class MultimodalAttention(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MultimodalAttention, self).__init__()
        
        # 定义输入特征的线性变换层
        self.query_opt = nn.Conv2d(input_dim, output_dim//2, kernel_size=1)
        self.key_opt = nn.Conv2d(input_dim, output_dim//2, kernel_size=1)
        self.value_opt = nn.Conv2d(input_dim, output_dim//2, kernel_size=1)

        self.query_sar = nn.Conv2d(input_dim, output_dim//2, kernel_size=1)
        self.key_sar = nn.Conv2d(input_dim, output_dim//2, kernel_size=1)
        self.value_sar = nn.Conv2d(input_dim, output_dim//2, kernel_size=1)

    def forward(self, F_opt, F_sar):
        """
        F_opt: 光学图像特征，shape: (B, C, H, W)
        F_sar: SAR图像特征，shape: (B, C, H, W)
        """

        # 计算查询、键和值
        Q_opt = self.query_opt(F_opt)  # (B, output_dim, H, W)
        K_opt = self.key_opt(F_opt)    # (B, output_dim, H, W)
        V_opt = self.value_opt(F_opt)  # (B, output_dim, H, W)

        Q_sar = self.query_sar(F_sar)  # (B, output_dim, H, W)
        K_sar = self.key_sar(F_sar)    # (B, output_dim, H, W)
        V_sar = self.value_sar(F_sar)  # (B, output_dim, H, W)

        # 计算自注意力
        A_opt = self.scaled_dot_product_attention(Q_opt, K_opt, V_opt)
        A_sar = self.scaled_dot_product_attention(Q_sar, K_sar, V_sar)

        F_fused = torch.cat([A_opt, A_sar], dim=1)

        return F_fused

    def scaled_dot_product_attention(self, Q, K, V):
        """
        计算 scaled dot-product attention
        Q: 查询，shape: (B, output_dim, H, W)
        K: 键，shape: (B, output_dim, H, W)
        V: 值，shape: (B, output_dim, H, W)
        """
        B, C, H, W = Q.shape
        Q = Q.view(B, C, -1)  # 展平为 (B, H*W, C)
        K = K.view(B, C, -1)  # 展平为 (B, H*W, C)
        V = V.view(B, C, -1)  # 展平为 (B, H*W, C)

        # 计算注意力得分
        d_k = Q.size(2)
        scores = torch.matmul(Q, K.transpose(1, 2)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32) + 1e-8)  # (B, H*W, H*W)
        
        attention_weights = F.softmax(scores - scores.max(dim=-1, keepdim=True)[0], dim=-1)

        # attention_weights = F.softmax(scores, dim=-1)  # (B, H*W, H*W)

        # 计算加权输出
        output = torch.matmul(attention_weights, V)  # (B, H*W, C)

        # 恢复空间维度
        output = output.view(B, C, H, W)  # (B, C, H, W)
        return output


class MultiModalFusion(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiModalFusion, self).__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        self.cross_modal_attention = nn.MultiheadAttention(embed_dim=in_channels, num_heads=8)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, opt_features, sar_features):
        # Cross-modal Attention
        B, C, H, W = opt_features.shape
        opt_flat = opt_features.flatten(2).transpose(1, 2)  # [B, C, H*W] -> [B, H*W, C]
        sar_flat = sar_features.flatten(2).transpose(1, 2)
        fused_flat, _ = self.cross_modal_attention(opt_flat, sar_flat, sar_flat)
        fused = fused_flat.transpose(1, 2).reshape(B, C, H, W)

        # Channel Attention
        ca_weight = self.channel_attention(fused)
        fused = fused * ca_weight

        # Spatial Attention
        avg_out = torch.mean(fused, dim=1, keepdim=True)
        max_out, _ = torch.max(fused, dim=1, keepdim=True)
        sa_weight = self.spatial_attention(torch.cat([avg_out, max_out], dim=1))
        fused = fused * sa_weight

        # Final Convolution
        fused = self.conv(fused)
        return fused

class IntermodalFusionBlock(nn.Module):
    def __init__(self, channels, reduction_ratio=4):
        """
        Intermodal Fusion Block

        Args:
            channels (int): Number of input/output channels.
            reduction_ratio (int): Reduction ratio for channel attention.
        """
        super(IntermodalFusionBlock, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Fully connected layer to generate channel attention
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction_ratio, channels, bias=False),
            nn.Softmax(dim=1)  # Softmax for intermodal attention weights
        )

    def forward(self, opt, sar):
        """
        Forward pass for intermodal fusion.

        Args:
            opt (torch.Tensor): Optical input feature map of shape (B, C, H, W).
            sar (torch.Tensor): SAR input feature map of shape (B, C, H, W).

        Returns:
            torch.Tensor: Fused feature map of shape (B, C, H, W).
        """
        # Fuse features using element-wise addition
        fused = opt + sar

        # Global average pooling to obtain channel descriptors
        b, c, h, w = fused.size()
        avg_pooled = self.global_avg_pool(fused).view(b, c)

        # Generate attention weights for optical and SAR inputs
        attention_weights = self.fc(avg_pooled)  # Shape: (B, C)
        
        opt_weight, sar_weight = torch.chunk(attention_weights, 2, dim=1)  # Split weights

        # Apply attention to each modality
        # print(opt.shape)
        # print(opt_weight.shape)
        opt_attended = opt * opt_weight.view(b, c // 2, 1, 1).repeat(1, 2, h, w)
        sar_attended = sar * sar_weight.view(b, c // 2, 1, 1).repeat(1, 2, h, w)

        # Combine attended features
        output = opt_attended + sar_attended
        return output

class AdaptiveFusionBlock(nn.Module):
    def __init__(self, channels, reduction_ratio=4):
        """
        Multimodal Adaptive Fusion Block (MAFB)

        Args:
            channels (int): Number of input/output channels.
            reduction_ratio (int): Reduction ratio for channel attention.
        """
        super(AdaptiveFusionBlock, self).__init__()

        # Spatial attention block
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        # Channel attention block
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_fc = nn.Sequential(
            nn.Linear(channels, channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction_ratio, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, opt, sar):
        """
        Forward pass for the multimodal fusion block.

        Args:
            opt (torch.Tensor): Optical input feature map of shape (B, C, H, W).
            sar (torch.Tensor): SAR input feature map of shape (B, C, H, W).

        Returns:
            torch.Tensor: Fused feature map of shape (B, C, H, W).
        """
        # Step 1: Element-wise summation
        fused = opt + sar

        # Step 2: Spatial attention
        spatial_weights = self.spatial_attention(fused)  # Shape: (B, 1, H, W)
        spatially_attended = fused * spatial_weights

        # Step 3: Channel attention
        b, c, _, _ = fused.size()
        avg_pooled = self.global_avg_pool(spatially_attended).view(b, c)  # Shape: (B, C)
        channel_weights = self.channel_fc(avg_pooled).view(b, c, 1, 1)  # Shape: (B, C, 1, 1)
        channel_attended = fused * channel_weights

        # Step 4: Combine features
        output = spatially_attended + channel_attended
        return output

class MultiScaleFusion(nn.Module):
    def __init__(self, channels, reduction_ratio=4, num_scales=4):
        """
        Multimodal Feature Fusion Module based on PACSCNet concepts.

        Args:
            channels (int): Number of input/output channels.
            reduction_ratio (int): Reduction ratio for channel attention.
            num_scales (int): Number of scales for multiscale refinement.
        """
        super(MultiScaleFusion, self).__init__()

        # Channel attention
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_fc = nn.Sequential(
            nn.Linear(channels, channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction_ratio, channels, bias=False),
            nn.Sigmoid()
        )

        # Spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        # Multiscale fusion
        self.dilated_convs = nn.ModuleList([
            nn.Conv2d(channels, channels, kernel_size=3, padding=scale, dilation=scale, bias=False)
            for scale in range(1, num_scales + 1)
        ])
        self.conv_layer = nn.Sequential(
            nn.Conv2d(4*channels, channels, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(channels)  
        )
    def forward(self, opt, sar):
        """
        Forward pass for the multimodal fusion module.

        Args:
            opt (torch.Tensor): Optical input feature map of shape (B, C, H, W).
            sar (torch.Tensor): SAR input feature map of shape (B, C, H, W).

        Returns:
            torch.Tensor: Fused feature map of shape (B, C, H, W).
        """
        # Step 1: Element-wise summation
        fused = opt + sar

        # Step 2: Channel attention
        b, c, _, _ = fused.size()
        avg_pooled = self.global_avg_pool(fused).view(b, c)
        channel_weights = self.channel_fc(avg_pooled).view(b, c, 1, 1)
        channel_attended = fused * channel_weights

        # Step 3: Spatial attention
        spatial_weights = self.spatial_attention(channel_attended)
        spatially_attended = channel_attended * spatial_weights

        # Step 4: Multiscale fusion
        multiscale_features = [conv(spatially_attended) for conv in self.dilated_convs]
        fused_multiscale = torch.cat(multiscale_features, dim=1)

        # print(fused_multiscale.shape)

        # # Step 5: Final output
        # output = fused_multiscale.mean(dim=1, keepdim=True)  # Averaging across scales

        output = self.conv_layer(fused_multiscale)
        return output

class TokenFusion(nn.Module):
    def __init__(self, channels, fusion_threshold=0.01):
        """
        多模态特征融合模块
        Args:
            channels (int): 输入特征图的通道数。
            fusion_threshold (float): 用于动态融合的阈值。
        """
        super(TokenFusion, self).__init__()
        self.channels = channels
        self.fusion_threshold = fusion_threshold

        # 定义模态间特征投影层
        self.opt_projection = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.sar_projection = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # 残差位置对齐
        self.residual_positional_alignment = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, opt_features, sar_features):
        """
        前向传播
        Args:
            opt_features (Tensor): 光学 (optical) 特征图，形状为 (B, C, H, W)。
            sar_features (Tensor): SAR 特征图，形状为 (B, C, H, W)。
        Returns:
            fused_features (Tensor): 融合后的特征图，形状为 (B, C, H, W)。
        """
        # 计算重要性得分
        opt_scores = torch.sigmoid(opt_features.mean(dim=(2, 3), keepdim=True))
        sar_scores = torch.sigmoid(sar_features.mean(dim=(2, 3), keepdim=True))

        # 动态掩码
        opt_mask = (opt_scores >= self.fusion_threshold).float()
        sar_mask = (sar_scores >= self.fusion_threshold).float()

        # 模态间特征替代
        fused_opt = opt_features * opt_mask + self.sar_projection(sar_features) * (1 - opt_mask)
        fused_sar = sar_features * sar_mask + self.opt_projection(opt_features) * (1 - sar_mask)

        # 融合特征
        fused_features = (fused_opt + fused_sar) / 2

        # 添加残差位置对齐
        fused_features += self.residual_positional_alignment

        return fused_features


class ResidualFusionBlock(nn.Module):
    def __init__(self, in_channels):
        super(ResidualFusionBlock, self).__init__()
        # Residual units for modality-specific features
        self.opt_residual = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.sar_residual = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)

        # Gated fusion unit
        self.gate_opt_to_fusion = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.gate_sar_to_fusion = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.gate_fusion_to_opt = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.gate_fusion_to_sar = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        # Fusion convolution
        self.fusion_conv = nn.Conv2d(2 * in_channels, in_channels, kernel_size=1)

    def forward(self, opt_features, sar_features):
        # Compute modality-specific residuals
        opt_residual = self.opt_residual(opt_features)
        sar_residual = self.sar_residual(sar_features)

        # Gate contributions to the fusion stream
        opt_to_fusion = self.gate_opt_to_fusion(opt_features) * opt_features
        sar_to_fusion = self.gate_sar_to_fusion(sar_features) * sar_features

        # Combine features in the fusion stream
        fusion_features = self.fusion_conv(torch.cat([opt_to_fusion, sar_to_fusion], dim=1))

        # Gate contributions back to modality-specific streams
        fusion_to_opt = self.gate_fusion_to_opt(fusion_features) * fusion_features
        fusion_to_sar = self.gate_fusion_to_sar(fusion_features) * fusion_features

        # Add residuals to modality-specific streams
        opt_output = opt_features + opt_residual + fusion_to_opt
        sar_output = sar_features + sar_residual + fusion_to_sar

        return opt_output, sar_output, fusion_features

class MLPDecoder(nn.Module):
    def __init__(self, input_channels, output_channels=8, upsample_scale=4):
        """
        MLP-based decoder for semantic segmentation.

        Args:
            input_channels (list): List of input channel sizes for x1, x2, x3, x4.
            output_channels (int): Number of output channels (number of segmentation classes).
            upsample_scale (int): Scale factor for the output size relative to x1.
        """
        super(MLPDecoder, self).__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.upsample_scale = upsample_scale
        
        # Linear projection to unify channel dimensions
        self.proj_layers = nn.ModuleList([
            nn.Linear(channels, 256) for channels in input_channels
        ])
        
        # Final MLP to map unified features to segmentation classes
        self.mlp = nn.Sequential(
            nn.Linear(256 * len(input_channels), 512),
            nn.ReLU(),
            nn.Linear(512, output_channels)
        )

    def forward(self, x4, x3, x2, x1):
        # Flatten spatial dimensions for MLP processing
        b, c, h, w = x1.size()
        x1_flat = x1.view(b, c, -1).permute(0, 2, 1)  # (b, h*w, c)
        x2_flat = F.interpolate(x2, size=(h, w), mode="bilinear", align_corners=True).view(b, x2.size(1), -1).permute(0, 2, 1)
        x3_flat = F.interpolate(x3, size=(h, w), mode="bilinear", align_corners=True).view(b, x3.size(1), -1).permute(0, 2, 1)
        x4_flat = F.interpolate(x4, size=(h, w), mode="bilinear", align_corners=True).view(b, x4.size(1), -1).permute(0, 2, 1)
        
        # Apply projection to each feature map
        x1_proj = self.proj_layers[0](x1_flat)
        x2_proj = self.proj_layers[1](x2_flat)
        x3_proj = self.proj_layers[2](x3_flat)
        x4_proj = self.proj_layers[3](x4_flat)
        
        # Concatenate along feature dimension
        fused_features = torch.cat([x1_proj, x2_proj, x3_proj, x4_proj], dim=-1)  # (b, h*w, 256*4)
        
        # Apply MLP
        segmentation_logits = self.mlp(fused_features)  # (b, h*w, output_channels)
        segmentation_logits = segmentation_logits.permute(0, 2, 1).view(b, self.output_channels, h, w)
        
        # Upsample to final size
        output = F.interpolate(segmentation_logits, scale_factor=self.upsample_scale, mode="bilinear", align_corners=True)
        return output

# @register_model
# def inceptionnext_tiny(pretrained=False, **kwargs):
#     model = MetaNeXt(num_classes=7,depths=(3, 3, 9, 3), dims=(96, 192, 384, 768),
#                      token_mixers=InceptionDWConv2d,a=256,
#                      **kwargs
#                      )
#     if pretrained:
#         pretrained_weights = torch.load("/SAORSSM_MetaNeXt_WHU_OPT_SAR_epoch62_40.1.pth",weights_only=True)
#         new_model_dict = model.state_dict()
#         pretrained_weights = {k: v for k, v in pretrained_weights.items() if
#                       k in new_model_dict and v.size() == new_model_dict[k].size()}
#         new_model_dict.update(pretrained_weights)
#         model.load_state_dict(new_model_dict)

#     return model


# @register_model
# def inceptionnext_small(pretrained=False, **kwargs):
#     model = MetaNeXt(num_classes=7,depths=(3, 3, 27, 3), dims=(96, 192, 384, 768),
#                      token_mixers=InceptionDWConv2d,a=256,
#                      **kwargs
#                      )
#     if pretrained:
#         pretrained_weights = torch.load("/inceptionnext_small.pth",weights_only=True)
#         new_model_dict = model.state_dict()
#         pretrained_weights = {k: v for k, v in pretrained_weights.items() if
#                       k in new_model_dict and v.size() == new_model_dict[k].size()}
#         new_model_dict.update(pretrained_weights)
#         model.load_state_dict(new_model_dict)

#     return model


# @register_model
# def inceptionnext_base(pretrained=True, **kwargs):
#     model = MetaNeXt(num_classes=7,depths=(3, 3, 27, 3), dims=(128, 256, 512, 1024),
#                      token_mixers=InceptionDWConv2d,a=256,
#                      **kwargs
#                      )
#     if pretrained:
#         pretrained_weights = torch.load("/inceptionnext_base.pth",weights_only=True)
#         new_model_dict = model.state_dict()
#         pretrained_weights = {k: v for k, v in pretrained_weights.items() if
#                       k in new_model_dict and v.size() == new_model_dict[k].size()}
#         new_model_dict.update(pretrained_weights)
#         model.load_state_dict(new_model_dict)

#     return model



class SAORSSM(nn.Module):
    def __init__(self,name='tiny',dims=(96, 192, 384, 768),num_classes=8,a=256):
        super().__init__()
        if name=='tiny':
            self.backbone=inception_tiny(pretrained=False)
            self.backbone1=inception_tiny(pretrained=False)
            self.decoder=prediction_decoder(channel1=48, channel2=96, channel3=192, channel4=384, channel5=768, n_classes=num_classes)
            # self.decoder = unet_decoder(dims,num_classes)
            # self.decoder=MLPDecoder(dims,num_classes)
        # self.conv1=conv_block(dims[0]*2,dims[0])
        # self.conv2=conv_block(dims[1]*2,dims[1])
        # self.conv3=conv_block(dims[2]*2,dims[2])
        # self.conv4=conv_block(dims[3]*2,dims[3])
        # self.spaceAttention_0= SpatialAttentionFusionBlock()
        # self.spaceAttention_1= SpatialAttentionFusionBlock()
        # self.channelAttention_2= ChannelAttentionFusionBlock(dims[2])
        # self.channelAttention_3= ChannelAttentionFusionBlock(dims[3])
        # self.fusion1 = FusionBlock(dims[0])
        # self.fusion2 = FusionBlock(dims[1])
        # self.fusion3 = FusionBlock(dims[2])
        # self.fusion4 = FusionBlock(dims[3])
        # self.fusion1 = MultiScaleFusion(dims[0])
        # self.fusion2 = MultiScaleFusion(dims[1])
        # self.fusion3 = MultiScaleFusion(dims[2])
        # self.fusion4 = MultiScaleFusion(dims[3])
        # self.denoise = WaveletDenoise(3)
        self.fusion1 = MultiModalFusion(dims[0],dims[0])
        self.fusion2 = MultiModalFusion(dims[1],dims[1])
        self.fusion3 = MultiModalFusion(dims[2],dims[2])
        self.fusion4 = MultiModalFusion(dims[3],dims[3])
        # self.fusion1 = ResidualFusionBlock(dims[0])
        # self.fusion2 = ResidualFusionBlock(dims[1])
        # self.fusion3 = ResidualFusionBlock(dims[2])
        # self.fusion4 = ResidualFusionBlock(dims[3])

    def final_feature_cal(self,opt_output,sar_output,fusion_features):
        w_fusion = torch.sigmoid(torch.mean(fusion_features, dim=(2, 3), keepdim=True))
        w_opt = torch.sigmoid(torch.mean(opt_output, dim=(2, 3), keepdim=True))
        w_sar = torch.sigmoid(torch.mean(sar_output, dim=(2, 3), keepdim=True))
        res = w_fusion * fusion_features + w_opt * opt_output + w_sar * sar_output
        return res
        
    def forward(self,x):
        # x[1]=self.denoise(x[1])
        y1=list(self.backbone(x[0]))
        y2=list(self.backbone1(x[1]))
        # x1=
        # x1=self.conv1(x1)
        # x1 = self.conv1(torch.cat((y1[0],y2[0]),dim=1))
        # x2 = self.conv2(torch.cat((y1[1],y2[1]),dim=1))
        # x3 = self.conv3(torch.cat((y1[2],y2[2]),dim=1))
        # x4 = self.conv4(torch.cat((y1[3],y2[3]),dim=1))
        # x1=self.spaceAttention_0([y1[0],y2[0]])
        # x2=self.spaceAttention_1([y1[1],y2[1]])
        # x3=self.channelAttention_2([y1[2],y2[2]])
        # x4=self.channelAttention_3([y1[3],y2[3]])
        # y1[0]=self.fusion1([y1[0],y2[0]])
        # y1[1]=self.fusion2([y1[1],y2[1]])
        # y1[2]=self.fusion3([y1[2],y2[2]])
        # y1[3]=self.fusion4([y1[3],y2[3]])
        
        # a1,b1,c1 = self.fusion1(y1[0],y2[0])
        # a2,b2,c2 = self.fusion2(y1[1],y2[1])
        # a3,b3,c3 = self.fusion3(y1[2],y2[2])
        # a4,b4,c4 = self.fusion4(y1[3],y2[3])

        # x1 = self.final_feature_cal(a1,b1,c1)
        # x2 = self.final_feature_cal(a2,b2,c2)
        # x3 = self.final_feature_cal(a3,b3,c3)
        # x4 = self.final_feature_cal(a4,b4,c4)

        y1[0]=self.fusion1(y1[0],y2[0])
        y1[1]=self.fusion2(y1[1],y2[1])
        y1[2]=self.fusion3(y1[2],y2[2])
        y1[3]=self.fusion4(y1[3],y2[3])
        
        res=self.decoder(y1[3], y1[2], y1[1], y1[0])
        # res=self.decoder([y1[0], y1[1], y1[2], y1[3]])
        # res=self.decoder(x4, x3, x2, x1)
        # res=self.decoder(x1, x2, x3, x4)
        return res
    

if __name__ == '__main__':
    print("1111")
    model = SAORSSM()
    # model = inceptionnext_tiny()
    # model1 = WaveletDenoise(3,16)
    x_opt = torch.randn((4, 3, 512, 512))
    x_sar = torch.randn((4, 3, 512, 512))
    y = model([x_opt,x_sar])
    # y1=model1(x1)
    # print(type(y))
    print(y[0].shape)
    print(y[1].shape)
    print(y[2].shape)
    print(y[3].shape)
