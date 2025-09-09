import torch
import torch.nn as nn
import torch.nn.functional as F
import os
os.environ["TORCH_HOME"] = "E:\\Download\\models\\"
from torchvision.models import resnet101

# MCANet Implementation
class MCANet(nn.Module):
    def __init__(self, num_classes):
        super(MCANet, self).__init__()
        # Pseudo-Siamese feature extraction
        self.feature_extractor_opt = ResNet101FeatureExtractor()
        self.feature_extractor_sar = ResNet101FeatureExtractor()

        # Multimodal Cross Attention Module (MCAM)
        self.mcam = MCAM()

        # Low-High Feature Fusion Module
        self.aspp = ASPP()
        self.decoder = Decoder(num_classes)

    def forward(self, opt, sar):
        # Extract low and high-level features
        opt_low, opt_high = self.feature_extractor_opt(opt)
        print(opt_low.shape)
        print(opt_high.shape)
        sar_low, sar_high = self.feature_extractor_sar(sar)

        # Cross attention fusion
        low_joint, high_joint = self.mcam(opt_low, sar_low, opt_high, sar_high)

        # print(low_joint.shape)
        # print(high_joint.shape)

        # Multi-scale feature fusion
        high_fused = self.aspp(high_joint)

        # print(high_fused.shape)

        # Decode final segmentation map
        output = self.decoder(low_joint, high_fused)
        return output

class ResNet101FeatureExtractor(nn.Module):
    def __init__(self):
        super(ResNet101FeatureExtractor, self).__init__()
        backbone = resnet101(pretrained=True)
        layers = list(backbone.children())[:-2]
        self.base = nn.Sequential(*layers[:4])  # Low-level features
        self.high = nn.Sequential(*layers[4:])  # High-level features

    def forward(self, x):
        low_features = self.base(x)
        high_features = self.high(low_features)
        return low_features, high_features

class MCAM(nn.Module):
    def __init__(self):
        super(MCAM, self).__init__()
        self.query_conv1 = nn.Conv2d(64, 128, kernel_size=1)
        self.key_conv1 = nn.Conv2d(64, 128, kernel_size=1)
        self.value_conv1 = nn.Conv2d(64, 256, kernel_size=1)

        self.query_conv2 = nn.Conv2d(2048, 128, kernel_size=1)
        self.key_conv2 = nn.Conv2d(2048, 128, kernel_size=1)
        self.value_conv2 = nn.Conv2d(2048, 256, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, opt_low, sar_low, opt_high, sar_high):
        # Low-level fusion
        low_joint = self.cross_attention(opt_low, sar_low,True)

        # High-level fusion
        high_joint = self.cross_attention(opt_high, sar_high,False)

        return low_joint, high_joint

    def cross_attention(self, opt, sar, islow):
        if islow:
            Q_opt = self.query_conv1(opt).view(opt.size(0), -1, opt.size(2) * opt.size(3)).permute(0, 2, 1)
            K_sar = self.key_conv1(sar).view(sar.size(0), -1, sar.size(2) * sar.size(3))
            V_sar = self.value_conv1(sar).view(sar.size(0), -1, sar.size(2) * sar.size(3))

            attention = self.softmax(torch.bmm(Q_opt, K_sar))
            cross_att = torch.bmm(V_sar, attention.permute(0, 2, 1))
            cross_att = cross_att.view(opt.size(0), 256, opt.size(2), opt.size(3))
        else:
            Q_opt = self.query_conv2(opt).view(opt.size(0), -1, opt.size(2) * opt.size(3)).permute(0, 2, 1)
            K_sar = self.key_conv2(sar).view(sar.size(0), -1, sar.size(2) * sar.size(3))
            V_sar = self.value_conv2(sar).view(sar.size(0), -1, sar.size(2) * sar.size(3))

            attention = self.softmax(torch.bmm(Q_opt, K_sar))
            cross_att = torch.bmm(V_sar, attention.permute(0, 2, 1))
            cross_att = cross_att.view(opt.size(0), 256, opt.size(2), opt.size(3))

        return cross_att

class ASPP(nn.Module):
    def __init__(self):
        super(ASPP, self).__init__()
        self.atrous1 = nn.Conv2d(256, 256, kernel_size=1)
        self.atrous2 = nn.Conv2d(256, 256, kernel_size=3, padding=6, dilation=6)
        self.atrous3 = nn.Conv2d(256, 256, kernel_size=3, padding=12, dilation=12)
        self.atrous4 = nn.Conv2d(256, 256, kernel_size=3, padding=18, dilation=18)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv1x1 = nn.Conv2d(256, 256, kernel_size=1)

    def forward(self, x):
        features = [self.atrous1(x), self.atrous2(x), self.atrous3(x), self.atrous4(x)]
        global_feature = self.global_pool(x)
        global_feature = self.conv1x1(global_feature)
        global_feature = F.interpolate(global_feature, size=x.size()[2:], mode='bilinear', align_corners=False)
        features.append(global_feature)
        return torch.cat(features, dim=1)

class Decoder(nn.Module):
    def __init__(self, num_classes):
        super(Decoder, self).__init__()
        self.conv1 = nn.Conv2d(1280, 256, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, low_joint, high_fused):
        fused = torch.cat([low_joint, high_fused], dim=1)
        x = F.relu(self.conv1(fused))
        x = self.conv2(x)
        return F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)


# Example usage
if __name__ == "__main__":
    model = MCANet(num_classes=7)  # Assume 7 classes for segmentation
    opt_input = torch.randn(2, 3, 256, 256)  # Example optical input
    sar_input = torch.randn(2, 3, 256, 256)  # Example SAR input
    output = model(opt_input, sar_input)
    print(output.shape)
