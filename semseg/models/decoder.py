import torch
import torch.nn as nn

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        # self.relu = nn.ReLU(inplace=True)
        self.relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class prediction_decoder(nn.Module):
    def __init__(self, channel1=64, channel2=256, channel3=512, channel4=1024, channel5=2048, n_classes=12):
        super(prediction_decoder, self).__init__()
        # 15 20
        self.decoder5 = nn.Sequential(
            nn.Dropout2d(p=0.1),
            BasicConv2d(channel5, channel5, kernel_size=3, padding=3, dilation=3),
            BasicConv2d(channel5, channel4, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )
        # 30 40
        self.decoder4 = nn.Sequential(
            nn.Dropout2d(p=0.1),
            BasicConv2d(channel4, channel4, kernel_size=3, padding=3, dilation=3),
            BasicConv2d(channel4, channel3, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )
        # 60 80
        self.decoder3 = nn.Sequential(
            nn.Dropout2d(p=0.1),
            BasicConv2d(channel3, channel3, kernel_size=3, padding=3, dilation=3),
            BasicConv2d(channel3, channel2, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )
        # 120 160
        self.decoder2 = nn.Sequential(
            nn.Dropout2d(p=0.1),
            BasicConv2d(channel2, channel2, kernel_size=3, padding=3, dilation=3),
            BasicConv2d(channel2, channel1, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )
        self.semantic_pred2 = nn.Conv2d(channel1, n_classes, kernel_size=3, padding=1)
        # 240 320 -> 480 640
        self.decoder1 = nn.Sequential(
            nn.Dropout2d(p=0.1),
            BasicConv2d(channel1, channel1, kernel_size=3, padding=3, dilation=3),
            BasicConv2d(channel1, channel1, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 480 640
            BasicConv2d(channel1, channel1, kernel_size=3, padding=1),
            nn.Conv2d(channel1, n_classes, kernel_size=3, padding=1)
        )

    def forward(self, x4, x3, x2, x1):
        # print(x1.shape)
        # print(x2.shape)
        # print(x3.shape)
        # print(x4.shape)
        # print(x5.shape)
        # x5_decoder = self.decoder5(x5)
        # for PST900 dataset
        # since the input size is 720x1280, the size of x5_decoder and x4_decoder is 23 and 45, so we cannot use 2x upsampling directrly.
        # x5_decoder = F.interpolate(x5_decoder, size=fea_size, mode="bilinear", align_corners=True)
        x4_decoder = self.decoder5(x4)
        x3_decoder = self.decoder4(x4_decoder + x3)
        x3_decoder = self.decoder3(x3_decoder + x2)
        semantic_pred = self.decoder2(x3_decoder + x1)
        semantic_pred = self.decoder1(semantic_pred)
        return semantic_pred


if __name__ == '__main__':
    model = prediction_decoder()
    x5 = torch.randn((1, 256, 10, 15))
    x4 = torch.randn((1, 160, 20, 30))
    x3 = torch.randn((1, 64, 40, 60))
    x2 = torch.randn((1, 32, 80, 120))

    y = model(x5, x4, x3, x2)
    print(y.shape)