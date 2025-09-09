import torch
import torch.nn as nn
import torchvision.models as models
from fvcore.nn import FlopCountAnalysis
import numpy as np
import cv2
from typing import List
import sys
sys.path.insert(0, 'E:\\code\\python\\MMSFormer\\')
from torch import Tensor
from torch.nn import functional as F
from pathlib import Path
from torchvision import io
from torchvision import transforms as T
import torchvision.transforms.functional as TF 
from semseg.models import *
from semseg.datasets import *
from semseg.utils.utils import timer
from semseg.utils.visualize import draw_text
from semseg.models.TokenFusion.segformer import WeTr
from semseg.models.ASMFNet.vision_transformer import SwinFuseNet
from semseg.models.CEN.model import refinenet
from semseg.models.mymodel import SAORSSM
from semseg.models.CMFNet.CMFNet import CMFNet
from semseg.models.FTransUNet.vitcross_seg_modeling import VisionTransformer
from semseg.models.FTransUNet.vitcross_seg_modeling import CONFIGS
from semseg.models.mmsformer import MMSFormer
from semseg.models.ABCNet import ABCNet
from semseg.models.CMFTNet.CMFTNet import CMFTNet
from semseg.datasets import *
from semseg.augmentations_mm import get_val_augmentation
from semseg.models.unet import U_Net
import glob
import os
from PIL import Image, ImageDraw, ImageFont

from thop import profile

def get_FtransUnet():
    config = CONFIGS['R50-ViT-B_16']

    config.n_classes = 12
    config.n_skip = 3
    config.patches.grid = (int(512 / 16), int(512 / 16))
    model = VisionTransformer(config,img_size=512, num_classes=12)
    return model

def get_FCN():
    model = models.segmentation.fcn_resnet101(pretrained=False)
    # 替换原来的分类头，先移除原来的分类头
    modules = list(model.classifier.children())[:-1]
    
    # 添加新的卷积层，输入维度为20，输出维度为8，这里可以根据实际需求调整卷积核等参数
    new_conv_layer = nn.Conv2d(512, 12, kernel_size=1)

    # 将新的卷积层添加到模块列表中
    modules.append(new_conv_layer)
    
    # 重新构建分类头
    model.classifier = nn.Sequential(*modules)
    return model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_data = [torch.randn(1, 3, 512, 512).to(device) for _ in range(2)]
print("----------------------WHU----------------------")
models1 = [ SwinFuseNet(img_size=512,num_classes=12).to(device),refinenet(101, 12, 2, 2e-2).to(device)
          ,CMFNet(out_channels=12).to(device),get_FtransUnet().to(device), MMSFormer('MMSFormer-B4',num_classes=12,modals=['opt', 'sar']).to(device),
            WeTr('mit_b1', num_classes=12 , embedding_dim=256, pretrained=False).to(device), SAORSSM(num_classes=12).to(device),
            ABCNet(num_classes=12).to(device).eval(),CMFTNet(num_classes=12).to(device), 
            U_Net(3,12).to(device)]

#SwinFuseNet(img_size=256,num_classes=8).to(device),
# ,get_FCN().to(device)
# 测试每个模型的FLOPs
for i, model in enumerate(models1):
    flops, _ = profile(model, inputs=(input_data,))
    # flops = FlopCountAnalysis(model, input_data)
    print(f"Model {i + 1} FLOPs: {flops}`````````````````````````````````````````````````````")
    
FCN=get_FCN().to(device)
# flops = FlopCountAnalysis(FCN, input_data[0])
flops= profile(FCN, inputs=(input_data[0],))
print(f"FCN FLOPs: {flops}`````````````````````````````````````````````````````")