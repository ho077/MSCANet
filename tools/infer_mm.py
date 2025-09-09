import torch
import torch.nn as nn
import torchvision.models as models
import argparse
import yaml
import shutil
import random
import math
import numpy as np
import cv2
from typing import List
import sys
import json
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
from semseg.models.SEUNet import Unet
from semseg.models.CAFE.Cafe import CaFE
from semseg.models.CMFNet.CMFNet import CMFNet
from semseg.models.FTransUNet.vitcross_seg_modeling import VisionTransformer
from semseg.models.FTransUNet.vitcross_seg_modeling import CONFIGS
from semseg.models.mmsformer import MMSFormer
from semseg.models.ABCNet import ABCNet
from semseg.models.CMFTNet.CMFTNet import CMFTNet
import matplotlib.pyplot as plt
from semseg.datasets import *
from semseg.augmentations_mm import get_val_augmentation
from semseg.models.unet import U_Net
import glob
import gc
import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader
from tqdm import tqdm

def apply_jet_colormap(heatmap):
    """
    使用jet颜色映射将热力图转换为RGB图像
    heatmap: 2D概率数组(0-1)
    返回: RGB图像(PIL Image)
    """
    # 应用jet颜色映射 (返回RGBA图像，值范围0-1)
    jet = plt.get_cmap('plasma')
    rgba = jet(heatmap)
    
    # 提取RGB通道并转换为0-255整数
    rgb = (rgba[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb)
def get_palette():
    others = [0, 0, 0]
    road = [255,255,255]
    palette = np.array([others,road])
    return palette
# def get_palette(json_path='/hy-tmp/categories.json'):
#     """
#     从JSON文件中读取类别颜色信息并生成调色板
#     json_path: categories.json文件的路径
#     返回: 包含所有类别颜色的numpy数组
#     """
#     try:
#         # 读取JSON文件
#         with open(json_path, 'r') as file:
#             categories = json.load(file)
        
#         # 按ID排序确保顺序正确
#         categories.sort(key=lambda x: x['id'])
        
#         # 提取颜色信息
#         palette = [category['color'] for category in categories]
        
#         # 添加未标记类别（全黑）作为第0类
#         # 根据你的JSON结构，id=0已经是background，所以这行可能需要移除
#         # 如果你需要保留未标记类别，可以取消下面一行的注释
#         # palette.insert(0, [0, 0, 0])
        
#         return np.array(palette)
    
#     except FileNotFoundError:
#         print(f"错误：文件 {json_path} 不存在")
#         # 返回一个安全的默认调色板（全黑）
#         return np.zeros((31, 3), dtype=np.uint8)
#     except json.JSONDecodeError:
#         print(f"错误：{json_path} 不是有效的JSON文件")
#         return np.zeros((31, 3), dtype=np.uint8)
class SemSeg:
    def __init__(self, cfg) -> None:
        # inference device cuda or cpu
        self.device = torch.device(cfg['DEVICE'])
        self.data=ShenZhen(r'/hy-tmp/','val',None,['m1','m2'])
        self.batch_size=2
        self.iters_per_epoch = len(self.data) // self.batch_size 
        self.loader = DataLoader(self.data, batch_size=self.batch_size, num_workers=2, pin_memory=False, sampler=None)
        # get dataset classes' colors and labels
        # initialize the model and load weights and send to device
        # self.model = eval(cfg['MODEL']['NAME'])(cfg['MODEL']['BACKBONE'], len(self.palette), cfg['DATASET']['MODALS'])
                #--- single modal
        # self.model = U_Net(3,2)
        self.model=CaFE(pretrained=False)
        # self.model = models.segmentation.fcn_resnet101(pretrained=False)
        #         # 替换原来的分类头，先移除原来的分类头
        # modules = list(self.model.classifier.children())[:-1]
        
        # # 添加新的卷积层，输入维度为20，输出维度为8，这里可以根据实际需求调整卷积核等参数
        # new_conv_layer = nn.Conv2d(512, 9, kernel_size=1)

        # # 将新的卷积层添加到模块列表中
        # modules.append(new_conv_layer)
        
        # # 重新构建分类头
        # self.model.classifier = nn.Sequential(*modules)
        # state_dict = torch.load(cfg['EVAL']['MODEL_PATH'], map_location='cpu')

        # # 移除多余的键
        # unexpected_keys = [
        #     "aux_classifier.0.weight", "aux_classifier.1.weight", "aux_classifier.1.bias",
        #     "aux_classifier.1.running_mean", "aux_classifier.1.running_var",
        #     "aux_classifier.1.num_batches_tracked", "aux_classifier.4.weight",
        #     "aux_classifier.4.bias"
        # ]
        # for key in unexpected_keys:
        #     if key in state_dict:
        #         del state_dict[key]
        # msg = self.model.load_state_dict(state_dict)
        
        # self.model = ABCNet()
        # self.model=CMFTNet()


        # self.model=Unet(3,2)




        # self.model=CMFNet(3,9)
        # config = CONFIGS['R50-ViT-B_16']

        # config.n_classes = 9
        # config.n_skip = 3
        # config.patches.grid = (int(512 / 16), int(512 / 16))
        # self.model = VisionTransformer(config,img_size=512, num_classes=9)
        # self.model =SAORSSM()
        # self.model = WeTr('mit_b1', num_classes=31 , embedding_dim=256, pretrained=True)
        # self.model = refinenet(101, 2, 2, 2e-2)
        # self.model = SwinFuseNet()
        # self.model = MMSFormer('MMSFormer-B2',num_classes=2,modals=['m1', 'm2'])
        # self.model.init_pretrained('/root/weights/mit_b2.pth')
        # pretrained_dict = torch.load(str(model_path), map_location='cpu')
        # for key in pretrained_dict.keys():
        #     print(key)
        # exit()
        msg = self.model.load_state_dict(torch.load(cfg['EVAL']['MODEL_PATH'], map_location='cpu'))
        print(msg)
        self.model = self.model.to(self.device)
        self.model.eval()



    def postprocess(self):
        # 创建保存预测结果的目录
        save_dir = "/root/ShenZhen/model16/pred"
        save_c1 = "/root/ShenZhen/model16/road"
        
        # save_c0 = "/root/shandong4/c0"
        # save_c3 = "/root/visual/model1/c3"
        # save_c7 = "/root/visual_Valid/TokenFusion/c7"
        # save_c1 = "/root/shandong4/c1"
        # save_c2 = "/root/shandong4/c2"
        # save_c3 = "/root/shandong4/c3"
        # save_c4 = "/root/shandong4/c4"
        # save_c5 = "/root/visual/model1/c5"
        # save_c6 = "/root/visual/model1/c6"
        # save_c7 = "/root/visual/model1/c7"
        # save_c8 = "/root/visual/model1/c8"
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(save_c1, exist_ok=True)
        # os.makedirs(save_c0, exist_ok=True)
        # os.makedirs(save_c3, exist_ok=True)
        # os.makedirs(save_c7, exist_ok=True)
        # os.makedirs(save_c5, exist_ok=True)
        # os.makedirs(save_c6, exist_ok=True)
        # os.makedirs(save_c7, exist_ok=True)
        # os.makedirs(save_c1, exist_ok=True)
        # os.makedirs(save_c2, exist_ok=True)
        # os.makedirs(save_c3, exist_ok=True)
        # os.makedirs(save_c4, exist_ok=True)
        # 获取调色板
        palette = get_palette()
        
        pbar = tqdm(enumerate(self.loader), total=self.iters_per_epoch)
        for iter, (sample, lbl, files) in pbar:
            sample = [x.to(self.device) for x in sample]
            lbl = lbl.to(self.device)
            with torch.no_grad():
                preds = self.model(sample)
                # CEN/TokenFusion
                # outputs, masks = self.model(sample)
                # summed_outputs = None
                # for output in outputs:
                #     output = nn.functional.interpolate(output, size=(1024,1024),
                #                                     mode='bilinear', align_corners=False)
        
                #     # 第一次循环时初始化summed_outputs
                #     if summed_outputs is None:
                #         summed_outputs = output.clone()
                #     else:
                #         # 累加每个经过处理后的output张量
                #         summed_outputs += output
                
                # summed_outputs=summed_outputs/len(outputs)
                # preds=summed_outputs
            # 获取概率输出（softmax后）
            pred_probs = torch.softmax(preds, dim=1)
            pred_probs = pred_probs.detach().cpu().numpy()
            
            # 将预测结果转换为类别标签 (0-8)
            pred_labels = preds.argmax(dim=1)
            pred_labels = pred_labels.detach().cpu().numpy()
            
            # 处理batch中的每个预测结果
            for i in range(pred_labels.shape[0]):
                # 从files获取原始文件名
                original_name = os.path.basename(files[i])
                base_name, ext = os.path.splitext(original_name)
                
                # 1. 保存预测标签可视化
                pred_mask = pred_labels[i].astype(np.uint8)
                color_image = palette[pred_mask]  # 形状为[H, W, 3]
                color_image = color_image.astype(np.uint8)
                save_path = os.path.join(save_dir, f"{base_name}_prediction.png")
                Image.fromarray(color_image).save(save_path)
                
                # # 2. 生成并保存类别7的特征热图
                # car_heatmap = pred_probs[i, 7]  # 类别4的概率图
                # car_image = apply_jet_colormap(car_heatmap)
                # save_path_car = os.path.join(save_c7, f"{base_name}_c7_heatmap.png")  # 保存到c4目录
                # car_image.save(save_path_car)
                # 4. 生成并保存类别8的特征热图
                # heatmap = pred_probs[i, 0]  # 类别2的概率图
                # image = apply_jet_colormap(heatmap)
                # save_path_building = os.path.join(save_c0, f"{base_name}_c0_heatmap.png")  # 保存到c2目录
                # image.save(save_path_building)
    
                heatmap = pred_probs[i, 1]  # 类别2的概率图
                image = apply_jet_colormap(heatmap)
                save_path_building = os.path.join(save_c1, f"{base_name}_road_heatmap.png")  # 保存到c2目录
                image.save(save_path_building)

                # heatmap = pred_probs[i, 3]  # 类别2的概率图
                # image = apply_jet_colormap(heatmap)
                # save_path_building = os.path.join(save_c3, f"{base_name}_c3_heatmap.png")  # 保存到c2目录
                # image.save(save_path_building)

                # heatmap = pred_probs[i, 4]  # 类别2的概率图
                # image = apply_jet_colormap(heatmap)
                # save_path_building = os.path.join(save_c4, f"{base_name}_c4_heatmap.png")  # 保存到c2目录
                # image.save(save_path_building)
                
                
                # # 3. 生成并保存类别2的特征热图
                # road_heatmap = pred_probs[i, 2]  # 类别2的概率图
                # road_image = apply_jet_colormap(road_heatmap)
                # save_path_building = os.path.join(save_c2, f"{base_name}_c2_heatmap.png")  # 保存到c2目录
                # road_image.save(save_path_building)

                
                pbar.set_description(f"Saved: {base_name}_*.png")
                # del road_heatmap,heatmap,road_image,image
                del pred_mask,color_image,heatmap,image
                torch.cuda.empty_cache()
                gc.collect()
        
        print(f"所有预测结果和特征热图已保存到 {save_dir} 目录")




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='/root/MSCANet/configs/ShenZhen.yaml')
    args = parser.parse_args()
    with open(args.cfg) as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)
    seg = SemSeg(cfg)
    seg.postprocess()