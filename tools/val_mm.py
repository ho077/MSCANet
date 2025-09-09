import torch
import torch.nn as nn
import argparse
import yaml
import math
import os
import sys
import time
from pathlib import Path
from tqdm import tqdm
from tabulate import tabulate
from torch.utils.data import DataLoader
from torch.nn import functional as F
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
import torchvision.models as models
from semseg.metrics import Metrics
from semseg.utils.utils import setup_cudnn
from math import ceil
import numpy as np
from torch.utils.data import DistributedSampler, RandomSampler
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from semseg.utils.utils import fix_seeds, setup_cudnn, cleanup_ddp, setup_ddp, get_logger, cal_flops, print_iou

def L1_penalty(var):
    return torch.abs(var).sum()

@torch.no_grad()
def evaluate(model, dataloader, device, loss_fn=None,slim_params=[]):
    print('Evaluating...')
    model.eval()
    segm_crit = nn.NLLLoss(ignore_index=255).cuda()
    n_classes = dataloader.dataset.n_classes
    metrics = Metrics(n_classes, dataloader.dataset.ignore_label, device)
    sliding = False
    test_loss = 0.0
    # slim_params = []

    # for name, param in model.named_parameters():
    #     if param.requires_grad and name.endswith('weight') and 'bn2' in name:
    #         if len(slim_params) % 2 == 0:
    #             slim_params.append(param[:len(param) // 2])
    #         else:
    #             slim_params.append(param[len(param) // 2:])
    iter = 0
    for images, labels,_ in tqdm(dataloader):

        # resized_x1 = F.interpolate(
        #     images[0], 
        #     size=(512, 512), 
        #     mode='bilinear',  # 适合图像的双线性插值
        #     align_corners=False
        # )
        # resized_x2 = F.interpolate(
        #     images[1], 
        #     size=(512, 512), 
        #     mode='bilinear',  # 适合图像的双线性插值
        #     align_corners=False
        # )
        # images=[resized_x1,resized_x2]
        images = [x.to(device) for x in images]
        labels = labels.to(device)

        preds = model(images)
        # preds = F.interpolate(
        #     preds, 
        #     size=(512, 640),  # (height, width)
        #     mode='bilinear',  # 适合图像的双线性插值
        #     align_corners=False
        # )
        # print(type(preds))
        # print(preds.shape)
        # print(preds)
        metrics.update(preds.softmax(dim=1), labels)

        if loss_fn is not None:
            loss = loss_fn(preds, labels)
            test_loss += loss.item()
        iter += 1

        # TokenFusion
        # outputs, masks = model(images)
        # loss = 0
        # summed_outputs = None
        # for output in outputs:
        #     output = nn.functional.interpolate(output, size=labels.size()[1:],
        #                                     mode='bilinear', align_corners=False)
        #     soft_output = nn.LogSoftmax()(output)
        #     # Compute loss and backpropagate
        #     loss += segm_crit(soft_output, labels)
        #     # 第一次循环时初始化summed_outputs
        #     if summed_outputs is None:
        #         summed_outputs = output.clone()
        #     else:
        #         # 累加每个经过处理后的output张量
        #         summed_outputs += output
        # summed_outputs=summed_outputs/len(outputs)
        # L1_loss = 0
        # for mask in masks:
        #     L1_loss += sum([torch.abs(m).sum().cuda() for m in mask])
        # loss += 1e-4 * L1_loss
        #CEN
        # outputs, masks = model(images)
        # loss = 0
        # summed_outputs = None
        # for output in outputs:
        #     output = nn.functional.interpolate(output, size=labels.size()[1:],
        #                                     mode='bilinear', align_corners=False)
        #     soft_output = nn.LogSoftmax()(output)
        #     # Compute loss and backpropagate
        #     loss += segm_crit(soft_output, labels)
        #     L1_norm = sum([L1_penalty(m).cuda() for m in slim_params])
        #     loss += 2e-4 * L1_norm  # this is actually counted for len(outputs) times

        #     # 第一次循环时初始化summed_outputs
        #     if summed_outputs is None:
        #         summed_outputs = output.clone()
        #     else:
        #         # 累加每个经过处理后的output张量
        #         summed_outputs += output
        
        # summed_outputs=summed_outputs/len(outputs)



        # test_loss += loss.item()
        # iter += 1
        # metrics.update(summed_outputs.softmax(dim=1), labels)
    test_loss /= iter
    ious, miou = metrics.compute_iou()
    acc, macc = metrics.compute_pixel_acc()
    f1, mf1 = metrics.compute_f1()
    oa=metrics.compute_oa()
    kappa=metrics.compute_kappa()

    
    return acc, macc, f1, mf1, ious, miou, test_loss,oa,kappa




def main(cfg):
    device = torch.device(cfg['DEVICE'])

    eval_cfg = cfg['EVAL']
    # cases = ['cloud', 'fog', 'night', 'rain', 'sun']
    # cases = ['motionblur', 'overexposure', 'underexposure', 'lidarjitter', 'eventlowres']
    cases = [None] # all
    
    model_path = Path(eval_cfg['MODEL_PATH'])
    if not model_path.exists(): 
        raise FileNotFoundError
    print(f"Evaluating {model_path}...")

    exp_time = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    eval_path = os.path.join(os.path.dirname(eval_cfg['MODEL_PATH']), 'eval_{}.txt'.format(exp_time))

    for case in cases:
        dataset = eval(cfg['DATASET']['NAME'])(cfg['DATASET']['ROOT'], 'val', None, cfg['DATASET']['MODALS'])
        # --- test set
        # dataset = eval(cfg['DATASET']['NAME'])(cfg['DATASET']['ROOT'], 'test', transform, cfg['DATASET']['MODALS'], case)




        #--- single modal
        # model = U_Net(3,8)
        # model = models.segmentation.fcn_resnet101(pretrained=False)
        # model = ABCNet()
        # model=CMFTNet()



        # # 替换原来的分类头，先移除原来的分类头
        # modules = list(model.classifier.children())[:-1]
        
        # # 添加新的卷积层，输入维度为20，输出维度为8，这里可以根据实际需求调整卷积核等参数
        # new_conv_layer = nn.Conv2d(512, 8, kernel_size=1)

        # # 将新的卷积层添加到模块列表中
        # modules.append(new_conv_layer)
        
        # # 重新构建分类头
        # model.classifier = nn.Sequential(*modules)
        # state_dict = torch.load(str(model_path), map_location='cpu')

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
        # msg = model.load_state_dict(state_dict)
        



        # model=CMFNet()
        # config = CONFIGS['R50-ViT-B_16']

        # config.n_classes = 8
        # config.n_skip = 3
        # config.patches.grid = (int(256 / 16), int(256 / 16))
        # model = VisionTransformer(config,img_size=256, num_classes=8)
        model =SAORSSM()
        # model = WeTr('mit_b1', num_classes=8 , embedding_dim=256, pretrained=True)
        # model = refinenet(101, 8, 2, 2e-2)
        # model = SwinFuseNet()
        # model = MMSFormer('MMSFormer-B4',num_classes=8,modals=['opt', 'sar'])
        
        # pretrained_dict = torch.load(str(model_path), map_location='cpu')
        # for key in pretrained_dict.keys():
        #     print(key)
        # exit()


        msg = model.load_state_dict(torch.load(str(model_path), map_location='cpu',weights_only=True))
        print(msg)
        model = model.to(device)
        sampler_val = None
        dataloader = DataLoader(dataset, batch_size=eval_cfg['BATCH_SIZE'], num_workers=eval_cfg['BATCH_SIZE'], pin_memory=False, sampler=sampler_val)
        if True:

            # acc, macc, f1, mf1, ious, miou, _ ,oa,kappa ,ap,ap50= evaluate(model, dataloader, device)
            acc, macc, f1, mf1, ious, miou, _ ,oa,kappa = evaluate(model, dataloader, device)
            print(f'OA: {oa}')
            print(f'mf1: {mf1}')
            print(f'Kappa: {kappa}')
            table = {
                'Class': list(dataset.CLASSES) + ['Mean'],
                'IoU': ious + [miou],
                'F1': f1 + [mf1],
                'Acc': acc + [macc],

            }
            print("mIoU : {}".format(miou))
            print("Results saved in {}".format(eval_cfg['MODEL_PATH']))

        with open(eval_path, 'a+') as f:
            f.writelines(eval_cfg['MODEL_PATH'])
            f.write("\n============== Eval on {} {} images =================\n".format(case, len(dataset)))
            f.write("\n")
            print(tabulate(table, headers='keys'), file=f)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='E:\\code\\python\\MMSFormer\\configs\\whu_opt_sar.yaml')
    args = parser.parse_args()

    with open(args.cfg) as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    setup_cudnn()
    # gpu = setup_ddp()
    # main(cfg, gpu)
    main(cfg)