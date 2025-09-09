import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import torch 
import argparse
import yaml
import time
import multiprocessing as mp
from tabulate import tabulate
from tqdm import tqdm
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import sys
import numpy as np
import torchvision.models as models

from torch.utils.tensorboard import SummaryWriter
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler, RandomSampler
from torch import distributed as dist
from semseg.models.mymodel import SAORSSM
from semseg.models.mmsformer import MMSFormer
from semseg.models.unet import U_Net
from semseg.models.FCN32s import FCN32s
from semseg.models.ABCNet import ABCNet
from semseg.models.TokenFusion.segformer import WeTr
from semseg.models.ASMFNet.vision_transformer import SwinFuseNet
from semseg.models.CMFNet.CMFNet import CMFNet
from semseg.models.CAFE.Cafe import CaFE
from semseg.models.SEUNet import Unet
from semseg.models.HighDAN import HighResolutionNet
from semseg.models.FTransUNet.vitcross_seg_modeling import VisionTransformer
from semseg.models.FTransUNet.vitcross_seg_modeling import CONFIGS
import torch.nn.functional as F
from semseg.models.CEN.model import refinenet,model_init
from semseg.datasets import * 
from semseg.augmentations_mm import get_train_augmentation, get_val_augmentation
from semseg.losses import get_loss
from semseg.schedulers import get_scheduler
from semseg.optimizers import get_optimizer
from semseg.utils.utils import fix_seeds, setup_cudnn, cleanup_ddp, setup_ddp, get_logger, cal_flops, print_iou
from tools.val_mm import evaluate
import wandb
from semseg.metrics import Metrics
import gc

def L1_penalty(var):
    return torch.abs(var).sum()


def main(cfg, save_dir):
    segm_crit = nn.NLLLoss(ignore_index=255).cuda()
    start = time.time()
    best_mIoU = 0.0
    best_epoch = 0
    num_workers = 2
    device = torch.device(cfg['DEVICE'])
    train_cfg, eval_cfg = cfg['TRAIN'], cfg['EVAL']
    dataset_cfg, model_cfg = cfg['DATASET'], cfg['MODEL']
    loss_cfg, optim_cfg, sched_cfg = cfg['LOSS'], cfg['OPTIMIZER'], cfg['SCHEDULER']
    epochs, lr = train_cfg['EPOCHS'], optim_cfg['LR']
    resume_path = cfg['MODEL']['RESUME']
    # gpus = cfg['GPUs']
    wandb_name = cfg['WANDB_NAME']
    # gpus = int(os.environ['WORLD_SIZE'])
    class_names=[0,1]
    # traintransform = get_train_augmentation(train_cfg['IMAGE_SIZE'], seg_fill=dataset_cfg['IGNORE_LABEL'])
    # valtransform = get_val_augmentation(eval_cfg['IMAGE_SIZE'])

    trainset = eval(dataset_cfg['NAME'])(dataset_cfg['ROOT'], 'train', None, dataset_cfg['MODALS'])
    valset = eval(dataset_cfg['NAME'])(dataset_cfg['ROOT'], 'val', None, dataset_cfg['MODALS'])
     #####################################################
    # model=CaFE(pretrained=False)
     #####################################################
    # model=Unet(3,2)
     #####################################################
    # model=HighResolutionNet(3,2)
    #####################################################
    # model = MMSFormer('MMSFormer-B2',2,['m1','m2'])
    # model = eval(model_cfg['NAME'])(model_cfg['BACKBONE'], trainset.n_classes, dataset_cfg['MODALS'])
     #####################################################
    # model=SAORSSM()
    # model = WeTr('mit_b1', num_classes=2, embedding_dim=256, pretrained=True).cuda()
    # model.get_param_groups()
    # model.load_from(weights=np.load(config.pretrained_path))
    # CEN***********************************
    slim_params = []
    # model = refinenet(101, 2, 2, 2e-2).cuda()
    # for name, param in model.named_parameters():
    #     if param.requires_grad and name.endswith('weight') and 'bn2' in name:
    #         if len(slim_params) % 2 == 0:
    #             slim_params.append(param[:len(param) // 2])
    #         else:
    #             slim_params.append(param[len(param) // 2:])
    
    
    # model= model_init(model, 101, 2,  True, False)

    #####################################################
    # model = SwinFuseNet()
    #####################################################
    # model = CMFNet(3,2)
     #####################################################
    
    # config = CONFIGS['R50-ViT-B_16']
    # config.n_classes = 2
    # config.n_skip = 3
    # config.patches.grid = (int(1024 / 16), int(1024 / 16))
    # model = VisionTransformer(config,img_size=1024, num_classes=2)
    

    #####################################################
    # model = models.segmentation.fcn_resnet101(pretrained=False)
    #         # 替换原来的分类头，先移除原来的分类头
    # modules = list(model.classifier.children())[:-1]
    
    # # 添加新的卷积层，输入维度为20，输出维度为8，这里可以根据实际需求调整卷积核等参数
    # new_conv_layer = nn.Conv2d(512, 9, kernel_size=1)

    # # 将新的卷积层添加到模块列表中
    # modules.append(new_conv_layer)
    
    # # 重新构建分类头
    # model.classifier = nn.Sequential(*modules)
    ########################################################
    # model=CMFTNet()
    ###########################################################
    # model = ABCNet()

    #########################################################################################

    # model = U_Net(3,2)
    # model = FCN32s(7)
    resume_checkpoint = None
    if os.path.isfile(resume_path):
        resume_checkpoint = torch.load(resume_path, map_location=torch.device('cpu'),weights_only=True)
        # print(resume_checkpoint['model_state_dict'].keys())
        # print(model.state_dict().keys())
        # exit()
        # resume_checkpoint['model_state_dict'] = {k.replace('module.', ''): v for k, v in resume_checkpoint['model_state_dict'].items()}
        resume_checkpoint['model_state_dict'] = {k.replace('module.', '', 1): v for k, v in resume_checkpoint['model_state_dict'].items()}
        msg = model.load_state_dict(resume_checkpoint['model_state_dict'])
        # print(msg)
        logger.info(msg)
    # else:
    #     model.init_pretrained(model_cfg['PRETRAINED'])
        # model._init_weights()
    
    model = torch.nn.DataParallel(model, device_ids=cfg['GPU_IDs'])
    model = model.to(device)
    
    iters_per_epoch = len(trainset) // train_cfg['BATCH_SIZE'] 
    loss_fn = get_loss(loss_cfg['NAME'], trainset.ignore_label, None)
    start_epoch = 0
    optimizer = get_optimizer(model, optim_cfg['NAME'], lr, optim_cfg['WEIGHT_DECAY'])
    # print("--------------------------------------")
    # print(lr)
    scheduler = get_scheduler(sched_cfg['NAME'], optimizer, int((epochs+1)*iters_per_epoch), sched_cfg['POWER'], iters_per_epoch * sched_cfg['WARMUP'], sched_cfg['WARMUP_RATIO'])

    if train_cfg['DDP']: 
        sampler = DistributedSampler(trainset, dist.get_world_size(), dist.get_rank(), shuffle=True)
    else:
        sampler = RandomSampler(trainset)
        sampler_val = None
    
    if resume_checkpoint:
        start_epoch = resume_checkpoint['epoch'] - 1
        optimizer.load_state_dict(resume_checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(resume_checkpoint['scheduler_state_dict'])
        loss = resume_checkpoint['loss']        
        best_mIoU = resume_checkpoint['best_miou']
        del resume_checkpoint
           
    # trainloader = DataLoader(trainset, batch_size=train_cfg['BATCH_SIZE'], num_workers=num_workers, drop_last=True, pin_memory=True, sampler=sampler,persistent_workers=True)
    # valloader = DataLoader(valset, batch_size=eval_cfg['BATCH_SIZE'], num_workers=num_workers, pin_memory=True, sampler=sampler_val,persistent_workers=True)
    trainloader = DataLoader(trainset, batch_size=train_cfg['BATCH_SIZE'], num_workers=num_workers, drop_last=True, pin_memory=False, sampler=sampler)
    valloader = DataLoader(valset, batch_size=eval_cfg['BATCH_SIZE'], num_workers=num_workers, pin_memory=False, sampler=sampler_val)


    scaler = GradScaler(enabled=train_cfg['AMP'])
    if (train_cfg['DDP'] and torch.distributed.get_rank() == 0) or (not train_cfg['DDP']):
        writer = SummaryWriter(str(save_dir))
        logger.info('================== model complexity =====================')
        cal_flops(model, dataset_cfg['MODALS'], logger)
        logger.info('================== model structure =====================')
        logger.info(model)
        logger.info('================== training config =====================')
        logger.info(cfg)
        logger.info('================== parameter count =====================')
        logger.info(sum(p.numel() for p in model.parameters() if p.requires_grad))
    epochs=150

    for epoch in range(start_epoch, epochs):
        # Clean Memory
        torch.cuda.empty_cache()
        gc.collect()

        model.train()
        if train_cfg['DDP']: sampler.set_epoch(epoch)

        train_loss = 0.0        
        lr = scheduler.get_lr()
        # print(lr)
        lr = sum(lr) / len(lr)
        # print(lr)
        # print(f"AAAAAAAAAAAAAAAAAAAACorrect Learning rate type: {type(lr)}, value: {lr}")
        # print(lr)
        pbar = tqdm(enumerate(trainloader), total=iters_per_epoch, desc=f"Epoch: [{epoch+1}/{epochs}] Iter: [{0}/{iters_per_epoch}] LR: {lr:.8f} Loss: {train_loss:.8f}")
        metrics = Metrics(trainset.n_classes, trainloader.dataset.ignore_label, device)

        for iter, (sample, lbl,_) in pbar:
            optimizer.zero_grad(set_to_none=True)

            
            # resized_x1 = F.interpolate(
            #     sample[0], 
            #     size=(512, 512), 
            #     mode='bilinear',  # 适合图像的双线性插值
            #     align_corners=False
            # )
            # resized_x2 = F.interpolate(
            #     sample[1], 
            #     size=(512, 512), 
            #     mode='bilinear',  # 适合图像的双线性插值
            #     align_corners=False
            # )
            # sample=[resized_x1,resized_x2]
            
            sample = [x.to(device) for x in sample]
            lbl = lbl.to(device)

            with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu',enabled=train_cfg['AMP']):
                # print(len(sample))
                logits = model(sample)
                loss = loss_fn(logits, lbl)
                # print(logits.shape)
                # lbl_1d=lbl.view(-1)
                # # 获取tensor中所有唯一的值
                # unique_values = torch.unique(lbl_1d)
                # logits = F.interpolate(
                #     logits, 
                #     size=(512, 640),  # (height, width)
                #     mode='bilinear',  # 适合图像的双线性插值
                #     align_corners=False
                # )
                # # 统计每个唯一值出现的次数
                # counts = torch.bincount(lbl_1d)
                
                # # 为了更直观地查看，可以结合unique_values和counts
                # for value, count in zip(unique_values, counts):
                #     print(f"Value {value} appears {count} times")

                
                # print(logits.shape)

                # outputs, masks = model(sample)
                # loss = 0
                # summed_outputs = None
                # for output in outputs:
                #     output = nn.functional.interpolate(output, size=lbl.size()[1:],
                #                                     mode='bilinear', align_corners=False)
                #     soft_output = nn.LogSoftmax()(output)
                #     # # Compute loss and backpropagate
                #     # loss += segm_crit(soft_output, lbl)
                #     # L1_norm = sum([L1_penalty(m).cuda() for m in slim_params])
                #     # loss += 2e-4 * L1_norm  # this is actually counted for len(outputs) times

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
                


            metrics.update(logits.softmax(dim=1), lbl)
            # print(summed_outputs.shape)
            # metrics.update(summed_outputs.softmax(dim=1), lbl)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 
                max_norm=0.5  # 梯度范数的阈值，可根据实际情况调整
            )
            for param in model.parameters():
                if param.grad is not None:
                        if param.grad.dtype!= torch.float32:
                            print(param.grad.dtype)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            torch.cuda.synchronize()


            lr = scheduler.get_lr()
            # print(f"Learning rate type: {type(lr)}, value: {lr}")
            lr = sum(lr) / len(lr)
            # print(f"Improving Learning rate type: {type(lr)}, value: {lr}")
            # lr = lr.real 
            # print(f"Correct Learning rate type: {type(lr)}, value: {lr}")
            if lr <= 1e-10:
                # print("....................................")
                lr = 1e-10 # minimum of lr
            train_loss += loss.item()
            
            # Clean Memory
            torch.cuda.empty_cache()
            gc.collect()

            pbar.set_description(f"Epoch: [{epoch+1}/{epochs}] Iter: [{iter+1}/{iters_per_epoch}] LR: {lr:.8f} Loss: {train_loss / (iter+1):.9f}")
        
        train_loss /= iter+1
        if (train_cfg['DDP'] and torch.distributed.get_rank() == 0) or (not train_cfg['DDP']):
            writer.add_scalar('train/loss', train_loss, epoch)

        ious, miou = metrics.compute_iou()
        acc, macc = metrics.compute_pixel_acc()
        f1, mf1 = metrics.compute_f1()
        oa = metrics.compute_oa()
        kappa = metrics.compute_kappa()

        # if use_wandb:
        train_log_data = {
            "Epoch": epoch+1,
            "Train Loss": train_loss,
            "Train mIoU": miou,
            "Train Pixel Acc": macc,
            "Train F1": mf1,
            "Train oa": oa,
            "Train kappaa":kappa
        }

        if ((epoch+1) % train_cfg['EVAL_INTERVAL'] == 0 and (epoch+1)>train_cfg['EVAL_START']) or (epoch+1) == epochs:
            if (train_cfg['DDP'] and torch.distributed.get_rank() == 0) or (not train_cfg['DDP']):
                acc, macc, f1, mf1, ious, miou, test_loss,oa,kappa = evaluate(model, valloader, device, loss_fn=loss_fn,slim_params=slim_params)
                writer.add_scalar('val/mIoU', miou, epoch)
                log_data = {
                    "Test Loss": test_loss,
                    "Test mIoU": miou,
                    "Test Pixel Acc": macc,
                    "Test F1": mf1,
                    "Test oa":oa,
                    "Test Kappa":kappa
                }
                log_data.update(train_log_data)
                print(log_data)


                if miou > best_mIoU:
                    prev_best_ckp = save_dir / f"{model_cfg['NAME']}_{model_cfg['BACKBONE']}_{dataset_cfg['NAME']}_epoch{best_epoch}_{best_mIoU}_checkpoint.pth"
                    prev_best = save_dir / f"{model_cfg['NAME']}_{model_cfg['BACKBONE']}_{dataset_cfg['NAME']}_epoch{best_epoch}_{best_mIoU}.pth"
                    if os.path.isfile(prev_best): os.remove(prev_best)
                    if os.path.isfile(prev_best_ckp): os.remove(prev_best_ckp)
                    best_mIoU = miou
                    best_epoch = epoch+1
                    cur_best_ckp = save_dir / f"{model_cfg['NAME']}_{model_cfg['BACKBONE']}_{dataset_cfg['NAME']}_epoch{best_epoch}_{best_mIoU}_checkpoint.pth"
                    cur_best = save_dir / f"{model_cfg['NAME']}_{model_cfg['BACKBONE']}_{dataset_cfg['NAME']}_epoch{best_epoch}_{best_mIoU}.pth"
                    # torch.save(model.module.state_dict() if train_cfg['DDP'] else model.state_dict(), cur_best)
                    torch.save(model.module.state_dict(), cur_best)
                    # --- 
                    torch.save({'epoch': best_epoch,
                                'model_state_dict': model.module.state_dict() if train_cfg['DDP'] else model.state_dict(),
                                'optimizer_state_dict': optimizer.state_dict(),
                                'loss': train_loss,
                                'scheduler_state_dict': scheduler.state_dict(),
                                'best_miou': best_mIoU,
                                }, cur_best_ckp)
                    logger.info(print_iou(epoch, ious, miou, acc, macc, class_names,mf1,oa,kappa))
                logger.info(print_iou(epoch, ious, miou, acc, macc, class_names,mf1,oa,kappa))
                logger.info(f"Current epoch:{epoch} mIoU: {miou} Best mIoU: {best_mIoU}")
        
    if (train_cfg['DDP'] and torch.distributed.get_rank() == 0) or (not train_cfg['DDP']):
        writer.close()
    pbar.close()
    end = time.gmtime(time.time() - start)

    table = [
        ['Best mIoU', f"{best_mIoU:.2f}"],
        ['Total Training Time', time.strftime("%H:%M:%S", end)]
    ]
    logger.info(tabulate(table, numalign='right'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='/root/MSCANet/configs/ShenZhen.yaml', help='Configuration file to use')
    args = parser.parse_args()

    with open(args.cfg) as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    fix_seeds(3407)
    setup_cudnn()
    # gpu = setup_ddp()
    modals = ''.join([m[0] for m in cfg['DATASET']['MODALS']])

    # exp_name = '_'.join([cfg['DATASET']['NAME'], model, modals])
    exp_name = cfg['WANDB_NAME']
    if cfg['USE_WANDB']:
        wandb.init(project="ProjcetName", entity="EntityName", name=exp_name)

    save_dir = Path(cfg['SAVE_DIR'], exp_name)
    if os.path.isfile(cfg['MODEL']['RESUME']):
        save_dir =  Path(os.path.dirname(cfg['MODEL']['RESUME']))
    os.makedirs(save_dir, exist_ok=True)
    logger = get_logger(save_dir / 'train.log')
    main(cfg, save_dir)
    cleanup_ddp()