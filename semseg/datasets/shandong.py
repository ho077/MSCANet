import os
import torch 
import numpy as np
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import io
from torchvision import transforms
from pathlib import Path
from typing import Tuple
import glob
import einops
from torch.utils.data import DataLoader
from torch.utils.data import DistributedSampler, RandomSampler
# from semseg.augmentations_mm import get_train_augmentation
import cv2
import random
from PIL import Image, ImageOps, ImageFilter
import sys
class SD(Dataset):
    """
    num_classes: 6
    """
    # CLASSES = ['background','farmland','city','village','water','forset','road','others',]

    # PALETTE = torch.tensor([
    #     [0, 0, 0],        # background 黑色
    #     [204, 102, 0],    # farmland 棕色，这里使用常见的棕色RGB值，具体可根据实际微调
    #     [255, 0, 0],      # city 红色
    #     [255, 255, 0],    # village 黄色
    #     [0, 0, 255],      # water 蓝色
    #     [85, 167, 0],      # forest 绿色
    #     [0, 255, 255],  # road 浅蓝色，类似常见的道路标识浅蓝色
    #     [153, 102, 153]     # others 紫色
    # ])

    def __init__(self, root: str = r'/hy-tmp/shandong', split: str = 'train', transform = None, modals = ['m1', 'm2'], case = None) -> None:
        super().__init__()
        assert split in ['train', 'val']
        self.split = split
        self.root = root
        self.transform = transform
        self.n_classes = 5
        self.ignore_label = 255
        self.modals = modals

        	
        self.img_h = 256
        self.img_w = 256
        max_dim = max(self.img_h, self.img_w)


        self.files = self._get_file_names(split)
    
        print(f"Found {len(self.files)} {split} images.")

    def __len__(self) -> int:
        return len(self.files)
    
    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        item_name = str(self.files[index])
        rgb_path = os.path.join(*[self.root,'shandong' ,'GF2', item_name+'.jpg'])
        tir_path = os.path.join(*[self.root, 'shandong','GF3', item_name+'.jpg'])
        lbl_path = os.path.join(*[self.root, 'shandong','label', item_name+'.png'])


        # mask_path = os.path.join(*[self.root, 'predict_splited', item_name])

        # _img = cv2.imread(rgb_path,-1)[:,:,::-1]
        # R = _img[:, :, 0]  # 提取红色通道
        # G = _img[:, :, 1]  # 提取绿色通道
        # # B = _img[:, :, 2]  # 
        # NIR = _img[:, :, 3]  # 提取NIR通道
        # _img = np.stack((R, G,NIR), axis=-1)
        _img = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        _img= _img[:, :, ::-1] 
        _img = _img.astype(np.float32)/65535 if _img.dtype==np.uint16 else _img.astype(np.float32)/255
        # print(_img.shape)
        _target = cv2.imread(lbl_path,-1)
        # _mask = cv2.imread(mask_path,-1)[:,:,::-1]

        _tir  = cv2.imread(tir_path,-1)
        _tir = _tir.astype(np.float32)/65535 if _tir.dtype==np.uint16 else _tir.astype(np.float32)/255
        _tir = np.stack([_tir, _tir, _tir], axis=2) # H x W x 3


        # _img, _target, _sar, _mask = _img[:,self._left_offset:], _target[:,self._left_offset:], \
        #        _sar[:,self._left_offset:],  _mask[:,self._left_offset:]
        sample = {'m1': _img, 'label': _target, 'm2': _tir}

        if self.split == "train":
            sample = self.transform_tr(sample)
        elif self.split == 'val':
            sample = self.transform_val(sample)
        elif self.split == 'test':
            sample = self.transform_val(sample)
        else:
            raise NotImplementedError()
        label = sample['label'].long()
        sample = [sample[k] for k in self.modals]
        # del _img, _target, _aolp, _dolp, _nir, _nir_mask, _mask
        return sample, label,item_name

    def transform_tr(self, sample):
        composed_transforms = transforms.Compose([
            # RandomHorizontalFlip(),
            # RandomScaleCrop(base_size=self.base_size, crop_size=self.crop_size, fill=255),
            # RandomGaussianBlur(),
            # Normalize(),
            ToTensor()])

        return composed_transforms(sample)

    def transform_val(self, sample):
        composed_transforms = transforms.Compose([
            # FixScaleCrop(crop_size=1024),
            # Normalize(),
            ToTensor()])

        return composed_transforms(sample)

    def _get_file_names(self, split_name):
        assert split_name in ['train', 'val']
        source = os.path.join(self.root, 'test.txt') if split_name == 'val' else os.path.join(self.root, 'train.txt')
        file_names = []
        with open(source) as f:
            files = f.readlines()
        for item in files:
            file_name = item.strip()
            if ' ' in file_name:
                # --- KITTI-360
                file_name = file_name.split(' ')[0]
            file_names.append(file_name.split('.')[0])
        return file_names
    
class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        # swap color axis because
        # numpy image: H x W x C
        # torch image: C X H X W
        img = sample['m1']
        mask = sample['label']
        tir  = sample['m2']

        img = np.array(img).astype(np.float32).transpose((2, 0, 1))
        mask = np.array(mask).astype(np.float32)
        tir = np.array(tir).astype(np.float32).transpose((2, 0, 1))
        
        img = torch.from_numpy(img).float()
        mask = torch.from_numpy(mask).float()
        # mask = mask/10
        # mask = torch.where(mask == 255, 5,mask)
        tir = torch.from_numpy(tir).float()



        return {'m1': img,
                'label': mask,
                'm2'  : tir,}


if __name__ == '__main__':
    # traintransform = get_train_augmentation((1024, 1224), seg_fill=255)

    trainset = SD(split='train')
    trainloader = DataLoader(trainset, batch_size=1, num_workers=0, drop_last=False, pin_memory=False)

    for i, (sample, lbl) in enumerate(trainloader):
        print(len(sample))
        print(sample[0].shape)
        print(sample[1].shape)
        print("------------")
        print(lbl.shape)
        break
    print("test")


