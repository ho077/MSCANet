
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
import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
class RAT(Dataset):
    """
    num_classes: 9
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

    def __init__(self, root: str = r'/hy-tmp/RAT', split: str = 'train', transform = None, modals = ['rgb', 'tir'], case = None) -> None:
        super().__init__()
        assert split in ['train', 'val','test']
        self.split = split
        self.root = root
        self.transform = transform
        self.n_classes = 9
        self.ignore_label = 255
        self.modals = modals

        	
        self.img_h = 512
        self.img_w = 640
        max_dim = max(self.img_h, self.img_w)


        self.files = self._get_file_names(split)
    
        print(f"Found {len(self.files)} {split} images.")

    def __len__(self) -> int:
        return len(self.files)

    
    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor, str]:
        item_name = str(self.files[index])
        rgb_path = os.path.join(*[self.root, 'RGB', item_name])
        tir_path = os.path.join(*[self.root, 'TIR', item_name])
        lbl_path = os.path.join(*[self.root, 'Seg_annos', item_name])

        _img = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        _img= _img[:, :, ::-1] 
        _img = _img.astype(np.float32)/65535 if _img.dtype==np.uint16 else _img.astype(np.float32)/255
        # print(_img.shape)
        _target = cv2.imread(lbl_path,-1)
        # _mask = cv2.imread(mask_path,-1)[:,:,::-1]

        _tir  = cv2.imread(tir_path,-1)
        # _tir = _tir.astype(np.float32)/65535 if _tir.dtype==np.uint16 else _tir.astype(np.float32)/255
        # _tir = np.stack([_tir, _tir, _tir], axis=2) # H x W x 3


        # _img, _target, _sar, _mask = _img[:,self._left_offset:], _target[:,self._left_offset:], \
        #        _sar[:,self._left_offset:],  _mask[:,self._left_offset:]
        sample = {'rgb': _img, 'label': _target, 'tir': _tir}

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
        assert split_name in ['train', 'val','test']
        
        if split_name == 'test' :
            source = os.path.join(self.root, 'test.txt') 
        elif split_name == 'val':
            source = os.path.join(self.root,'val.txt')
        else:
            source=os.path.join(self.root, 'train.txt')
        file_names = []
        with open(source) as f:
            files = f.readlines()
        for item in files:
            file_name = item.strip()
            if ' ' in file_name:
                # --- KITTI-360
                file_name = file_name.split(' ')[0]
            file_names.append(file_name+'.png')
        return file_names
    
class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        # swap color axis because
        # numpy image: H x W x C
        # torch image: C X H X W
        img = sample['rgb']
        mask = sample['label']
        tir  = sample['tir']

        img = np.array(img).astype(np.float32).transpose((2, 0, 1))
        mask = np.array(mask).astype(np.float32)
        tir = np.array(tir).astype(np.float32).transpose((2, 0, 1))
        
        img = torch.from_numpy(img).float()
        mask = torch.from_numpy(mask).float()
        # mask = mask/10
        # mask = torch.where(mask == 0, mask + 255, mask - 1)
        tir = torch.from_numpy(tir).float()



        return {'rgb': img,
                'label': mask,
                'tir'  : tir,}

class Normalize(object):
    """Normalize a tensor image with mean and standard deviation calculated from the data itself.
    mean [100.98804422  41.85042942  38.98117347  32.12732993]
    std  [31.10167592 18.36333765 18.77555817 17.89509809]
    """
    def __init__(self, mean=(100.98804422, 41.85042942,32.12732993), std=(31.10167592, 18.36333765, 17.89509809)):
        self.mean = mean
        self.std = std


    def __call__(self, sample):
        img = sample['opt']
        img = np.array(img).astype(np.float32)
        # self.calculate_mean_std(sample)
        
        img -= self.mean
        img /= self.std

        mask = sample['label']
        mask = np.array(mask).astype(np.float32)

        sar = sample['sar']
        sar = np.array(sar).astype(np.float32)
        sar /= 255

        return {'opt': img,
                'label': mask,
                'sar'  : sar,
                'u_map': sample['u_map'],
                'v_map': sample['v_map'],
                'mask': sample['mask']}

if __name__ == '__main__':
    # traintransform = get_train_augmentation((1024, 1224), seg_fill=255)

    trainset = RAT(split='train')
    trainloader = DataLoader(trainset, batch_size=1, num_workers=0, drop_last=False, pin_memory=False)

    for i, (sample, lbl) in enumerate(trainloader):
        print(len(sample))
        print(sample[0].shape)
        print(sample[1].shape)
        print("------------")
        print(lbl.shape)
        break
    print("test")


