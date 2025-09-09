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
import json
import random
from PIL import Image, ImageOps, ImageFilter
import sys
class VALID(Dataset):
    """
    num_classes: 31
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

    def __init__(self, root: str = r'/hy-tmp', split: str = 'train', transform = None, modals = ['rgb', 'dsm'], case = None) -> None:
        super().__init__()
        assert split in ['train', 'val']
        self.split = split
        self.root = root
        self.transform = transform
        self.n_classes = 31
        self.ignore_label = 255
        self.modals = modals

        	
        self.img_h = 1024
        self.img_w = 1024
        max_dim = max(self.img_h, self.img_w)

        self.color_to_id = self._load_color_mapping(root+'/categories.json')
        self.files = self._get_file_names(split)
    
        print(f"Found {len(self.files)} {split} images.")

    def __len__(self) -> int:
        return len(self.files)
    
    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        item_name = str(self.files[index])

        json_path = os.path.join(*[self.root, 'label', item_name])

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        index= data['id']
        rgb_path = os.path.join(*[self.root, data['file_name']])
        dsm_path = os.path.join(*[self.root, 'depth', index+'.png'])
        lbl_path = os.path.join(*[self.root, data['segmentation']['semantic_filename']])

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
        _target= self.convert_color_to_id_fast(_target)
        # _mask = cv2.imread(mask_path,-1)[:,:,::-1]

        _dsm  = cv2.imread(dsm_path,-1)
        _dsm = _dsm.astype(np.float32)/255
        _dsm = np.stack([_dsm, _dsm, _dsm], axis=2) # H x W x 3


        # _img, _target, _sar, _mask = _img[:,self._left_offset:], _target[:,self._left_offset:], \
        #        _sar[:,self._left_offset:],  _mask[:,self._left_offset:]
        sample = {'rgb': _img, 'label': _target, 'dsm': _dsm}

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

    def convert_color_to_id_fast(self, color_image):
        """更高效的向量化转换方法"""
        # 提取BGR通道
        b = color_image[:, :, 0]
        g = color_image[:, :, 1]
        r = color_image[:, :, 2]
        
        # 初始化ID图像
        id_image = np.zeros(b.shape, dtype=np.int32)
        # 批量处理每个颜色
        for (color, id) in self.color_to_id.items():
            mask = (b == color[0]) & (g == color[1]) & (r == color[2])
            id_image[mask] = id

        return id_image

    
    def _load_color_mapping(self, category_json_path):
        """从category.json加载颜色到ID的映射"""
        with open(category_json_path, 'r', encoding='utf-8') as f:
            categories = json.load(f)
            
        # 创建颜色到ID的映射字典，注意OpenCV读取的是BGR格式
        color_map = {}
        for cat in categories:
            # 将RGB颜色转换为BGR（因为OpenCV读取的是BGR格式）
            bgr_color = (cat['color'][2], cat['color'][1], cat['color'][0])
            color_map[bgr_color] = cat['id']
            
        return color_map
    def _get_file_names(self, split_name):
        assert split_name in ['train', 'val']
        source = os.path.join(self.root, 'splits/seg_test.txt') if split_name == 'val' else os.path.join(self.root, 'splits/seg_train.txt')
        label_names = []
        with open(source) as f:
            files = f.readlines()
        for item in files:
            file_name = item.strip()
            if file_name:
                label_names.append(file_name)
        return label_names
    
class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        # swap color axis because
        # numpy image: H x W x C
        # torch image: C X H X W
        img = sample['rgb']
        mask = sample['label']
        dsm  = sample['dsm']

        img = np.array(img).astype(np.float32).transpose((2, 0, 1))
        mask = np.array(mask).astype(np.float32)
        dsm = np.array(dsm).astype(np.float32).transpose((2, 0, 1))
        
        img = torch.from_numpy(img).float()
        mask = torch.from_numpy(mask).float()
        # mask = mask/10
        # mask = torch.where(mask == 0, mask + 255, mask - 1)
        dsm = torch.from_numpy(dsm).float()



        return {'rgb': img,
                'label': mask,
                'dsm'  : dsm,}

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

    trainset = VALID(split='train')
    trainloader = DataLoader(trainset, batch_size=1, num_workers=0, drop_last=False, pin_memory=False)

    for i, (sample, lbl) in enumerate(trainloader):
        print(len(sample))
        print(sample[0].shape)
        print(sample[1].shape)
        print("------------")
        print(lbl.shape)
        break
    print("test")


