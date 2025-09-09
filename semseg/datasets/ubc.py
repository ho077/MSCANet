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
sys.path.insert(0, 'E:\\code\\python\\MMSFormer')
class UBC(Dataset):
    """
    num_classes: 12
    """
    CLASSES = ['flat_roof', 'gable_roof', 'gambrel_roof', 'row_roof', 'multiple_eave_roof', 'hipped_roof_v1', 'hipped_roof_v2', 'mansard_roof', 'pyramid_roof', 'arched_roof', 'revolved', 'other']


    PALETTE = torch.tensor([
        [220, 20, 60],      # flat_roof 对应红色
        [119, 11, 32],      # gable_roof 对应深红色
        [0, 0, 142],      # gambrel_roof 对应深蓝色
        [0, 0, 230],      # row_roof 对应蓝色
        [106, 0, 228],    # multiple_eave_roof 对应紫色
        [0, 60, 100],    # hipped_roof_v1 对应深青绿色
        [0, 80, 100],    # hipped_roof_v2 对应青绿色
        [0, 0, 70],      # mansard_roof 对应深蓝色（稍浅于gambrel_roof）
        [0, 0, 192],      # pyramid_roof 对应蓝色
        [250, 130, 30],    # arched_roof 对应橙色
        [100, 170, 30],      # revolved 对应绿色
        [220, 220, 0]     # other 对应黄色
    ])

    def __init__(self, root: str = 'F:/DataSet/UBCv2/', split: str = 'train', transform = None, modals = ['opt', 'sar'], case = None) -> None:
        super().__init__()
        assert split in ['train', 'val']
        self.split = split
        self.root = root

        self.n_classes = len(self.CLASSES)
        self.ignore_label = 255
        self.modals = modals
        self._left_offset = 192


        self.base_size = 512
        self.crop_size = 512
        self.files = self._get_file_names(split)
    


    def __len__(self) -> int:
        return len(self.files)
    
    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        item_name = str(self.files[index])
        opt_path = os.path.join(*[self.root, 'opt', item_name])
        sar_path = os.path.join(*[self.root, 'sar', item_name])
        lbl_path = os.path.join(*[self.root, 'label', item_name.rsplit('.', 1)[0]+ '_label' + '.png'])
        # print(lbl_path)


        _img = cv2.imread(opt_path,-1)[:,:,::-1]
        R = _img[:, :, 0]  # 提取红色通道
        G = _img[:, :, 1]  # 提取绿色通道
        B = _img[:, :, 2]  # 

        _img = np.stack((R, G,B), axis=-1)
        _img = _img.astype(np.float32)/65535 if _img.dtype==np.uint16 else _img.astype(np.float32)/255
        _target = cv2.imread(lbl_path,-1)
        # print(_target.shape)


        _sar  = cv2.imread(sar_path,-1)
        _sar = _sar.astype(np.float32)/65535 if _sar.dtype==np.uint16 else _sar.astype(np.float32)/255
        _sar = np.stack([_sar, _sar, _sar], axis=2) # H x W x 3


        # _img, _target, _sar, _mask = _img[:,self._left_offset:], _target[:,self._left_offset:], \
        #        _sar[:,self._left_offset:],  _mask[:,self._left_offset:]
        sample = {'opt': _img, 'label': _target, 'sar': _sar}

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
        return sample, label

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
            file_names.append(file_name)
        return file_names
    
class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        # swap color axis because
        # numpy image: H x W x C
        # torch image: C X H X W
        img = sample['opt']
        mask = sample['label']
        sar  = sample['sar']


        img = np.array(img).astype(np.float32).transpose((2, 0, 1))
        mask = np.array(mask).astype(np.float32)

        sar = np.array(sar).astype(np.float32).transpose((2, 0, 1))
        
        img = torch.from_numpy(img).float()
        mask = torch.from_numpy(mask).float()

        mask = torch.where(mask == 0, mask + 255, mask - 1)
        sar = torch.from_numpy(sar).float()



        return {'opt': img,
                'label': mask,
                'sar'  : sar,}


if __name__ == '__main__':
    # traintransform = get_train_augmentation((1024, 1224), seg_fill=255)

    trainset = UBC(split='train')
    trainloader = DataLoader(trainset, batch_size=1, num_workers=0, drop_last=False, pin_memory=False)

    for i, (sample, lbl) in enumerate(trainloader):
        print(len(sample))
        print(sample[0].shape)
        print(sample[1].shape)
        print("------------")
        print(lbl.shape)
        break
    print("test")


