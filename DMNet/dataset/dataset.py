import os
import random
from typing import Tuple, Dict
import torch
from torch import Tensor
from torch.utils.data import Dataset
import imageio.v2 as io 
import numpy as np


class DatasetLoad(Dataset):
    """This class returns the data samples with synchronized augmentation."""

    def __init__(
            self,
            cover_path: str,
            stego_path: str,
            size: int,
            transform=None,  
            augment: bool = False,  
            aug_config: Dict = None  
    ) -> None:
        """Constructor.
        Args:
            augment (bool): If True, apply synchronized augmentation.
        """
        self.cover = cover_path
        self.stego = stego_path
        self.data_size = size
        self.transform = transform
        self.augment = augment


        self.aug_config = aug_config if aug_config is not None else {
            'hflip': True,
            'vflip': True,
            'rot90': True
        }

    def __len__(self) -> int:
        return self.data_size

    def __getitem__(self, index: int) -> dict:
        index += 1
        img_name = str(index) + ".pgm"

        try:
    
            cover_img = io.imread(os.path.join(self.cover, img_name))
            stego_img = io.imread(os.path.join(self.stego, img_name))
        except Exception as e:
            print(f"Error loading {img_name}: {e}")
            
            cover_img = np.zeros((256, 256), dtype=np.uint8)
            stego_img = np.zeros((256, 256), dtype=np.uint8)


        cover_tensor = torch.from_numpy(cover_img.copy()).float() / 255.0
        stego_tensor = torch.from_numpy(stego_img.copy()).float() / 255.0


        if cover_tensor.dim() == 2:
            cover_tensor = cover_tensor.unsqueeze(0)
        if stego_tensor.dim() == 2:
            stego_tensor = stego_tensor.unsqueeze(0)


        if self.augment:

            if self.aug_config.get('rot90', False):
                k = random.randint(0, 3)  # 0, 1, 2, 3
                if k > 0:
                    cover_tensor = torch.rot90(cover_tensor, k, [1, 2])
                    stego_tensor = torch.rot90(stego_tensor, k, [1, 2])  


            if self.aug_config.get('hflip', False):
                if random.random() < 0.5:
                    cover_tensor = torch.flip(cover_tensor, [2])  # dim 2 is Width
                    stego_tensor = torch.flip(stego_tensor, [2])


            if self.aug_config.get('vflip', False):
                if random.random() < 0.5:
                    cover_tensor = torch.flip(cover_tensor, [1])  # dim 1 is Height
                    stego_tensor = torch.flip(stego_tensor, [1])

        label1 = torch.tensor(0, dtype=torch.long)
        label2 = torch.tensor(1, dtype=torch.long)

        return {
            "cover": cover_tensor,
            "stego": stego_tensor,
            "label": [label1, label2]
        }