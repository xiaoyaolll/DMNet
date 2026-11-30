"""This module provides utility function for training."""
import os
import re
from typing import Any, Dict, Optional
import torch
from torch import nn

from opts.options import arguments

opt = arguments()

def saver(state: Dict[str, float], save_dir: str, epoch: int) -> None:

    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "net_" + str(epoch) + ".pt")
    torch.save(state, save_path)

def latest_checkpoint(checkpoint_dir: str = None) -> Optional[int]:

    target_dir = checkpoint_dir if checkpoint_dir is not None else opt.checkpoints_dir
    if not os.path.exists(target_dir):
        return None
    files = os.listdir(target_dir)
    numbers = []
    for f in files:
        match = re.match(r"net_(\d+)\.pt", f)
        if match:
            numbers.append(int(match.group(1)))
    if not numbers:
        return None
    return max(numbers)