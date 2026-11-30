"""This module provides utility function for training."""
import os
import re
from typing import Any, Dict
import torch
from torch import nn

from opts.options import arguments

opt = arguments()


def saver(state: Dict[str, float], save_dir: str, epoch: int) -> None:
    torch.save(state, save_dir + "net_" + str(epoch) + ".pt")


def latest_checkpoint() -> int:
    """Returns latest checkpoint, including 0."""
    if not os.path.exists(opt.checkpoints_dir):
        return None
    files = os.listdir(opt.checkpoints_dir)
    numbers = []
    for f in files:
        match = re.match(r"net_(\d+)\.pt", f)  
        if match:
            numbers.append(int(match.group(1)))
    if not numbers:  
        return None
    return max(numbers)  


def adjust_learning_rate(optimizer: Any, epoch: int) -> None:
    """Sets the learning rate to the initial learning_rate and decays by 10
    every 30 epochs."""
    learning_rate = opt.lr * (0.1 ** (epoch // 50))
    for param_group in optimizer.param_groups:
        param_group["lr"] = learning_rate




def weights_init(param: Any) -> None:
    """Initializes weights of Conv and fully connected."""

    if isinstance(param, nn.Conv2d):
        torch.nn.init.xavier_uniform_(param.weight.data)
        if param.bias is not None:
            torch.nn.init.constant_(param.bias.data, 0.2)
    elif isinstance(param, nn.Linear):
        torch.nn.init.normal_(param.weight.data, mean=0.0, std=0.01)
        torch.nn.init.constant_(param.bias.data, 0.0)
