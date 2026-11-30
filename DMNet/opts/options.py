"""This module provides method to enter various input to the model training."""
import argparse


def arguments() -> str:
    """This function returns arguments."""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cover_path",
        default="/home/ps/Desktop/dataset9/cover/train"
    )
    parser.add_argument(
        "--stego_path",
        default="/home/ps/Desktop/dataset9/SUNIWARD04/train"
    )
    parser.add_argument(
        "--valid_cover_path",
        default="/home/ps/Desktop/dataset9/cover/valid"
    )
    parser.add_argument(
        "--valid_stego_path",
        default="/home/ps/Desktop/dataset9/SUNIWARD04/valid"
    )
    parser.add_argument(
        "--test_cover_path",
        default="/home/ps/Desktop/dataset9/cover/test",
    )
    parser.add_argument(
        "--test_stego_path",
        default="/home/ps/Desktop/dataset9/SUNIWARD04/test",
    )
    parser.add_argument("--checkpoints_dir", default="./checkpoints/")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_epochs", type=int, default=300)
    parser.add_argument("--train_size", type=int, default=6000)
    parser.add_argument("--val_size", type=int, default=1000)
    parser.add_argument("--test_size", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=0.002)

    opt = parser.parse_args()
    return opt
