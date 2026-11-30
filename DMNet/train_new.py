import logging
import os
import sys
import time
import warnings
import glob  

from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau
import pandas as pd
from torch.cuda.amp import autocast, GradScaler

from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np

from dataset import dataset2
from opts.options import arguments
from model.WNet import WNet
from utils.utils import (
    latest_checkpoint,
    saver,
)

warnings.filterwarnings("ignore")



def compute_extended_metrics(labels, preds):
    try:
        precision = precision_score(labels, preds, zero_division=0)
        recall = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)

        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

        tpr = recall
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

        return precision, recall, tpr, tnr, fpr, fnr, f1
    except Exception as e:
        print(f"Error computing metrics: {e}")
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0


def compute_auc(all_probs, all_labels):
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.0
    return auc * 100.0


if 'PYTORCH_CUDA_ALLOC_CONF' not in os.environ:
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    print("Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True for memory management.")

opt = arguments()

logging.basicConfig(
    filename="training.log",
    format="%(asctime)s %(message)s",
    level=logging.DEBUG,
)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":


    dataset_name = os.path.basename(os.path.dirname(opt.stego_path))
    print(f"Detected Dataset Name: {dataset_name}")

    opt.checkpoints_dir = os.path.join(opt.checkpoints_dir, dataset_name)
    os.makedirs(opt.checkpoints_dir, exist_ok=True)


    train_data = dataset2.DatasetLoad(
        opt.cover_path,
        opt.stego_path,
        opt.train_size,
        transform=transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(5),
            transforms.ToTensor(),
        ]),
    )

    val_data = dataset2.DatasetLoad(
        opt.valid_cover_path,
        opt.valid_stego_path,
        opt.val_size,
        transform=transforms.Compose([transforms.ToTensor()]),
    )

    test_data = dataset2.DatasetLoad(
        opt.test_cover_path,
        opt.test_stego_path,
        opt.test_size,
        transform=transforms.Compose([transforms.ToTensor()]),
    )

    train_loader = DataLoader(train_data, batch_size=opt.batch_size, shuffle=True, num_workers=4,
                              pin_memory=True, persistent_workers=True)
    valid_loader = DataLoader(val_data, batch_size=opt.batch_size, shuffle=False, num_workers=2,
                              pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_data, batch_size=opt.batch_size, shuffle=False, num_workers=2,
                             pin_memory=True, persistent_workers=True)

    print(f"Train samples: {len(train_data)}, Valid samples: {len(val_data)}, Test samples: {len(test_data)}")


    model = WNet().to(device)
    loss_fn = nn.CrossEntropyLoss()

    optimizer = AdamW(
        lr=opt.lr,
        params=model.parameters(),
        eps=1e-8,
        weight_decay=0.0005
    )

    scaler = GradScaler()

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[180, 220, 260],
        gamma=0.1
    )

    best_valid_acc = 0.0
    best_epoch = 0
    overall_best_test_acc = 0.0
    best_overall_test_epoch = 0


    check_point = latest_checkpoint(opt.checkpoints_dir)
    if not check_point:
        START_EPOCH = 1
        print("No checkpoints found!! Retraining started...")
        current_time = time.strftime("%Y-%m-%d_%H-%M-%S")
        log_dir = f'logs/tensorboard_{current_time}_WNet2_only_tge_hfe_{dataset_name}_AdamW'
        csv_path = os.path.join(log_dir, f'{dataset_name}_metrics.csv')
    else:
        pth = os.path.join(opt.checkpoints_dir, f"net_{check_point}.pt")

        ckpt = torch.load(pth, map_location=device, weights_only=False)
        START_EPOCH = ckpt["epoch"] + 1
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        best_valid_acc = ckpt.get("best_valid_acc", 0.0)
        best_epoch = ckpt.get("best_epoch", 0)
        overall_best_test_acc = ckpt.get("overall_best_test_acc", 0.0)
        best_overall_test_epoch = ckpt.get("best_overall_test_epoch", 0)


        saved_log_dir = ckpt.get("log_dir",
                                 f'logs/tensorboard_{time.strftime("%Y-%m-%d_%H-%M-%S")}_WNet_noAttention_{dataset_name}_AdamW')


        base_log_dir = saved_log_dir.split('_BestTestAcc')[0]


        existing_dirs = glob.glob(f"{base_log_dir}*")

        if existing_dirs:

            log_dir = existing_dirs[0]
            print(f"Resuming logs in existing directory: {log_dir}")
        else:

            log_dir = saved_log_dir

        csv_path = os.path.join(log_dir, f'{dataset_name}_metrics.csv')
        # ---------------------------------------------------------

        print(
            f"Loaded checkpoint from epoch {START_EPOCH - 1} | "
            f"Best Valid Acc: {best_valid_acc:.2f}% (Epoch {best_epoch}) | "
            f"Best Test Acc: {overall_best_test_acc:.2f}% (Epoch {best_overall_test_epoch})"
        )


    writer = SummaryWriter(log_dir=log_dir)
    best_model_path = os.path.join(writer.log_dir, "best_model.pth")

    csv_columns = [
        "Epoch", "Train Loss", "Valid Loss", "Test Loss", "Train Acc", "Valid Acc", "Test Acc",
        "Valid AUC", "Test AUC",
        "Val Precision", "Val Recall", "Val TPR", "Val TNR", "Val FPR", "Val FNR", "Val F1",
        "Test Precision", "Test Recall", "Test TPR", "Test TNR", "Test FPR", "Test FNR", "Test F1",
        "LR", "Epoch Time"
    ]

    if os.path.exists(csv_path):
        results = pd.read_csv(csv_path)
        print(f"Loaded existing results from: {csv_path}")
    else:
        results = pd.DataFrame(columns=csv_columns)
        print(f"Created new results CSV at: {csv_path}")

    try:
        for epoch in range(START_EPOCH, opt.num_epochs + 1):
            print("-" * 150)
            epoch_start_time = time.time()
            model.train()

            training_loss, training_accuracy = [], []

            # ---------- Train ----------
            for i, train_batch in enumerate(train_loader):
                images = torch.cat((train_batch["cover"], train_batch["stego"]), 0)
                labels = torch.cat((train_batch["label"][0], train_batch["label"][1]), 0)

                images, labels = images.to(device), labels.to(device)

                optimizer.zero_grad()
                with autocast():
                    outputs = model(images)
                    loss = loss_fn(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                training_loss.append(loss.item())
                preds = outputs.argmax(1)
                acc = (preds == labels).float().mean() * 100
                training_accuracy.append(acc.item())

                sys.stdout.write(
                    f"\r Epoch:{epoch}/{opt.num_epochs} | Batch:{i + 1}/{len(train_loader)} | "
                    f"Loss:{training_loss[-1]:.4f} | Acc:{training_accuracy[-1]:.2f}% | "
                    f"LR:{optimizer.param_groups[0]['lr']:.8f}"
                )

            # ---------- Validation ----------
            model.eval()
            validation_loss, validation_accuracy = [], []
            val_probs, val_labels, val_preds = [], [], []

            with torch.no_grad():
                for val_batch in valid_loader:
                    images = torch.cat((val_batch["cover"], val_batch["stego"]), 0)
                    labels = torch.cat((val_batch["label"][0], val_batch["label"][1]), 0)

                    images, labels = images.to(device), labels.to(device)

                    outputs = model(images)
                    loss = loss_fn(outputs, labels)
                    validation_loss.append(loss.item())

                    preds = outputs.argmax(1)
                    acc = (preds == labels).float().mean() * 100
                    validation_accuracy.append(acc.item())

                    probs = torch.softmax(outputs, dim=1)[:, 1]
                    val_probs.extend(probs.cpu().numpy())
                    val_labels.extend(labels.cpu().numpy())
                    val_preds.extend(preds.cpu().numpy())

            valid_auc = compute_auc(val_probs, val_labels)
            val_p, val_r, val_tpr, val_tnr, val_fpr, val_fnr, val_f1 = compute_extended_metrics(val_labels, val_preds)

            avg_train_loss = np.mean(training_loss)
            avg_valid_loss = np.mean(validation_loss)
            avg_train_acc = np.mean(training_accuracy)
            avg_valid_acc = np.mean(validation_accuracy)

  
            if avg_valid_acc > best_valid_acc:
                best_valid_acc = avg_valid_acc
                best_epoch = epoch

                torch.save(model.state_dict(), best_model_path)

                val_roc_df = pd.DataFrame({
                    'label': val_labels,
                    'score': val_probs
                })
                val_roc_df.to_csv(os.path.join(writer.log_dir, 'best_valid_roc_raw.csv'), index=False)

    
            current_epoch_test_loss = 0.0
            current_epoch_test_acc = 0.0
            current_epoch_test_auc = 0.0
            test_p, test_r, test_tpr, test_tnr, test_fpr, test_fnr, test_f1 = 0, 0, 0, 0, 0, 0, 0

            torch.cuda.empty_cache()
            model.eval()

            test_loss_list, test_accuracy_list = [], []
            test_probs, test_labels, test_preds = [], [], []

            with torch.no_grad():
                for test_batch in test_loader:
                    images = torch.cat((test_batch["cover"], test_batch["stego"]), 0)
                    labels = torch.cat((test_batch["label"][0], test_batch["label"][1]), 0)

                    images, labels = images.to(device), labels.to(device)

                    outputs = model(images)
                    loss = loss_fn(outputs, labels)
                    test_loss_list.append(loss.item())

                    preds = outputs.argmax(1)
                    acc = (preds == labels).float().mean() * 100
                    test_accuracy_list.append(acc.item())

                    probs = torch.softmax(outputs, dim=1)[:, 1]
                    test_probs.extend(probs.cpu().numpy())
                    test_labels.extend(labels.cpu().numpy())
                    test_preds.extend(preds.cpu().numpy())

            current_epoch_test_loss = np.mean(test_loss_list)
            current_epoch_test_acc = np.mean(test_accuracy_list)
            current_epoch_test_auc = compute_auc(test_probs, test_labels)

            test_p, test_r, test_tpr, test_tnr, test_fpr, test_fnr, test_f1 = compute_extended_metrics(test_labels,
                                                                                                       test_preds)

            if current_epoch_test_acc > overall_best_test_acc:
                overall_best_test_acc = current_epoch_test_acc
                best_overall_test_epoch = epoch

                test_roc_df = pd.DataFrame({
                    'label': test_labels,
                    'score': test_probs
                })
                test_roc_df.to_csv(os.path.join(writer.log_dir, 'best_test_roc_raw.csv'), index=False)

            torch.cuda.empty_cache()


            epoch_time = time.time() - epoch_start_time
            scheduler.step()

            writer.add_scalars('Loss', {
                'train': avg_train_loss,
                'valid': avg_valid_loss,
                'test': current_epoch_test_loss
            }, epoch)

            writer.add_scalars('Accuracy', {
                'train': avg_train_acc,
                'valid': avg_valid_acc,
                'test': current_epoch_test_acc
            }, epoch)

            writer.add_scalar('AUC/Valid', valid_auc, epoch)
            writer.add_scalar('AUC/Test', current_epoch_test_auc, epoch)
            writer.add_scalar('LR', optimizer.param_groups[0]["lr"], epoch)

       
            results.loc[len(results)] = [
                epoch, avg_train_loss, avg_valid_loss, current_epoch_test_loss,
                avg_train_acc, avg_valid_acc, current_epoch_test_acc,
                valid_auc, current_epoch_test_auc,
                val_p, val_r, val_tpr, val_tnr, val_fpr, val_fnr, val_f1,
                test_p, test_r, test_tpr, test_tnr, test_fpr, test_fnr, test_f1,
                optimizer.param_groups[0]["lr"], epoch_time,
            ]
            results.to_csv(csv_path, index=False)

  
            print(f"\nEpoch {epoch} | "
                  f"Train Acc:{avg_train_acc:.2f}% | Valid Acc:{avg_valid_acc:.2f}% | Test Acc:{current_epoch_test_acc:.2f}% | "
                  f"Valid AUC:{valid_auc:.2f} | Test AUC:{current_epoch_test_auc:.2f} | Time:{epoch_time:.2f}s ")

            print(f"Best Valid: {best_valid_acc:.2f}% (Epoch {best_epoch}) | "
                  f"Best Test: {overall_best_test_acc:.2f}% (Epoch {best_overall_test_epoch})")


            saver({
                "epoch": epoch,
                "opt": opt,
                "train_loss": avg_train_loss,
                "valid_loss": avg_valid_loss,
                "test_loss": current_epoch_test_loss,
                "train_accuracy": avg_train_acc,
                "valid_accuracy": avg_valid_acc,
                "test_accuracy": current_epoch_test_acc,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(), 
                "lr": optimizer.param_groups[0]["lr"],
                "best_valid_acc": best_valid_acc,
                "best_epoch": best_epoch,
                "overall_best_test_acc": overall_best_test_acc,
                "best_overall_test_epoch": best_overall_test_epoch,
                "log_dir": log_dir,  
                "csv_path": csv_path,  
            }, opt.checkpoints_dir, epoch)

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving final logs...")

    finally:

        writer.close()

        if os.path.exists(log_dir):

            base_log_dir = log_dir.split('_BestTestAcc')[0]

            new_log_dir = f"{base_log_dir}_BestTestAcc_{overall_best_test_acc:.2f}"

            if log_dir != new_log_dir:
                try:
                    os.rename(log_dir, new_log_dir)
                except Exception as e:
                    print(f"\n文件夹重命名失败 (可能文件仍被占用): {e}")

        print("\nExiting training script.")