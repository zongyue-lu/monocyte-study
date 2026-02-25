import os
import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision import transforms
from sklearn.metrics import classification_report
from tqdm import tqdm
from collections import OrderedDict
import torch.multiprocessing as mp
import torch.distributed as dist

from luzongyuelib.model.default import build_huang_100x_cls_effnet_model
from luzongyuelib.constants import CELL_35_CLASSES
from dataset import MyDataset 

itos = dict(item.value for item in CELL_35_CLASSES)
stoi = { v: k for k, v in itos.items() }

import pandas as pd
from sklearn.model_selection import train_test_split
import math

# ====== 分布式初始化 ======
def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

# ====== 模型构建 ======
def build_cls_model():
    model = build_huang_100x_cls_effnet_model(35)
    ckp = "checkpoint.pth_.tar"
    state_dict = torch.load(ckp, weights_only=True)['state_dict']
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:]
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict, strict=False)
    return model

# ====== Scheduler 构建 ======
def build_scheduler(optimizer, num_epochs, steps_per_epoch, warmup_epochs=2):
    """构建带 Warmup 的 Cosine Annealing Scheduler"""
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            # 线性 warmup
            return float(step) / float(max(1, warmup_steps))
        # cosine decay
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return scheduler

# ====== 训练逻辑 ======
def train(rank, world_size):
    setup(rank, world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    # ======== 数据准备 ========
    df_train = pd.read_pickle("intermediate/df_train.pkl")
    df_train = df_train[['path', 'xmin', 'xmax', 'ymin', 'ymax', 'text_label']].rename(columns=dict(path='image', text_label='label')).dropna(subset=['label'])
    value_counts = df_train.label.value_counts()
    df_train = df_train[df_train.label.isin(value_counts[value_counts > 1].index.tolist())]
    df_train, df_val = train_test_split(df_train, test_size=0.2, random_state=42, stratify=df_train.label)

    train_dataset = MyDataset(df_train, train=True)
    val_dataset = MyDataset(df_val, train=False)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=48, sampler=train_sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=48, sampler=val_sampler, num_workers=4, pin_memory=True)

    # ======== 模型 ========
    model = build_cls_model().to(device)
    model = DDP(model, device_ids=[rank], output_device=rank)
 
    # ======== 优化器 + Scheduler ========
    optimizer = optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)  # 小学习率适合微调
    scheduler = build_scheduler(optimizer, num_epochs=20, steps_per_epoch=len(train_loader), warmup_epochs=2)
    criterion = nn.CrossEntropyLoss()

    # ======== 训练循环 ========
    num_epochs = 20
    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        total_loss = 0.0

        if rank == 0:
            pbar = tqdm(total=len(train_loader), desc=f"Epoch {epoch+1}/{num_epochs}")

        for step, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()  # 每 step 更新一次学习率

            total_loss += loss.item()
            if rank == 0:
                pbar.update(1)
                pbar.set_postfix(loss=loss.item(), lr=optimizer.param_groups[0]['lr'])

        if rank == 0:
            pbar.close()
            print(f"Epoch {epoch+1} | Train Loss: {total_loss / len(train_loader):.4f}")

        # ======== 验证 ========
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)

                all_preds.append(preds)
                all_labels.append(labels)

        # 拼接并放在当前 GPU
        all_preds_tensor = torch.cat(all_preds).to(device)
        all_labels_tensor = torch.cat(all_labels).to(device)
        gathered_preds = [torch.zeros_like(all_preds_tensor, device=device) for _ in range(world_size)]
        gathered_labels = [torch.zeros_like(all_labels_tensor, device=device) for _ in range(world_size)]
        dist.all_gather(gathered_preds, all_preds_tensor)
        dist.all_gather(gathered_labels, all_labels_tensor)

        if rank == 0:
            preds_all = torch.cat(gathered_preds, dim=0)
            labels_all = torch.cat(gathered_labels, dim=0)
            valid_mask = labels_all != -1
            preds_all = preds_all[valid_mask].cpu().numpy()
            labels_all = labels_all[valid_mask].cpu().numpy()
            acc = (preds_all == labels_all).mean() if labels_all.size > 0 else 0.0
            print(f"Validation Loss: {val_loss / max(1, len(val_loader)):.4f}, Acc: {acc:.4f}")
            unique_labels = np.unique(labels_all)
            target_names = [itos[i] for i in unique_labels]
            print("\nClassification Report:")
            print(classification_report(labels_all, preds_all, labels=unique_labels, target_names=target_names,
                digits=4, zero_division=0))

        if rank == 0:
            print(f"Validation Loss: {val_loss / len(val_loader):.4f}, Acc: {acc:.4f}")
            torch.save(model.module.state_dict(), f"checkpoints/model_epoch_{epoch+1}.pth")

    cleanup()

# ====== 启动多卡训练 ======
if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    print(f"Using {world_size} GPUs")
    mp.spawn(train, args=(world_size,), nprocs=world_size, join=True)
