import numpy as np
import torch
from dataset.dataset import C4SpanCorruptionDataset
from tokenizer.hugging_face_tokenizer_wrapper import HFTokenizerWrapper 
from model.T5 import T5_Transformer
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn as nn


def make_scheduler(optimizer: optim.Optimizer, warmup_steps: int, max_steps: int, min_lr: float = 1e-6):
    """Linear warmup from ~0 to the base LR, then cosine decay to min_lr."""
    warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps - warmup_steps, eta_min=min_lr)
    return optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


def train_function(
        model : T5_Transformer,
        train_loader : DataLoader,
        optimizer : optim.AdamW,
        lr_scheduler : optim.lr_scheduler.LRScheduler,
        max_steps : int,
        device : torch.device):
    model.train()
    total_loss = 0.0
    steps_done = 0  
    
    for (batch_idx, batch) in enumerate(train_loader):
        if batch_idx >= max_steps:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}  

        optimizer.zero_grad(set_to_none=True) 
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16): 
            logits, loss, _ = model(**batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping to prevent exploding gradients
        optimizer.step()
        lr_scheduler.step()  
        total_loss += loss.item()
        steps_done += 1  

    train_loss = total_loss / steps_done  
    train_perplexity = np.exp(train_loss)

    return train_loss, train_perplexity


def validation_function(
        model : T5_Transformer,
        val_loader : DataLoader,
        device : torch.device):
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for (batch_idx, batch) in enumerate(val_loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16): # CHANGED comment: Mixed precision
                logits, loss, _ = model(**batch)
            total_loss += loss.item()
    val_loss = total_loss / len(val_loader)  
    val_perplexity = np.exp(val_loss)
    return val_loss, val_perplexity