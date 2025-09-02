# src/training/train_videomae_mlp.py
"""
VideoMAE-MLP 模型训练脚本
训练情感与风格特征回归模型。
"""
from logs.training_logger_utils import LossLogger
logger = LossLogger("src/training/logs/mlp_training_log.csv")

resume = True  # 是否加载之前保存的模型
start_epoch = 0
best_loss = float('inf')

import os
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from dataset_videomae_mlp import VideoMAEDataset
from model_videomae_mlp import VideoMAEMLP

# 配置项
json_path = "scripts/dsEmoGnrExtraction/HarmonySet_Train_VA_Gnr_Extraction.json"
video_feat_dir = "data/videomae_features"  # 你需要提前将每个video_id对应的.pt文件放入此目录
batch_size = 32
num_epochs = 200
lr = 1e-4
checkpoint_dir = "checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

# 加载数据集
dataset = VideoMAEDataset(json_path, video_feat_dir)
genre_dim = len(dataset.genre_vocab)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# 初始化模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VideoMAEMLP(input_dim=768, hidden_dim=512, genre_dim=genre_dim).to(device)

if resume:
    ckpt_path = os.path.join(checkpoint_dir, "model_best.pt")
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        dataset.genre_vocab = checkpoint["genre_vocab"]
        print("✅ Loaded checkpoint from previous training.")

# 损失函数
mse_loss = nn.MSELoss()
bce_loss = nn.BCEWithLogitsLoss()

# 优化器
optimizer = optim.AdamW(model.parameters(), lr=lr)

start_epoch = 300  # 手动设置上一次训练的最后轮数
best_loss = float('inf')
for epoch in range(start_epoch, start_epoch + num_epochs):
    model.train()
    total_val_loss, total_arou_loss, total_genre_loss = 0, 0, 0

    for features, valence, arousal, genre in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        features, valence, arousal, genre = features.to(device), valence.to(device), arousal.to(device), genre.to(device)

        pred_valence, pred_arousal, pred_genre = model(features)

        loss_val = mse_loss(pred_valence, valence)
        loss_arou = mse_loss(pred_arousal, arousal)
        loss_genre = bce_loss(pred_genre, genre)

        total_loss = loss_val + loss_arou + loss_genre

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        total_val_loss += loss_val.item()
        total_arou_loss += loss_arou.item()
        total_genre_loss += loss_genre.item()

    print(f"Epoch {epoch+1}: Valence Loss = {total_val_loss:.4f}, Arousal Loss = {total_arou_loss:.4f}, Genre Loss = {total_genre_loss:.4f}")

    # 保存最优模型
    current_loss = total_val_loss + total_arou_loss + total_genre_loss
    if current_loss < best_loss:
        best_loss = current_loss
        torch.save({
            "model_state_dict": model.state_dict(),
            "genre_vocab": dataset.genre_vocab,
        }, os.path.join(checkpoint_dir, "model_best.pt"))
        print("✅ Model saved at best checkpoint.")
    
    logger.log(
        epoch,
        valence_loss=total_val_loss / len(dataloader),
        arousal_loss=total_arou_loss / len(dataloader),
        genre_loss=total_genre_loss / len(dataloader)
    )

from logs.training_logger_utils import plot_loss_curve
plot_loss_curve("src/training/logs/mlp_training_log.csv")