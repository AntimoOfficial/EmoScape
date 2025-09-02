# src/training/model_videomae_mlp.py

import torch
import torch.nn as nn

class VideoMAEMLP(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512, genre_dim=20):
        super(VideoMAEMLP, self).__init__()

        self.shared_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # 输出头
        self.valence_head = nn.Linear(hidden_dim, 1)
        self.arousal_head = nn.Linear(hidden_dim, 1)
        self.genre_head = nn.Linear(hidden_dim, genre_dim)  # 多标签输出（每类sigmoid）

    def forward(self, x):
        x = self.shared_mlp(x)

        valence = torch.sigmoid(self.valence_head(x))  # 保证输出在0~1
        arousal = torch.sigmoid(self.arousal_head(x))
        genre_logits = self.genre_head(x)  # 注意：训练时需要配合 BCEWithLogitsLoss

        return valence.squeeze(1), arousal.squeeze(1), genre_logits
