# src/training/dataset_videomae_mlp.py

import os
import json
import torch
from torch.utils.data import Dataset

class VideoMAEDataset(Dataset):
    def __init__(self, json_path, video_feature_dir, genre_vocab=None):
        with open(json_path, 'r', encoding='utf-8') as f:
            all_data = json.load(f)

        # 仅保留对应 .pt 文件存在的样本
        self.data = []
        self.video_feature_dir = video_feature_dir
        for item in all_data:
            video_id = item["video"].split("v=")[-1]
            feat_path = os.path.join(video_feature_dir, f"{video_id}.pt")
            if os.path.exists(feat_path):
                self.data.append(item)

        self.genre_vocab = genre_vocab or self._build_genre_vocab()


    def _build_genre_vocab(self):
        genre_set = set()
        for item in self.data:
            genre_set.update(item["best_genre"])
        genre_list = sorted(list(genre_set))
        return {genre: idx for idx, genre in enumerate(genre_list)}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        video_id = item["video"].split("v=")[-1]
        feature_path = os.path.join(self.video_feature_dir, f"{video_id}.pt")

        # 加载 VideoMAE 的向量（tensor shape: [768]）
        feature = torch.load(feature_path)

        valence = torch.tensor(item["valence"], dtype=torch.float32)
        arousal = torch.tensor(item["arousal"], dtype=torch.float32)

        # 将 best_genre 映射为 one-hot 向量
        genre_vector = torch.zeros(len(self.genre_vocab), dtype=torch.float32)
        for genre in item["best_genre"]:
            if genre in self.genre_vocab:
                genre_vector[self.genre_vocab[genre]] = 1.0

        return feature, valence, arousal, genre_vector
