
import os
"""
VideoMAE 语义特征提取模块
输入视频片段，输出情感与风格特征。
"""
import cv2
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import VideoMAEImageProcessor, VideoMAEModel
from src.training.model_videomae_mlp import VideoMAEMLP

device = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "MCG-NJU/videomae-base-finetuned-ssv2"

# 加载 VideoMAE 模型和处理器
processor = VideoMAEImageProcessor.from_pretrained(MODEL_NAME)
video_model = VideoMAEModel.from_pretrained(MODEL_NAME).to(device)
video_model.eval()

# 加载已训练好的MLP模型
mlp_ckpt = torch.load("checkpoints/model_best.pt", map_location=device, weights_only=True)
genre_vocab = mlp_ckpt["genre_vocab"]
idx2genre = {v: k for k, v in genre_vocab.items()}
mlp_model = VideoMAEMLP(input_dim=768, hidden_dim=512, genre_dim=len(genre_vocab)).to(device)
mlp_model.load_state_dict(mlp_ckpt["model_state_dict"])
mlp_model.eval()

def read_video_frames(video_path, start_frame, end_frame, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    indices = np.linspace(start_frame, end_frame - 1, num=num_frames, dtype=int)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()
    return frames

def extract_videomae_embeddings(scene_df: pd.DataFrame, video_path: str) -> pd.DataFrame:
    results = []

    for _, row in tqdm(scene_df.iterrows(), total=len(scene_df)):
        scene_id = row["scene_id"]
        start_frame = int(row["start_frame"])
        end_frame = int(row["end_frame"])

        frames = read_video_frames(video_path, start_frame, end_frame)
        if len(frames) < 8:
            print(f"[WARN] Not enough frames for {scene_id}, skipping.")
            continue

        inputs = processor(frames, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = video_model(**inputs)
            video_vector = outputs.last_hidden_state[:, 0, :].squeeze(0)  # CLS token [768]

            valence, arousal, genre_logits = mlp_model(video_vector.unsqueeze(0))
            genre_probs = torch.sigmoid(genre_logits).squeeze(0)  # 多标签概率

        genre_scores = {idx2genre[i]: float(genre_probs[i]) for i in range(len(genre_vocab))}
        sorted_genres = sorted(genre_scores.items(), key=lambda x: -x[1])
        sorted_genres = [genre for genre in sorted_genres if genre[0] != "rap"]

        if sorted_genres: best_genre = sorted_genres[0][0]
        else: best_genre = "ambient"

        results.append({
            "scene_id": scene_id,
            "valence": float(valence.item()),
            "arousal": float(arousal.item()),
            "best_genre": best_genre,
            "genre_scores": genre_scores,
            "videomae_vector": video_vector.cpu().numpy()
        })

    return pd.DataFrame(results)
