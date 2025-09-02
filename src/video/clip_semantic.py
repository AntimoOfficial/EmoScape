# src/video/clip_semantic.py

import torch
# -*- coding: utf-8 -*-
"""
CLIP 语义提取模块
输入场景帧，输出情绪与风格语义。
"""
import torch
import clip
from PIL import Image
import pandas as pd
import numpy as np
from tqdm import tqdm

# 情绪类 prompts（基于 Russell 模型）
PROMPTS_EMO = [
    "happy", "excited", "elated", "surprise", "tense", "angry", "worried", "sad",
    "bored", "sleepy", "calm", "relaxed", "contented", "pleased", "serene", "gloomy"
]

# 风格类 prompts（可扩展）
PROMPTS_GNR = [
    "cinematic", "classical music", "orchestral", "baroque", "romantic era", 
    "lo-fi beats", "chillhop", "ambient", "atmospheric synth", "soundscape",
    "electronic dance", "house", "trance", "techno", "acid house", 
    "synth pop", "synthwave", "dream pop", "uplifting pop", "soft pop", 
    "acoustic guitar", "indie folk", "americana", "singer-songwriter", 
    "jazz", "funk", "soul", "r&b", "hip hop", # "rap", # ban rap
    "female vocal rap", "trap beats", "world music", "latin groove",
    "bossa nova", "saxophone jazz", "retro 80s", "piano ballad", "romantic instrumental"
]


def clip_extract_semantics(df: pd.DataFrame, device="cuda" if torch.cuda.is_available() else "cpu") -> pd.DataFrame:
    model, preprocess = clip.load("ViT-B/32", device=device)
    
    # tokenize prompts
    emo_tokens = clip.tokenize(PROMPTS_EMO).to(device)
    gnr_tokens = clip.tokenize(PROMPTS_GNR).to(device)
    emo_features = model.encode_text(emo_tokens).float()
    gnr_features = model.encode_text(gnr_tokens).float()

    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        image_path = row["keyframe_path"]
        scene_id = row["scene_id"]

        try:
            image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
            image_features = model.encode_image(image).float()

            # 情绪匹配
            emo_sim = (image_features @ emo_features.T).squeeze(0)
            emo_probs = emo_sim.softmax(dim=0).detach().cpu().numpy()
            best_emo = PROMPTS_EMO[np.argmax(emo_probs)]
            emo_scores = {PROMPTS_EMO[i]: float(emo_probs[i]) for i in range(len(PROMPTS_EMO))}

            # 风格匹配
            gnr_sim = (image_features @ gnr_features.T).squeeze(0)
            gnr_probs = gnr_sim.softmax(dim=0).detach().cpu().numpy()
            best_gnr = PROMPTS_GNR[np.argmax(gnr_probs)]
            gnr_scores = {PROMPTS_GNR[i]: float(gnr_probs[i]) for i in range(len(PROMPTS_GNR))}

            results.append({
                "scene_id": scene_id,
                "keyframe_path": image_path,
                "best_emotion": best_emo,
                "best_genre": best_gnr,
                "emotion_scores": emo_scores,
                "genre_scores": gnr_scores,
                "clip_vector": image_features.squeeze(0).detach().cpu().numpy()
            })

        except Exception as e:
            print(f"[WARN] Failed to process scene {scene_id}: {e}")

    return pd.DataFrame(results)
