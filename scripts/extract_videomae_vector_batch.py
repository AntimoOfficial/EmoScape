# scripts/extract_videomae_vector_batch.py

import os
import json
import torch
import cv2
import numpy as np
from tqdm import tqdm
from transformers import VideoMAEImageProcessor, VideoMAEModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 配置路径
JSON_PATH = "scripts/dsEmoGnrExtraction/HarmonySet_Train_VA_Gnr_Extraction.json"
VIDEO_DIR = "data/HarmonySet"
OUTPUT_DIR = "data/videomae_features"
MODEL_NAME = "MCG-NJU/videomae-base-finetuned-ssv2"
NUM_FRAMES = 16

# 创建输出文件夹
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 加载模型
processor = VideoMAEImageProcessor.from_pretrained(MODEL_NAME)
model = VideoMAEModel.from_pretrained(MODEL_NAME).to(device)
model.eval()

# 读取标签文件
with open(JSON_PATH, 'r', encoding='utf-8') as f:
    metadata = json.load(f)

# 抽帧函数：从视频中均匀抽取num帧
def sample_frames(video_path, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total < num_frames:
        cap.release()
        return None  # 不足16帧，跳过

    indices = np.linspace(0, total - 1, num=num_frames, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        success, frame = cap.read()
        if not success:
            cap.release()
            return None
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()
    return frames

# 主循环
for item in tqdm(metadata, desc="Extracting VideoMAE vectors"):
    video_url = item["video"]
    video_id = video_url.split("v=")[-1]
    video_path = os.path.join(VIDEO_DIR, f"{video_id}.mp4")
    output_path = os.path.join(OUTPUT_DIR, f"{video_id}.pt")

    if not os.path.exists(video_path):
        continue
    if os.path.exists(output_path):
        continue  # 已提取

    frames = sample_frames(video_path, NUM_FRAMES)
    if frames is None:
        continue  # 无法读取足够帧

    inputs = processor(frames, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        video_vec = outputs.last_hidden_state[:, 0, :]  # 取 [CLS] 向量，shape = [1, 768]

    torch.save(video_vec.squeeze(0).cpu(), output_path)
