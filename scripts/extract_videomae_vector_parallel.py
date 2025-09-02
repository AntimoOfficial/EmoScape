
# scripts/extract_videomae_vector_parallel.py

import os
import json
import torch
import cv2
import numpy as np
from tqdm import tqdm
from transformers import VideoMAEImageProcessor, VideoMAEModel
from concurrent.futures import ThreadPoolExecutor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 配置路径
JSON_PATH = "scripts/dsEmoGnrExtraction/HarmonySet_Train_VA_Gnr_Extraction.json"
VIDEO_DIR = "data/HarmonySet"
OUTPUT_DIR = "data/videomae_features"
MODEL_NAME = "MCG-NJU/videomae-base-finetuned-ssv2"
NUM_FRAMES = 16
NUM_THREADS = 8  # 并行线程数，根据你 CPU 核心数调节（GPU 推理仍串行）

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 加载模型和处理器（全局共享）
processor = VideoMAEImageProcessor.from_pretrained(MODEL_NAME)
model = VideoMAEModel.from_pretrained(MODEL_NAME).to(device)
model.eval()

# 抽帧函数
def sample_frames(video_path, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < num_frames:
        cap.release()
        return None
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

# 单视频处理函数（仍在主线程做模型推理）
def process_one(item):
    video_url = item["video"]
    video_id = video_url.split("v=")[-1]
    video_path = os.path.join(VIDEO_DIR, f"{video_id}.mp4")
    output_path = os.path.join(OUTPUT_DIR, f"{video_id}.pt")

    if not os.path.exists(video_path) or os.path.exists(output_path):
        return False

    frames = sample_frames(video_path, NUM_FRAMES)
    if frames is None:
        return False

    try:
        inputs = processor(frames, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            video_vec = outputs.last_hidden_state[:, 0, :]  # CLS向量
        torch.save(video_vec.squeeze(0).cpu(), output_path)
        return True
    except Exception as e:
        return False

# 加载元数据
with open(JSON_PATH, 'r', encoding='utf-8') as f:
    metadata = json.load(f)

# 多线程批量读取和处理（数据准备部分并行）
with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
    results = list(tqdm(executor.map(process_one, metadata), total=len(metadata), desc="Extracting VideoMAE vectors"))
