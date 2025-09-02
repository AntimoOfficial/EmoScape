# scripts/clip_semantics.py
# just for test

import torch
torch.cuda.empty_cache()
torch.cuda.ipc_collect()

import pandas as pd
from src.video.clip_semantic import clip_extract_semantics

if __name__ == "__main__":
    input_csv = "./data/bilibili/sample/scene_info.csv"
    df = pd.read_csv(input_csv)

    semantic_df = clip_extract_semantics(df)
    semantic_df.to_pickle("./data/scene_semantics.pkl")    # 保存带向量的DataFrame
    semantic_df[["scene_id", "top_caption"]].to_csv("./data/scene_semantics.csv", index=False)

    print("[DONE] Scene semantics saved to ./data/scene_semantics.pkl")
