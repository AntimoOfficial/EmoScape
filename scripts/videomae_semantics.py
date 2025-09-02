# just for test

import os
import pandas as pd
from src.video.videomae_semantic import extract_videomae_embeddings

def main():
    VIDEO_PATH = "data/bilibili/sample.mp4"
    SCENE_CSV = "data/bilibili/sample/scene_info.csv"
    OUTPUT_PKL = "data/bilibili/sample/scene_videomae.pkl"
    OUTPUT_CSV = "data/bilibili/sample/scene_videomae.csv"

    print("[TEST] Loading scene info...")
    scene_df = pd.read_csv(SCENE_CSV)

    print("[TEST] Extracting VideoMAE embeddings...")
    result_df = extract_videomae_embeddings(scene_df, VIDEO_PATH)

    print("[TEST] Saving results...")
    result_df.to_pickle(OUTPUT_PKL)
    result_df.to_csv(OUTPUT_CSV)
    print(f"[DONE] Saved to {OUTPUT_PKL} and {OUTPUT_CSV}")

    print(result_df.head())

if __name__ == "__main__":
    main()
