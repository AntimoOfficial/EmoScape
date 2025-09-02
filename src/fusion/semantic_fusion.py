# src/fusion/semantic_fusion.py

"""
语义融合模块
融合 CLIP 与 VideoMAE 语义，输出最终配乐提示。
"""
import pandas as pd
import numpy as np
from numpy.linalg import norm

emotion_va = {
    "happy": (0.75, 0.75),
    "excited": (0.65, 0.85),
    "elated": (0.45, 0.75),
    "surprise": (0.45, 0.65),
    "tense": (0.25, 0.5),
    "angry": (-0.5, 0.5),
    "worry": (-0.5, 0.3),
    "sad": (-0.75, -0.75),
    "bored": (-0.5, -0.5),
    "sleepy": (-0.65, -0.25),
    "gloomy": (-0.25, -0.1),
    "serene": (0.0, 0.0),
    "pleased": (0.2, 0.25),
    "calm": (-0.5, 0.0),
    "relaxed": (-0.4, 0.5),
    "contented": (0.5, 0.6),
}

def arousal_to_bpm_tanh(arousal, midpoint=165, scale=130, slope=2.0):
    bpm = midpoint + scale * np.tanh(slope * arousal)
    return bpm

def normalize_va(v):
    # 把 [0, 1] 范围映射到 [-1, 1]
    return 2.0 * v - 1.0

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (norm(a) * norm(b) + 1e-6)

def find_closest_emotion(val, aro):
    target = (val, aro)
    return max(emotion_va.items(), key=lambda kv: cosine_similarity(target, kv[1]))[0]

def fuse_semantics(scene_df: pd.DataFrame, clip_df: pd.DataFrame, videomae_df: pd.DataFrame,
                   weight_clip: float = 1.0, weight_videomae: float = 2.0) -> pd.DataFrame:
    assert len(clip_df) == len(videomae_df), "Scene counts do not match!"
    fused_rows = []

    for clip_row, vm_row in zip(clip_df.to_dict("records"), videomae_df.to_dict("records")):
        scene_id = clip_row["scene_id"]
        assert scene_id == vm_row["scene_id"], f"Scene ID mismatch: {scene_id}"

        # 🎯 Valence/Arousal 融合（clip: [-1,1], vm: [0,1] → [-1,1]）
        valence_clip = clip_row.get("valence", 0)
        valence_vm = normalize_va(vm_row.get("valence", 0.5))
        arousal_clip = clip_row.get("arousal", 0)
        arousal_vm = normalize_va(vm_row.get("arousal", 0.5))

        valence = (valence_clip * weight_clip + valence_vm * weight_videomae) / (weight_clip + weight_videomae)
        arousal = (arousal_clip * weight_clip + arousal_vm * weight_videomae) / (weight_clip + weight_videomae)
        best_emo = find_closest_emotion(valence, arousal)

        # 🎵 风格融合
        gnr_scores = {}
        for key in clip_row["genre_scores"]:
            clip_val = clip_row["genre_scores"].get(key, 0)
            vm_val = vm_row["genre_scores"].get(key, 0)
            fused = clip_val * weight_clip + vm_val * weight_videomae
            gnr_scores[key] = fused

        best_gnr = max(gnr_scores.items(), key=lambda x: x[1])[0]

        scene = scene_df[scene_df['scene_id'] == scene_id].iloc[0]
        bpm = int(arousal_to_bpm_tanh(arousal))

        fused_rows.append({
            "scene_id": scene_id,
            "start_time": scene['start_time'],
            "end_time": scene['end_time'],
            "start_frame": scene['start_frame'],
            "end_frame": scene['end_frame'],
            "video_path": scene['video_path'],
            "audio_path": scene['audio_path'],
            "fused_emotion": best_emo,
            "fused_genre": best_gnr,
            "fused_genre_scores": gnr_scores,
            "valence": round(valence, 4),
            "arousal": round(arousal, 4),
            "bpm": bpm,
            "mode_prompt": "minor" if valence < 0 else "major"
        })

    return pd.DataFrame(fused_rows)
