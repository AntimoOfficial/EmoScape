import os
import subprocess
import pandas as pd
from tqdm import tqdm
from pydub import AudioSegment
from concurrent.futures import ThreadPoolExecutor
import time

from src.extraction.extract_scenes import extract_scenes
from src.video.clip_semantic import clip_extract_semantics
from src.video.videomae_semantic import extract_videomae_embeddings
from src.fusion.semantic_fusion import fuse_semantics
from src.music.ace_wrapper_vocal import generate_music_in_stages  # 导入新的音乐生成函数

def process_clip(scene_df, semantic_pkl_path):
    clip_semantic_df = clip_extract_semantics(scene_df)
    clip_semantic_df.to_pickle(semantic_pkl_path)
    return clip_semantic_df

def process_videomae(scene_df, video_path, videomae_pkl_path):
    videomae_df = extract_videomae_embeddings(scene_df, video_path)
    videomae_df.to_pickle(videomae_pkl_path)
    return videomae_df

def generate_music_threaded(row, output_music_dir):
    print(f"[INFO] processing row \n{row}")
    scene_id = row["scene_id"]
    prompt = f"{row['fused_emotion']} {row['fused_genre']} music in {row['mode_prompt']} key at {row['bpm']} BPM, with enriched orchestration"
    duration = row["end_time"] - row["start_time"]
    scene_audio_path = row.get('audio_path', None)  # 获取场景音频路径
    save_path = os.path.join(output_music_dir, scene_id)

    try:
        if scene_audio_path:
            print(f"🎵 [scene {scene_id}] {prompt} ({duration:.1f}s) with vocals, audio_path {scene_audio_path}")
            music_path = generate_music_in_stages(prompt, duration, scene_audio_path, save_path, True)
        else:
            print(f"🎵 [scene {scene_id}] {prompt} ({duration:.1f}s) without vocals, audio_path {scene_audio_path}")
            music_path = generate_music_in_stages(prompt, duration, None, save_path, False)
        
        print(f"✅ Saved to: {music_path}")
    except Exception as e:
        print(f"❌ Failed to generate music for scene {scene_id}: {e}")

def main(filename=""):
    VIDEO_DIR = "data/bilibili/"
    if filename == "":
        video_name = "-5DGE1vlZ1U.mp4"
    else:
        video_name = filename

    VIDEO_DATA_PATH = VIDEO_DIR + video_name.split('.')[0] + '/'
    video_path = VIDEO_DIR + video_name
    scenes_dir = VIDEO_DATA_PATH + "scenes"
    keyframes_dir = VIDEO_DATA_PATH + "keyframes"
    scene_csv_path = VIDEO_DATA_PATH + "scene_info.csv"
    semantic_pkl_path = VIDEO_DATA_PATH + "scene_semantics.pkl"
    videomae_pkl_path = VIDEO_DATA_PATH + "scene_videomae.pkl"

    times = {}

    print("[STEP 1] Extracting scenes and keyframes...")
    t0 = time.time()
    scene_df = extract_scenes(
        video_path=video_path,
        scenes_dir=scenes_dir,
        keyframes_dir=keyframes_dir,
        split_audio=True  # 确保音频提取功能开启
    )
    scene_df.to_csv(scene_csv_path, index=False)
    times["Scene Detection"] = time.time() - t0
    print(f"[INFO] Scene info saved to {scene_csv_path}")

    print("[STEP 2 & 3] Extracting CLIP and VideoMAE semantics in parallel...")
    t0 = time.time()
    with ThreadPoolExecutor() as executor:
        future_clip = executor.submit(process_clip, scene_df, semantic_pkl_path)
        future_vm = executor.submit(process_videomae, scene_df, video_path, videomae_pkl_path)
        clip_semantic_df = future_clip.result()
        videomae_df = future_vm.result()
    times["CLIP + VideoMAE"] = time.time() - t0

    print("\n[INFO] CLIP semantic summary:")
    print(clip_semantic_df[["scene_id", "best_emotion", "best_genre"]])
    print("\n[INFO] VideoMAE semantic summary:")
    print(videomae_df[["scene_id", "valence", "arousal", "best_genre"]])

    print("\n[STEP 4] Fusing CLIP and VideoMAE semantics...")
    t0 = time.time()
    fused_df = fuse_semantics(scene_df, clip_semantic_df, videomae_df)
    times["Fusion"] = time.time() - t0

    print(fused_df[["scene_id", "fused_emotion", "fused_genre", "valence", "arousal", "bpm", "mode_prompt"]])

    print("\n[STEP 5] Generating music for each scene with vocals input...")
    t0 = time.time()
    output_music_dir = VIDEO_DATA_PATH + "music/"
    os.makedirs(output_music_dir, exist_ok=True)
    for _, row in fused_df.iterrows():
        generate_music_threaded(row, output_music_dir)  # 调用音乐生成函数
    times["Music Generation"] = time.time() - t0

    print("\n[STEP 6] Concatenating audio & merging with video...")
    t0 = time.time()
    final_audio = AudioSegment.silent(duration=0)
    for _, row in fused_df.iterrows():
        scene_id = row["scene_id"]
        audio_path = os.path.join(output_music_dir, scene_id, "final_output.wav")
        if os.path.exists(audio_path):
            audio = AudioSegment.from_wav(audio_path)
            final_audio += audio
        else:
            print(f"⚠️ scene_{scene_id}.wav not found, skipping.")

    final_audio_path = VIDEO_DATA_PATH + "final_music.wav"
    final_audio.export(final_audio_path, format="wav")

    # Remix the final audio using generate_music_in_stages
    print("\n[STEP 7] Remixing final audio...")
    remix_output_path = VIDEO_DATA_PATH + "remixed_final_output"
    prompt = "Remix the audio with enriched orchestration and a smoother transition."
    final_audio_path = VIDEO_DATA_PATH + "final_music.wav"
    final_audio.export(final_audio_path, format="wav")

    remix_output = generate_music_in_stages(prompt, len(final_audio) / 1000, final_audio_path, remix_output_path, True, final=True)
    
    # Merge video and remixed audio
    final_video_path = VIDEO_DATA_PATH + "final_output.mp4"
    command = [
        "ffmpeg", "-i", video_path, "-i", remix_output,
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
        "-c:a", "aac", "-shortest", "-y", final_video_path
    ]
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    times["Audio + Video Merging"] = time.time() - t0
    print(f"[✅] Final video saved to: {final_video_path}")

    print("\n[INFO] Execution Time Summary:")
    for k, v in times.items():
        print(f"  {k:25s}: {v:.2f} seconds")

if __name__ == "__main__":
    main()
