# scripts/extract_scenes.py

import os
"""
视频场景分割与关键帧提取模块
输入视频，输出场景列表及关键帧。
"""
import cv2
import pandas as pd
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector

class SceneSegment:
    def __init__(self, start, end):
        self.start = start  # FrameTimecode
        self.end = end      # FrameTimecode
        self.duration = end.get_seconds() - start.get_seconds()

    def merge_with(self, other):
        new_start = min(self.start, other.start)
        new_end = max(self.end, other.end)
        return SceneSegment(new_start, new_end)

    def __repr__(self):
        return f"Scene({self.start.get_seconds():.2f}-{self.end.get_seconds():.2f}s)"

def merge_short_scenes(scene_list, min_duration_sec=10.0):
    segments = [SceneSegment(start, end) for start, end in scene_list]

    while True:
        merged = False
        for i in range(len(segments)):
            if segments[i].duration >= min_duration_sec:
                continue

            # 尝试与前一个或后一个合并（优先更短的）
            can_merge_prev = i > 0
            can_merge_next = i < len(segments) - 1

            prev_duration = segments[i - 1].duration if can_merge_prev else float('inf')
            next_duration = segments[i + 1].duration if can_merge_next else float('inf')

            if can_merge_prev and (prev_duration <= next_duration or not can_merge_next):
                new_seg = segments[i - 1].merge_with(segments[i])
                segments[i - 1] = new_seg
                segments.pop(i)
                merged = True
                break
            elif can_merge_next:
                new_seg = segments[i].merge_with(segments[i + 1])
                segments[i] = new_seg
                segments.pop(i + 1)
                merged = True
                break

        if not merged:
            break

    return [(seg.start, seg.end) for seg in segments]


def extract_scenes(video_path, scenes_dir, keyframes_dir,
                   split_keyframe=True, split_video=False, split_audio=False):
    if split_video or split_audio: os.makedirs(scenes_dir, exist_ok=True)
    if split_keyframe: os.makedirs(keyframes_dir, exist_ok=True)

    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=20.0, min_scene_len=10))
    video_manager.set_downscale_factor(1)
    video_manager.start()
    scene_manager.detect_scenes(frame_source=video_manager)

    scene_list = scene_manager.get_scene_list()
    print(f"[INFO] Detected {len(scene_list)} scenes before merging.")

    # 合并过短的场景
    merged_list = merge_short_scenes(scene_list, min_duration_sec=8)
    print(f"[INFO] {len(merged_list)} scenes after merging.")

    # 如果没有检测到任何场景，默认整段视频为一个场景
    if len(merged_list) == 0:
        print("[WARN] No scenes detected, using entire video as a single scene.")
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps
        start_time = 0.0
        end_time = duration
        start_frame = 0
        end_frame = total_frames
        from scenedetect import FrameTimecode
        merged_list = [(FrameTimecode(start_frame, fps), FrameTimecode(end_frame, fps))]
        cap.release()



    cap = cv2.VideoCapture(video_path)
    scene_info = []

    for idx, (start, end) in enumerate(merged_list):
        scene_id = f"scene_{idx:03d}"
        start_frame = start.get_frames()
        end_frame = end.get_frames()
        start_time = start.get_seconds()
        end_time = end.get_seconds()
        duration = end_frame - start_frame
        mid_frame = start_frame + duration // 2

        scene_video_path = os.path.join(scenes_dir, f"{scene_id}.mp4") if split_video else None
        scene_audio_path = os.path.join(scenes_dir, f"{scene_id}.wav") if split_audio else None
        keyframe_path = os.path.join(keyframes_dir, f"{scene_id}.jpg")

        # 抽取关键帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
        ret, frame = cap.read()
        if ret:
            if split_keyframe: cv2.imwrite(keyframe_path, frame)
        else:
            print(f"[WARN] Failed to extract keyframe for {scene_id}")
            keyframe_path = None

        # 分割视频
        if split_video:
            cmd = (
                f"ffmpeg -y -loglevel error -i {video_path} "
                f"-ss {start_time:.2f} -to {end_time:.2f} "
                f"-preset ultrafast -c:v libx264 -c:a aac "
                f"{scene_video_path}"
            )
            os.system(cmd)
        
        # 分割音频
        if split_audio:
            cmd_a = (
                f"ffmpeg -y -loglevel error -i {video_path} "
                f"-ss {start_time:.2f} -to {end_time:.2f} "
                f"-vn -ac 2 -ar 44100 -c:a pcm_s16le "
                f"{scene_audio_path}"
            )
            os.system(cmd_a)

        scene_info.append({
            "scene_id": scene_id,
            "start_time": start_time,
            "end_time": end_time,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "key_frame": mid_frame,
            "video_path": scene_video_path,
            "audio_path": scene_audio_path,   # ← 新增
            "keyframe_path": keyframe_path
        })

    cap.release()
    video_manager.release()
    print("[DONE] Scene extraction complete.")

    return pd.DataFrame(scene_info)