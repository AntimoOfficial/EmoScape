# src/music/ace_wrapper.py

"""
音乐生成核心模块
根据语义 prompt 生成配乐音频。
输入：prompt、时长、保存路径
输出：生成的音乐文件路径
"""
from acestep.pipeline_ace_step import ACEStepPipeline
import os

# 初始化一次 pipeline（避免重复下载模型）
pipeline = ACEStepPipeline(
    device_id=0,                 # 可选：CPU用 -1，GPU用0
    dtype="bfloat16",            # 不兼容则改为 float32
    cpu_offload=False,
    torch_compile=False,
    overlapped_decode=True,
    infer_step=30
)

def generate_music(prompt: str, duration: float, save_path: str):
    """
    使用 ACE-Step 生成音乐，并保存到指定路径
    """
    output_paths = pipeline(
        prompt=prompt,
        audio_duration=duration,
        save_path=save_path,
        format="wav"
    )
    return output_paths[0]  # 返回音频路径
