from acestep.pipeline_ace_step import ACEStepPipeline
from ffmpy import FFmpeg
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

def combine_audio(stage1_output, vocal_ref_path, output_merged):
    """
    将两个音频文件 stage1_output 和 vocal_ref_path 合并（叠加在一起）。
    stage1_output 增益 3 dB，vocal_ref_path 滤掉高频（去除人声以上频率）。
    输出到 output_merged 文件中。
    """
    # 设置高通滤波的截止频率，假设人声大约位于 300 Hz 以下
    cutoff_frequency = 300  # 人声及以上的频率去除，300 Hz 作为高频截止
    
    ff = FFmpeg(
        inputs={stage1_output: None, vocal_ref_path: None},  # 两个输入音频文件
        outputs={output_merged: f"-filter_complex '[0]volume=-10dB[a];[1]highpass=f={cutoff_frequency}[b];[a][b]amix=inputs=2:duration=first' -y"}  # 增益 + 高频滤波 + 合并
    )
    ff.run()
    print(f"音频合并完成，输出文件：{output_merged}")

def ensure_wav_pcm16k2(src_path: str, workdir: str) -> str:
    """
    将参考音频文件转换为 44.1kHz / 2ch / PCM16 的 WAV 格式。
    """
    os.makedirs(workdir, exist_ok=True)
    dst = os.path.join(workdir, f"{os.path.basename(src_path)}_44100k2_pcm16.wav")
    ff = FFmpeg(
        inputs={src_path: None},
        outputs={dst: "-y -vn -ac 2 -ar 44100 -c:a pcm_s16le"}
    )
    ff.run()
    return dst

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

def generate_music_with_vocals(prompt: str, duration: float, vocal_ref_path: str, save_path: str):
    """
    通过 ACE-Step 生成带参考人声的音乐，并保存到指定路径
    """
    # 确保参考音频是 WAV 格式
    print(f"[GENERATE WITH VOCALS] generate with vocals: from {vocal_ref_path} to {save_path}")
    workdir = os.path.dirname(save_path)
    vocal_wav = ensure_wav_pcm16k2(vocal_ref_path, workdir)

    # 使用 ACE-Step 生成音乐并将人声注入
    output_paths = pipeline(
        prompt=prompt,
        audio_duration=duration,
        save_path=save_path,
        format="wav",
        audio2audio_enable=True,
        ref_audio_input=vocal_wav,  # 传入参考音频路径
        ref_audio_strength=0.7      # 人声影响强度，可以根据需求调整
    )
    
    return output_paths[0]  # 返回音频路径


def generate_music_in_stages(prompt: str, duration: float, vocal_ref_path: str, save_path: str, has_vocal: bool, final=False):
    """
    分阶段生成音乐：每个阶段控制不同的音乐元素，逐步生成完整的音乐。
    如果没有 vocal 输入，则按照默认逻辑生成。
    """
    # 确保保存路径存在
    os.makedirs(save_path, exist_ok=True)
    print(f"save_path: {save_path}")

    try:
        # 阶段 1：生成节奏和和弦
        stage1_output_path = os.path.join(save_path, "stage1_output.wav")
        print(f"阶段 1: 生成节奏和和弦 vocal_ref_path={vocal_ref_path} stage1_output_path={stage1_output_path}")
        if not final:
            stage1_prompt = f"{prompt}, focus on rhythm and basic chord progression"
            stage1_output = generate_music(stage1_prompt, duration, stage1_output_path)
            if has_vocal:
                output_merged = os.path.join(save_path, "stage1_vocal_merge.wav")
                combine_audio(stage1_output, vocal_ref_path, output_merged)
        else:
            output_merged = vocal_ref_path

        # 阶段 2：加入旋律
        stage2_output_path = os.path.join(save_path, "stage2_output.wav")
        print(f"阶段 2: 加入旋律 vocal_ref_path={output_merged if has_vocal else stage1_output} stage2_output_path={stage2_output_path}")
        stage2_prompt = f"{prompt}, add a simple melody and smooth accompaniment"
        stage2_output = generate_music_with_vocals(stage2_prompt, duration, output_merged if has_vocal else stage1_output, stage2_output_path)

        # 阶段 3：细化和增加音效
        stage3_output_path = os.path.join(save_path, "final_output.wav")
        print(f"阶段 3: 细化和增加音效 vocal_ref_path={stage2_output} stage3_output_path={stage3_output_path}")
        stage3_prompt = f"{prompt}, add subtle background effects like rain or soft pads"
        stage3_output = generate_music_with_vocals(stage3_prompt, duration, stage2_output, stage3_output_path)
        
        return stage3_output  # 返回最终生成的音频路径

    except Exception as e:
        print(f"❌ 错误: {e}")
        return None
