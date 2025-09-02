# scripts/ace/ace_call_vocals.py
# -*- coding: utf-8 -*-

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

# ---- 让脚本能从项目根目录导入（无论从哪里运行）----
ROOT = Path(__file__).resolve().parents[2]  # .../EmoScape/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 你可以选择直接使用已写好的 wrapper；为最大稳定性，这里直接实例化官方 Pipeline
from acestep.pipeline_ace_step import ACEStepPipeline
from ffmpy import FFmpeg


def ensure_wav_pcm16k2(src_path: Path, workdir: Path) -> Path:
    """
    把任意格式音频转换为 44.1kHz / 2ch / PCM16 的 wav。
    之所以这样做：torchaudio 的 soundfile backend 不支持 m4a 等封装，
    同时某些“伪wav”编码也会触发 “Format not recognised”。
    """
    workdir.mkdir(parents=True, exist_ok=True)
    dst = workdir / f"{src_path.stem}_44100k2_pcm16.wav"
    # -y 覆盖；-vn 去视频；-ac 2 双声道；-ar 44100 采样率；-c:a pcm_s16le 保证是原生 PCM16
    ff = FFmpeg(
        inputs={str(src_path): None},
        outputs={str(dst): "-y -vn -ac 2 -ar 44100 -c:a pcm_s16le"}
    )
    ff.run()
    return dst


def mix_two_audios(
    music_path: Path,
    vocal_path: Path,
    out_path: Path,
    music_gain_db: float = 3.0,
    vocal_gain_db: float = 0.0,
    target_duration: float | int | None = None,
):
    """
    用 ffmpeg 把生成音乐与原人声混合，严格限制输出时长。
    - 先在滤镜里把两路音频都裁到 target_duration
    - 只对“短的那路”做有限时长 padding（apad=pad_dur=...）
    - amix 用 longest（因为两路已被裁切/补齐到同一时长）
    - 再加 -t 与 -shortest 双保险，防止任何时间戳异常导致的越界写出
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 若未显式给，默认用“生成音乐”的时长（最合理的参照）
    # 但为了稳妥，直接用外部传进来的 target_duration（main里用 --duration 传）
    if target_duration is None:
        raise ValueError("mix_two_audios() 需要提供 target_duration 以避免越界写出。")

    T = float(target_duration)

    # 注意：不要在 amix 之后再接 apad（会无限延长）
    # 这里对两路做：
    #   - 音量
    #   - （对人声）apad=pad_dur=T 以补齐到 T
    #   - 两路都 atrim 到 0..T 并重置时间戳（asetpts）
    #   - 最后 amix=longest（两路现在等长）
    filter_complex = (
        f"[0:a]volume={music_gain_db}dB,atrim=0:{T},asetpts=N/SR/TB[a0];"
        f"[1:a]volume={vocal_gain_db}dB,apad=pad_dur={T},atrim=0:{T},asetpts=N/SR/TB[a1];"
        f"[a0][a1]amix=inputs=2:duration=longest:dropout_transition=0[out]"
    )

    ff = FFmpeg(
        inputs={str(music_path): None, str(vocal_path): None},
        outputs={
            str(out_path):
            # -t T 与 -shortest 双保险；-ar/-c:a 统一规格
            f"-y -filter_complex {filter_complex} -map [out] -c:a pcm_s16le -ar 44100 -t {T} -shortest"
        }
    )
    ff.run()


def build_pipeline(device_id: int = 0):
    # 与你项目中的默认配置基本一致；如显存紧张，可改 dtype="float32" 或 device_id=-1
    return ACEStepPipeline(
        device_id=device_id,
        dtype="bfloat16",
        cpu_offload=False,
        torch_compile=False,
        overlapped_decode=True,
        infer_step=60
    )


def gen_with_vocals(
    pipeline: ACEStepPipeline,
    prompt: str,
    duration: float,
    ref_audio_wav: Path,
    strength: float,
    seed: int | None,
    save_dir: Path
) -> Path:
    """
    通过 audio2audio 路径把参考人声注入。
    关键参数：audio2audio_enable / ref_audio_input / ref_audio_strength
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    kwargs = dict(
        format="wav",
        audio_duration=float(duration),
        prompt=prompt,
        # —— 这三个是“稳定喂参考音频”的关键开关 ——
        audio2audio_enable=True,
        ref_audio_input=str(ref_audio_wav),
        ref_audio_strength=float(strength),
        # 其余保持默认更稳妥
        save_path=str(save_dir),
        batch_size=1,
        debug=False,
    )
    if seed is not None:
        kwargs["manual_seeds"] = [int(seed)]

    out_paths = pipeline(**kwargs)
    # pipeline 返回一个列表，取第一条
    return Path(out_paths[0]).resolve()


def main():
    parser = argparse.ArgumentParser(description="ACE‑Step: text+vocal guided music generation (stable ffmpeg path)")
    parser.add_argument("--vocal_ref", type=str, required=True, help="参考人声文件路径（任意常见格式）")
    parser.add_argument("--prompt", type=str, required=True, help="文本提示，如：'dream pop, airy pads, gentle groove, in D major'")
    parser.add_argument("--duration", type=float, default=30, help="生成时长（秒）")
    parser.add_argument("--strength", type=float, default=0.6, help="参考人声影响强度 [0,1]")
    parser.add_argument("--seed", type=int, default=None, help="随机种子，可复现")
    parser.add_argument("--device", type=int, default=0, help="GPU id；CPU 用 -1")
    parser.add_argument("--music_gain_db", type=float, default=3.0, help="混音时生成音乐的增益(dB)")
    parser.add_argument("--vocal_gain_db", type=float, default=0.0, help="混音时参考人声的增益(dB)")
    parser.add_argument("--outdir", type=str, default="outputs/ace", help="输出目录")
    args = parser.parse_args()

    project_root = ROOT
    out_root = (project_root / args.outdir).resolve()
    tmp_dir = out_root / "tmp_ffmpeg"
    mix_dir = out_root / "mix"

    # 1) 先把参考人声稳稳当当转成可读 WAV
    vocal_src = Path(args.vocal_ref).resolve()
    if not vocal_src.exists():
        raise FileNotFoundError(f"参考人声不存在：{vocal_src}")
    print(f"[info] convert vocals to wav (safe)…  {vocal_src}")
    vocal_wav = ensure_wav_pcm16k2(vocal_src, tmp_dir)

    # 2) 初始化 ACE‑Step
    print("[info] init ACE‑Step pipeline…")
    pipeline = build_pipeline(device_id=args.device)

    # 3) 生成音乐
    time_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = out_root / f"gen_{time_tag}"
    print("[info] generate music with vocal reference…")
    music_path = gen_with_vocals(
        pipeline=pipeline,
        prompt=args.prompt,
        duration=args.duration,
        ref_audio_wav=vocal_wav,
        strength=args.strength,
        seed=args.seed,
        save_dir=save_dir
    )
    print(f"[ok] music generated: {music_path}")

    # 4) 生成完再把“原始人声（已转WAV）与生成音乐”做混音
    mixed_out = mix_dir / f"{music_path.stem}_WITH_VOCALS.wav"
    print("[info] mix vocals with generated music…")
    mix_two_audios(
        music_path=music_path,
        vocal_path=vocal_wav,
        out_path=mixed_out,
        music_gain_db=args.music_gain_db,
        vocal_gain_db=args.vocal_gain_db,
        target_duration=args.duration
    )
    print(f"[ok] mixed output: {mixed_out}")

    # 5) 友好提示
    print("\n=== DONE ===")
    print(f"Generated music: {music_path}")
    print(f"Mixed (music + vocals): {mixed_out}")
    print(f"(temp wav kept at) {vocal_wav}")


if __name__ == "__main__":
    main()
