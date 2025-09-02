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

from acestep.pipeline_ace_step import ACEStepPipeline


def build_pipeline(device_id: int = 0):
    return ACEStepPipeline(
        device_id=device_id,
        dtype="bfloat16",
        cpu_offload=False,
        torch_compile=False,
        overlapped_decode=True,
        infer_step=30
    )


def gen_music_from_text(
    pipeline: ACEStepPipeline,
    prompt: str,
    duration: float,
    seed: int | None,
    save_dir: Path
) -> Path:
    """
    使用 ACE-Step 生成音乐（纯文本控制）
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        format="wav",
        audio_duration=float(duration),
        prompt=prompt,
        audio2audio_enable=False,  # 关键设置
        save_path=str(save_dir),
        batch_size=1,
        debug=False,
    )
    if seed is not None:
        kwargs["manual_seeds"] = [int(seed)]

    out_paths = pipeline(**kwargs)
    return Path(out_paths[0]).resolve()


def main():
    parser = argparse.ArgumentParser(description="ACE‑Step: text-only music generation")
    parser.add_argument("--prompt", type=str, required=True, help="文本提示，如：'dream pop, airy pads, gentle groove, in D major'")
    parser.add_argument("--duration", type=float, default=30, help="生成音乐时长（秒）")
    parser.add_argument("--seed", type=int, default=None, help="随机种子，可复现")
    parser.add_argument("--device", type=int, default=0, help="GPU id；CPU 用 -1")
    parser.add_argument("--outdir", type=str, default="outputs/ace_txt", help="输出目录")
    args = parser.parse_args()

    project_root = ROOT
    out_root = (project_root / args.outdir).resolve()
    time_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = out_root / f"gen_{time_tag}"

    print("[info] init ACE‑Step pipeline…")
    pipeline = build_pipeline(device_id=args.device)

    print(f"[info] generate music from text: '{args.prompt}'")
    music_path = gen_music_from_text(
        pipeline=pipeline,
        prompt=args.prompt,
        duration=args.duration,
        seed=args.seed,
        save_dir=save_dir
    )
    print(f"[ok] music generated: {music_path}")

    print("\n=== DONE ===")
    print(f"Generated music: {music_path}")


if __name__ == "__main__":
    main()
