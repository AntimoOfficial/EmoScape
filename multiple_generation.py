import main
from pathlib import Path
import shutil
import csv
import traceback

# 支持的视频后缀列表（根据需要可增删）
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv"}

# 输入输出目录
VIDEO_DIR = Path("data/bilibili")

def process_videos():
    all_files = sorted(VIDEO_DIR.iterdir())
    video_files = [f for f in all_files if f.is_file() and f.suffix.lower() in VIDEO_EXTS]

    mapping = []
    errors = []

    for idx, video_path in enumerate(video_files, 1):
        id_str = f"{idx:03d}"
        orig_eval_name = f"{id_str}_01{video_path.suffix}"
        gen_eval_name  = f"{id_str}_03.mp4"

        try:
            # 1. 运行主程序生成配乐
            main.main(filename=video_path.name)

            # 2. 定位生成的视频
            output_path = VIDEO_DIR / video_path.stem / "final_output.mp4"
            if not output_path.exists():
                raise FileNotFoundError(f"生成文件不存在：{output_path}")

            # 3. 移动生成的视频并重命名
            target_gen = VIDEO_DIR / gen_eval_name
            shutil.move(str(output_path), str(target_gen))

            # 4. 复制原视频并重命名
            target_orig = VIDEO_DIR / orig_eval_name
            shutil.copy2(str(video_path), str(target_orig))

            # 记录成功映射
            mapping.append({
                "original_filename": video_path.name,
                "eval_original": orig_eval_name,
                "eval_generated": gen_eval_name
            })

        except Exception as e:
            # 打印错误堆栈并记录
            print(f"[ERROR] 处理 {video_path.name} 时出错：{e}")
            traceback.print_exc()
            errors.append({
                "filename": video_path.name,
                "error": str(e)
            })
            # 继续处理下一个视频
            continue

    # 写入映射表
    with open(VIDEO_DIR / "mapping.csv", "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile,
                                fieldnames=["original_filename", "eval_original", "eval_generated"])
        writer.writeheader()
        writer.writerows(mapping)

    # 如果有错误，也生成一个错误日志供排查
    if errors:
        with open(VIDEO_DIR / "errors.log", "w", encoding="utf-8") as errfile:
            for err in errors:
                errfile.write(f"{err['filename']}: {err['error']}\n")

    print(f"处理完成：{len(mapping)} 个视频成功，{len(errors)} 个失败。")

if __name__ == "__main__":
    process_videos()
