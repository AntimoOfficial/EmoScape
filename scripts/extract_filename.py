import os
import argparse

def list_files(folder_path):
    """
    列出指定文件夹下的所有文件名（不包括子文件夹中的文件）。
    """
    try:
        for entry in os.listdir(folder_path):
            full_path = os.path.join(folder_path, entry)
            if os.path.isfile(full_path):
                print(entry)
    except FileNotFoundError:
        print(f"错误：找不到文件夹 {folder_path}")
    except PermissionError:
        print(f"错误：没有权限访问文件夹 {folder_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="列出指定文件夹下所有文件的文件名")
    parser.add_argument("folder", help="要扫描的文件夹路径")
    args = parser.parse_args()

    list_files(args.folder)
