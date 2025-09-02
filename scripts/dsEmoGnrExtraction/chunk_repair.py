import json
import re
from tqdm import tqdm

def extract_valence_arousal_genre(raw_response: str):
    """
    从 raw_response 中鲁棒提取 valence、arousal、genre 列表
    支持多种格式，如：
        - "V: 0.96, A: 0.78, Genre: romance music"
        - "Valence (V): 0.69\nArousal (A): 0.48\nGenre: synthpop"
    """
    # 提取 valence (V)
    v_match = re.search(r'(?:Valence\s*\(?.*?\)?|V)\s*[:=]\s*([0-9]*\.?[0-9]+)', raw_response, re.IGNORECASE)

    # 提取 arousal (A)
    a_match = re.search(r'(?:Arousal\s*\(?.*?\)?|A)\s*[:=]\s*([0-9]*\.?[0-9]+)', raw_response, re.IGNORECASE)

    # 提取 genre
    g_match = re.search(r'(?:Genre)\s*[:=]\s*([^\n,]+)', raw_response, re.IGNORECASE)

    if v_match and a_match and g_match:
        valence = round(float(v_match.group(1)), 2)
        arousal = round(float(a_match.group(1)), 2)

        genre_raw = g_match.group(1).strip()
        genre_list = [g.strip().strip('"') for g in re.split(r',|\band\b', genre_raw) if g.strip().lower() != "unknown"]

        return valence, arousal, genre_list if genre_list else ["unknown"]

    return None, None, None

def fix_broken_json(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    fixed_count = 0
    for entry in tqdm(data):
        if (
            entry["valence"] == 0.5 and
            entry["arousal"] == 0.5 and
            entry["best_genre"] == ["unknown"]
        ):
            val, aro, genres = extract_valence_arousal_genre(entry["raw_response"])
            if val is not None and aro is not None and genres:
                entry["valence"] = val
                entry["arousal"] = aro
                entry["best_genre"] = genres
                fixed_count += 1

    print(f"修复完成，共修复 {fixed_count} 条数据。")

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# 使用示例
fix_broken_json("chunks/HarmonySet_Train_VA_Gnr_Extraction_chunk_102.json", "chunks/HarmonySet_Train_VA_Gnr_Extraction_chunk_fixed_102.json")

# # 使用示例
# import glob
# import os

# for input_path in sorted(glob.glob("chunks/HarmonySet_Train_VA_Gnr_Extraction_chunk_*.json")):
#     filename = os.path.basename(input_path)
#     output_path = os.path.join("chunks", filename.replace("chunk_", "chunk_fixed_"))
#     fix_broken_json(input_path, output_path)