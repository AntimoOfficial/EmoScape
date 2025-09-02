import json

# 要修复的标签
bad_labels = {"as", "v", "of the music"}

# 文件路径
input_path = "HarmonySet_Train_VA_Gnr_Extraction.json"
output_path = "HarmonySet_Train_VA_Gnr_Extraction.json"

with open(input_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

fixed = 0
for entry in data:
    if "best_genre" in entry:
        original = entry["best_genre"]
        cleaned = [g for g in original if g.lower() not in bad_labels]
        if len(cleaned) != len(original):
            entry["best_genre"] = cleaned
            fixed += 1

print(f"已清除非法标签，共修复 {fixed} 条记录。")

with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
