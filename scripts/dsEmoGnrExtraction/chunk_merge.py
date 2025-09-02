from pathlib import Path
import json

CHUNK_DIR = "chunks"
OUTPUT_PATH = "HarmonySet_Train_VA_Gnr_Extraction.json"

merged_results = []
for chunk_file in sorted(Path(CHUNK_DIR).glob("HarmonySet_Train_VA_Gnr_Extraction_chunk_fixed_*.json")):
    with open(chunk_file, "r", encoding="utf-8") as f:
        merged_results += json.load(f)
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(merged_results, f, ensure_ascii=False, indent=2)
print(f"\n✅ Final output saved to {OUTPUT_PATH}, total {len(merged_results)} items.")