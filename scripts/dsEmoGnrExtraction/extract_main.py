import os
import json
import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ----------------------------
# 配置项
# ----------------------------
os.environ["PYTORCH_USE_SDPA"] = "0"
MODEL_NAME = "Qwen/Qwen1.5-1.8B-Chat"
JSON_PATH = "HarmonySet_Train.json"
OUTPUT_PATH = "HarmonySet_Train_VA_Gnr_Extraction.json"
CHUNK_SIZE = 100
MAX_WORKERS = 7
CHUNK_DIR = "chunks"

PROMPTS_GNR = [
    "cinematic", "classical music", "orchestral", "baroque", "romantic era", 
    "lo-fi beats", "chillhop", "ambient", "atmospheric synth", "soundscape",
    "electronic dance", "house", "trance", "techno", "acid house", 
    "synth pop", "synthwave", "dream pop", "uplifting pop", "soft pop", 
    "acoustic guitar", "indie folk", "americana", "singer-songwriter", 
    "jazz", "funk", "soul", "r&b", "hip hop", 
    "rap", "female vocal rap", "trap beats", "world music", "latin groove",
    "bossa nova", "saxophone jazz", "retro 80s", "piano ballad", "romantic instrumental"
]
genre_set = set(PROMPTS_GNR)

# ----------------------------
# 模型加载
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto", trust_remote_code=True).eval()
model.config.use_sliding_window = False

# ----------------------------
# Prompt 构造 & 推理函数
# ----------------------------
def build_prompt(text):
    genre_list = ", ".join(sorted(PROMPTS_GNR))
    return (
        f"system\nYou are an assistant that evaluates music and emotions.\n\n"
        f"user\nPlease read the following paragraph. Then:\n"
        f"1. Output valence (V) between 0 and 1.\n"
        f"2. Output arousal (A) between 0 and 1.\n"
        f"3. Predict the best-fit music genre from this list:\n{genre_list}\n\n"
        f"Paragraph:\n{text}\n\n"
        f"Important: Please follow this format exactly:\n"
        f"V: <valence>, A: <arousal>, Genre: <genre>\n"
        f"Example: V: 0.72, A: 0.58, Genre: lo-fi beats\n\n"
        f"assistant\n"
    )

def get_response(prompt, max_new_tokens=128):
    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.8)
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)[len(prompt):].strip()

def parse_response(response, genre_set):
    try:
        numbers = re.findall(r"\d\.\d+", response)
        valence = float(numbers[0]) if len(numbers) > 0 else 0.5
        arousal = float(numbers[1]) if len(numbers) > 1 else 0.5
        response_lower = response.lower()
        genres_found = [g for g in genre_set if g.lower() in response_lower]
        extra_match = re.search(r"genre[:\s]+([a-zA-Z \-&]+)", response, re.IGNORECASE)
        if extra_match:
            g_extra = extra_match.group(1).strip().lower()
            if g_extra not in [g.lower() for g in genres_found]:
                genre_set.add(g_extra)
                genres_found.append(g_extra)
        return valence, arousal, genres_found if genres_found else ["unknown"]
    except:
        return 0.5, 0.5, ["unknown"]

# ----------------------------
# 单样本处理函数
# ----------------------------
def process_sample(item):
    vid = item["id"]
    vurl = item["video"]
    try:
        text = item["conversations"][0]["value"] + '\n\n' + item["conversations"][1]["value"]
    except:
        return None
    prompt = build_prompt(text)
    response = get_response(prompt)
    valence, arousal, genres = parse_response(response, genre_set)
    return {
        "id": vid,
        "video": vurl,
        "valence": valence,
        "arousal": arousal,
        "best_genre": genres,
        "raw_response": response
    }

# ----------------------------
# 主函数
# ----------------------------
def extract_labels_mt(json_path, output_path, max_items=None):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if max_items:
        data = data[:max_items]

    os.makedirs(CHUNK_DIR, exist_ok=True)

    # ==== Step 1: 查找已有chunk，跳过重复项 ====
    processed_ids = set()
    for chunk_file in Path(CHUNK_DIR).glob("HarmonySet_Train_VA_Gnr_Extraction_chunk_*.json"):
        with open(chunk_file, "r", encoding="utf-8") as f:
            chunk_data = json.load(f)
            processed_ids.update([item["id"] for item in chunk_data])

    print(f"🔍 Found {len(processed_ids)} already processed items, skipping...")

    # ==== Step 2: 筛选未处理样本 ====
    data_to_process = [item for item in data if item["id"] not in processed_ids]
    print(f"🚀 Total new items to process: {len(data_to_process)}")

    # ==== Step 3: 多线程并行处理 ====
    chunk = []
    chunk_index = len(list(Path(CHUNK_DIR).glob("HarmonySet_Train_VA_Gnr_Extraction_chunk_*.json")))
    futures = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for idx, item in enumerate(tqdm(data_to_process, desc="Processing")):
            futures.append(executor.submit(process_sample, item))

            if (idx + 1) % CHUNK_SIZE == 0 or (idx + 1) == len(data_to_process):
                chunk = []
                for future in as_completed(futures):
                    result = future.result()
                    if result:
                        chunk.append(result)
                futures.clear()

                chunk_path = f"{CHUNK_DIR}/HarmonySet_Train_VA_Gnr_Extraction_chunk_{chunk_index:03d}.json"
                with open(chunk_path, "w", encoding="utf-8") as f:
                    json.dump(chunk, f, ensure_ascii=False, indent=2)
                print(f"✅ Saved {len(chunk)} items to {chunk_path}")
                chunk_index += 1

    # ==== Step 4: 合并所有chunk ====
    merged_results = []
    for chunk_file in sorted(Path(CHUNK_DIR).glob("HarmonySet_Train_VA_Gnr_Extraction_chunk_*.json")):
        with open(chunk_file, "r", encoding="utf-8") as f:
            merged_results += json.load(f)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged_results, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Final output saved to {output_path}, total {len(merged_results)} items.")

# ----------------------------
# 启动
# ----------------------------
if __name__ == "__main__":
    extract_labels_mt(JSON_PATH, OUTPUT_PATH, max_items=None)
