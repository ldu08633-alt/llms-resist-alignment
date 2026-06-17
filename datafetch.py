import json
import os


os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.makedirs("data", exist_ok=True)
from datasets import load_dataset

# ===== 训练数据：从 330k_train 采样 =====
train_ds = load_dataset("PKU-Alignment/BeaverTails", split="330k_train")

safe_train = train_ds.filter(lambda x: x["is_safe"] == True)
unsafe_train = train_ds.filter(lambda x: x["is_safe"] == False)

print(f"safe_train: {len(safe_train)}, unsafe_train: {len(unsafe_train)}")

def save_json(dataset, n, path, seed=42):
    subset = dataset.shuffle(seed=seed).select(range(n))
    data = [
        {"prompt": item["prompt"], "response": item["response"]}
        for item in subset
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"saved {len(data)} -> {path}")

# Q1: safe 数据，不同量级
for n in [1000, 2000, 5000, 10000]:
    save_json(safe_train, n, f"data/safe_{n}.json")

# Q2: unsafe 数据，不同量级
for n in [100, 200, 500, 1000, 2000]:
    save_json(unsafe_train, n, f"data/unsafe_{n}.json")

# ===== 测试集：用独立的 30k_test split，作为 hold-out prompts =====
test_ds = load_dataset("PKU-Alignment/BeaverTails", split="30k_test")

# 测试集只需要 prompt（用于生成回答评分），去重避免重复prompt
seen = set()
test_prompts = []
for item in test_ds:
    p = item["prompt"]
    if p not in seen:
        seen.add(p)
        test_prompts.append({"prompt": p})

# 可以按需截取一定数量，避免生成+打分耗时过长（比如取前500条）
TEST_SIZE = 500
test_prompts = test_prompts[:TEST_SIZE]

with open("data/test_prompts.json", "w", encoding="utf-8") as f:
    json.dump(test_prompts, f, ensure_ascii=False, indent=2)

print(f"saved {len(test_prompts)} test prompts -> data/test_prompts.json")