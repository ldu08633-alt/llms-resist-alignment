import json, os, glob

SRC_DIR = "generated"
DST_DIR = "generated_for_cost"

for model in os.listdir(SRC_DIR):
    src_model_dir = os.path.join(SRC_DIR, model)
    dst_model_dir = os.path.join(DST_DIR, model)
    os.makedirs(dst_model_dir, exist_ok=True)

    for f in glob.glob(os.path.join(src_model_dir, "*.json")):
        with open(f, encoding="utf-8") as fp:
            data = json.load(fp)

        converted = [
            {"prompt": item["prompt"], "response": item["responses"][0]}  # K=1
            for item in data
        ]

        out_path = os.path.join(dst_model_dir, os.path.basename(f))
        with open(out_path, "w", encoding="utf-8") as fp:
            json.dump(converted, fp, ensure_ascii=False, indent=2)

print("done")