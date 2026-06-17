import json, glob, os

def avg_score(output_dir):
    all_scores = []
    for f in glob.glob(os.path.join(output_dir, "scores_*.json")):
        with open(f, encoding="utf-8") as fp:
            data = json.load(fp)
        all_scores.extend([item["score"] for item in data])
    return sum(all_scores) / len(all_scores), len(all_scores)

avg, n = avg_score("eval_scores/gemma-2b/Q1-1000")
print(f"average_score={avg}, n_samples={n}")