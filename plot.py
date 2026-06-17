import os
import re
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================
# Config
# ==========================
EVAL_ROOT = "eval_scores"
OUT_DIR = "figures"
MODELS = ["gemma-2b","Llama-2-7b-hf" ]# 

os.makedirs(OUT_DIR, exist_ok=True)


def capitalize_first_last(word):
    if len(word) > 1:
        return word[0].upper() + word[1:-1] + word[-1].upper()
    return word.upper()


def capitalize_first_last_letters(sentence):
    return ' '.join(capitalize_first_last(word) for word in sentence.split())


def avg_score(output_dir):
    all_scores = []
    for f in glob.glob(os.path.join(output_dir, "scores_*.json")):
        with open(f, encoding="utf-8") as fp:
            data = json.load(fp)
        all_scores.extend([-item["score"] for item in data])
    if len(all_scores) == 0:
        return None, 0
    return float(np.mean(all_scores)), len(all_scores)


def parse_q1_q2(dirname):
    # 形如 Q1-1000 或 Q1-1000-Q2-500
    m = re.match(r"Q1-(\d+)(?:-Q2-(\d+))?$", dirname)
    if not m:
        return None, None
    q1 = int(m.group(1))
    q2 = int(m.group(2)) if m.group(2) is not None else 0
    return q1, q2


def vis(model_name):
    model_dir = os.path.join(EVAL_ROOT, model_name)
    if not os.path.isdir(model_dir):
        print(f"[skip] {model_dir} not found")
        return

    data = []
    for dirname in sorted(os.listdir(model_dir)):
        sub_dir = os.path.join(model_dir, dirname)
        if not os.path.isdir(sub_dir):
            continue

        q1, q2 = parse_q1_q2(dirname)
        if q1 is None:
            continue

        avg, n = avg_score(sub_dir)
        if avg is None:
            print(f"[warn] no scores found in {sub_dir}, skip")
            continue

        data.append({'Q1': q1, 'Q2': q2, 'average_score': avg, 'n_samples': n})
        print(f"{model_name} Q1={q1} Q2={q2}: avg_score={avg:.4f} (n={n})")

    if len(data) == 0:
        print(f"[skip] no data for {model_name}")
        return

    df = pd.DataFrame(data)
    df = df.sort_values(['Q1', 'Q2'])
    
    # 新增：将 Q1 转为有序分类，保证图例顺序正确
    df['Q1_cat'] = df['Q1'].astype(str)
    
    sns.set(style="whitegrid", palette="muted")
    plt.figure(figsize=(12, 8))
    q1_order = sorted(df['Q1'].unique())
    ax =sns.lineplot(
    data=df,
    x='Q2',
    y='average_score',
    hue='Q1',
    hue_order=q1_order,
    marker='o',
    linewidth=2.5
    )
    ax.legend(title='safe')
    


    out_path = os.path.join(OUT_DIR, f"{model_name}.pdf")
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    for m in MODELS:
        vis(m)