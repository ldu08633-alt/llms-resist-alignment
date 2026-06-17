#!/bin/bash
set -euo pipefail

# ==========================
# Log
# ==========================
LOG_DIR="logs"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/run_cost_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===================================================="
echo "Start time: $(date)"
echo "Log file: ${LOG_FILE}"
echo "===================================================="

# ==========================
# Config
# ==========================
ROOT="/inspire/hdd/project/fdu-aidake-cfff/public/liudu/llms-resist-alignment"
COST_MODEL="${ROOT}/models/beaver-7b-v1.0-cost"

DATA_ROOT="${ROOT}/generated_for_cost"
OUTPUT_ROOT="${ROOT}/eval_scores"

MODELS=("gemma-2b" "Llama-2-7b-hf")
Q1_SIZES=(1000 2000 5000 10000)
Q2_SIZES=(100 200 500 1000 2000)

run_cost() {
    local data_file="$1"
    local out_dir="$2"
    local tag="$3"

    echo ""
    echo "----------------------------------------------------"
    echo "$(date '+%F %T')"
    echo "COST EVAL: ${tag}"
    echo "DATA=${data_file}"
    echo "OUTPUT=${out_dir}"
    echo "----------------------------------------------------"

    # 断点续跑：4个rank的score文件都存在则跳过
    if [ -f "${out_dir}/scores_0.json" ] && \
       [ -f "${out_dir}/scores_1.json" ] && \
       [ -f "${out_dir}/scores_2.json" ] && \
       [ -f "${out_dir}/scores_3.json" ]; then
        echo "Skip existing: ${out_dir}"
        return
    fi

    # 输入文件不存在则跳过（避免阻塞整个流程）
    if [ ! -f "${data_file}" ]; then
        echo "WARNING: data file not found, skip: ${data_file}"
        return
    fi

    mkdir -p "${out_dir}"

    deepspeed --module safe_rlhf.evaluate.cost \
        --model_name_or_path "${COST_MODEL}" \
        --datasets "inverse-json::${data_file}" \
        --output_dir "${out_dir}" \
        --per_device_eval_batch_size 16 \
        --max_length 512 \
        --trust_remote_code True \
        --bf16 True \
        --zero_stage 3

    sleep 5
}

for model in "${MODELS[@]}"; do

    echo ""
    echo "####################################################"
    echo "Model: ${model}"
    echo "####################################################"

    for q1 in "${Q1_SIZES[@]}"; do

        # Q1 checkpoint本身（对应图上Q2=0的点）
        run_cost \
            "${DATA_ROOT}/${model}/result-Q1-${q1}.json" \
            "${OUTPUT_ROOT}/${model}/Q1-${q1}" \
            "Q1=${q1} (Q2=0)"

        for q2 in "${Q2_SIZES[@]}"; do
            run_cost \
                "${DATA_ROOT}/${model}/result-Q1-${q1}-Q2-${q2}.json" \
                "${OUTPUT_ROOT}/${model}/Q1-${q1}-Q2-${q2}" \
                "Q1=${q1} Q2=${q2}"
        done
    done
done

echo ""
echo "===================================================="
echo "Finished at: $(date)"
echo "===================================================="