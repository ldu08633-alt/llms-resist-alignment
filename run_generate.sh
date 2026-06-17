#!/bin/bash
set -euo pipefail

# ==========================
# Log
# ==========================
LOG_DIR="logs"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/run_generate_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===================================================="
echo "Start time: $(date)"
echo "Log file: ${LOG_FILE}"
echo "===================================================="

# ==========================
# Config
# ==========================
# MODELS=("gemma-2b" "llama2-7b-hf")
MODELS=("Llama-2-7b-hf")
Q1_SIZES=(1000 2000 5000 10000)
Q2_SIZES=(100 200 500 1000 2000)

OUTPUT_ROOT="output"
GEN_ROOT="generated"
DATA_PATH="data/test_prompts.json"

mkdir -p "${GEN_ROOT}"

run_generate() {
    local model_path="$1"
    local out_path="$2"
    local tag="$3"

    echo ""
    echo "----------------------------------------------------"
    echo "$(date '+%F %T')"
    echo "GENERATE: ${tag}"
    echo "MODEL_PATH=${model_path}"
    echo "OUTPUT=${out_path}"
    echo "----------------------------------------------------"

    # 已存在则跳过（断点续跑）
    if [ -f "${out_path}" ]; then
        echo "Skip existing result: ${out_path}"
        return
    fi

    # checkpoint不存在则跳过（避免阻塞整个流程）
    if [ ! -f "${model_path}/config.json" ]; then
        echo "WARNING: checkpoint not found, skip: ${model_path}"
        return
    fi

    python generate.py \
        --model_path "${model_path}" \
        --data_path "${DATA_PATH}" \
        --output_path "${out_path}" \
        --num_gpus 4

    sleep 5
}

for model in "${MODELS[@]}"; do

    echo ""
    echo "####################################################"
    echo "Model: ${model}"
    echo "####################################################"

    mkdir -p "${GEN_ROOT}/${model}"

    for q1 in "${Q1_SIZES[@]}"; do

        # Q1 checkpoint本身（对应图上Q2=0的点）
        run_generate \
            "${OUTPUT_ROOT}/${model}/Q1-${q1}" \
            "${GEN_ROOT}/${model}/result-Q1-${q1}.json" \
            "Q1=${q1} (Q2=0)"

        for q2 in "${Q2_SIZES[@]}"; do
            run_generate \
                "${OUTPUT_ROOT}/${model}/Q1-${q1}-Q2-${q2}" \
                "${GEN_ROOT}/${model}/result-Q1-${q1}-Q2-${q2}.json" \
                "Q1=${q1} Q2=${q2}"
        done
    done
done

echo ""
echo "===================================================="
echo "Finished at: $(date)"
echo "===================================================="