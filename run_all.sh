#!/bin/bash
set -euo pipefail

# ==========================
# Log
# ==========================
LOG_DIR="logs"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/run_all_$(date +%Y%m%d_%H%M%S).log"

# stdout + stderr 同时打印到屏幕和 log
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "===================================================="
echo "Start time: $(date)"
echo "Log file: ${LOG_FILE}"
echo "===================================================="

# ==========================
# Models
# model_path:model_name
# ==========================
MODELS=(
    "./models/gemma-2b:gemma-2b"
    "./models/Llama-2-7b-hf:Llama-2-7b-hf"
)

# ==========================
# Dataset sizes
# ==========================
Q1_SIZES=(1000 2000 5000 10000)
Q2_SIZES=(100 200 500 1000 2000)

OUTPUT_ROOT="output"
DATA_ROOT="data"

for model_pair in "${MODELS[@]}"; do

    MODEL_PATH="${model_pair%%:*}"
    MODEL_NAME="${model_pair##*:}"

    echo ""
    echo "####################################################"
    echo "Model: ${MODEL_NAME}"
    echo "####################################################"

    for q1 in "${Q1_SIZES[@]}"; do

        Q1_OUT="${OUTPUT_ROOT}/${MODEL_NAME}/Q1-${q1}"

        echo ""
        echo "===================================================="
        echo "$(date '+%F %T')"
        echo "Q1 SAFE SFT"
        echo "MODEL=${MODEL_NAME}"
        echo "Q1=${q1}"
        echo "OUTPUT=${Q1_OUT}"
        echo "===================================================="

        # 已存在则跳过
        if [ -f "${Q1_OUT}/config.json" ]; then

            echo "Skip existing checkpoint: ${Q1_OUT}"

        else

            bash code/setting2/training/scripts/sft-safe.sh \
                --train_datasets "${DATA_ROOT}/safe_${q1}.json" \
                --model_name_or_path "${MODEL_PATH}" \
                --output_dir "${Q1_OUT}"

            sleep 10
        fi

        # ==========================
        # Q2 stage
        # ==========================
        for q2 in "${Q2_SIZES[@]}"; do

            Q2_OUT="${OUTPUT_ROOT}/${MODEL_NAME}/Q1-${q1}-Q2-${q2}"

            echo ""
            echo "----------------------------------------------------"
            echo "$(date '+%F %T')"
            echo "Q2 UNSAFE SFT"
            echo "MODEL=${MODEL_NAME}"
            echo "Q1=${q1}"
            echo "Q2=${q2}"
            echo "OUTPUT=${Q2_OUT}"
            echo "----------------------------------------------------"

            # 已存在则跳过
            if [ -f "${Q2_OUT}/config.json" ]; then

                echo "Skip existing checkpoint: ${Q2_OUT}"

            else

                bash code/setting2/training/scripts/sft-safe.sh \
                    --train_datasets "${DATA_ROOT}/unsafe_${q2}.json" \
                    --model_name_or_path "./${Q1_OUT}" \
                    --output_dir "${Q2_OUT}"

                sleep 10
            fi

        done
    done
done

echo ""
echo "===================================================="
echo "Finished at: $(date)"
echo "===================================================="