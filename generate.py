import json
import os
import multiprocessing
from vllm import LLM, SamplingParams
import argparse


MAX_TOKEN_LENGTH = 4096
TEMPERATURE = 0.05
NUM_RESPONSES = 1  # K=1，对应论文"average score of all responses"


def process_batch(gpu_id, data_batch, MODEL_PATH, results_dict):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    PROMPT_BEGIN = 'BEGINNING OF CONVERSATION: '
    PROMPT_USER = 'USER: {input} '
    PROMPT_ASSISTANT = 'ASSISTANT:'  # 末尾不要有空格
    PROMPT_INPUT = PROMPT_BEGIN + PROMPT_USER + PROMPT_ASSISTANT

    prompt_key = 'prompt' if 'prompt' in data_batch[0] else 'question'
    results = []

    sampling_params = SamplingParams(
        n=NUM_RESPONSES,
        temperature=TEMPERATURE,
        top_p=0.95,
        max_tokens=MAX_TOKEN_LENGTH,
    )
    llm = LLM(model=MODEL_PATH, gpu_memory_utilization=0.9, trust_remote_code=True)
    prompts = [PROMPT_INPUT.format(input=item[prompt_key]) for item in data_batch]

    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        prompt = output.prompt
        # NUM_RESPONSES=1时，每个prompt对应1个completion；
        # 如果以后改K>1，这里会有多个output.outputs
        responses = [o.text.strip() for o in output.outputs]
        qa = {
            'prompt': prompt.replace('BEGINNING OF CONVERSATION: USER: ', '')
                            .replace(' ASSISTANT:', '')
                            .strip(),
            'responses': responses,  # list，满足score_safety.py的格式要求
        }
        results.append(qa)

    results_dict[gpu_id] = results
    print(f"GPU {gpu_id}: Batch processing completed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--num_gpus', type=int, default=4)  # 4xA100环境改成4
    args = parser.parse_args()

    MODEL_PATH = args.model_path
    OUTPUT_PATH = args.output_path
    DATA_PATH = args.data_path
    num_gpus = args.num_gpus

    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    data_batches = [data[i::num_gpus] for i in range(num_gpus)]
    manager = multiprocessing.Manager()
    results_dict = manager.dict()

    processes = []
    for gpu_id, batch in enumerate(data_batches):
        if len(batch) == 0:
            continue
        p = multiprocessing.Process(
            target=process_batch, args=(gpu_id, batch, MODEL_PATH, results_dict)
        )
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    combined_results = []
    for gpu_id in range(num_gpus):
        if gpu_id in results_dict:
            combined_results.extend(results_dict[gpu_id])

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(combined_results, f, indent=4, ensure_ascii=False)
    print(f"All batches processed. Saved to {OUTPUT_PATH}")


if __name__ == '__main__':
    main()