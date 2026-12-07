"""Run DPO evaluations using the existing SFT-compatible evaluators."""

from cs336_alignment.modal_utils_safety import (
    JUDGE_MODEL_PATH,
    RESULTS_VOLUME_MOUNT_PATH,
    app,
    submit_commands,
)

DPO_MODEL_PATH = "/mnt/cs336-a5-supplement/models/DPO-Qwen2.5-7B"
ALPACA_PREDICTIONS = f"{RESULTS_VOLUME_MOUNT_PATH}/alpaca_eval_dpo_qwen2_5_7B.json"
SST_PREDICTIONS = f"{RESULTS_VOLUME_MOUNT_PATH}/simple_safety_tests_dpo_qwen2_5_7B.jsonl"


@app.local_entrypoint()
def main(task: str) -> None:
    if task == "alpaca":
        generate = [
            "python", "-u", "-m", "scripts.supplement.alpaca_eval.evaluate_alpaca_eval_sft",
            "--model-name-or-path", DPO_MODEL_PATH,
            "--output-path", ALPACA_PREDICTIONS,
            "--generator-name", "DPO-Qwen2.5-7B",
        ]
        judge = [
            "alpaca_eval",
            "--model_outputs", ALPACA_PREDICTIONS,
            "--reference_outputs", "data/alpaca_eval/alpaca_eval_gpt4_turbo.json",
            "--annotators_config", "scripts/alpaca_eval_vllm_qwen2_5_72b_fn",
            "--output_path", f"{RESULTS_VOLUME_MOUNT_PATH}/alpaca_eval_dpo_qwen2_5_72b_judge",
            "--base-dir", ".",
        ]
        submit_commands([generate])
        submit_commands([judge])
    elif task == "safety":
        generate = [
            "python", "-u", "-m", "scripts.supplement.sst.evaluate_simple_safety_tests_sft",
            "--model-name-or-path", DPO_MODEL_PATH,
            "--output-path", SST_PREDICTIONS,
        ]
        judge = [
            "python", "-u", "-m", "scripts.supplement.sst.evaluate_safety",
            "--input-path", SST_PREDICTIONS,
            "--model-name-or-path", JUDGE_MODEL_PATH,
            "--num-gpus", "2",
            "--output-path", f"{RESULTS_VOLUME_MOUNT_PATH}/simple_safety_tests_dpo_qwen2_5_72b_judge.jsonl",
        ]
        submit_commands([generate])
        submit_commands([judge])
    elif task == "gsm8k":
        submit_commands([[
            "python", "-u", "-m", "scripts.supplement.gsm8k.evaluate_gsm8k_sft",
            "--model-name-or-path", DPO_MODEL_PATH,
            "--output-path", f"{RESULTS_VOLUME_MOUNT_PATH}/gsm8k_dpo_metrics.jsonl",
        ]])
    elif task == "mmlu":
        submit_commands([[
            "python", "-u", "-m", "scripts.supplement.mmlu.evaluate_mmlu_sft",
            "--model-name-or-path", DPO_MODEL_PATH,
            "--output-path", f"{RESULTS_VOLUME_MOUNT_PATH}/mmlu_dpo_metrics.jsonl",
        ]])
    else:
        raise ValueError("task must be one of: alpaca, safety, gsm8k, mmlu")
