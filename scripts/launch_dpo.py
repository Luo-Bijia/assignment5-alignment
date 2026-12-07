from cs336_alignment.modal_utils_safety import (
    GPU,
    MAX_CONTAINERS,
    RUN_TIMEOUT_SECONDS,
    VOLUME_MOUNTS,
    app,
    image,
    results_volume,
    wandb_secret,
)


@app.function(
    image=image,
    gpu=GPU,
    timeout=RUN_TIMEOUT_SECONDS,
    max_containers=MAX_CONTAINERS,
    volumes=VOLUME_MOUNTS,
    secrets=[wandb_secret],
)
def run_dpo():
    from scripts.train_dpo import DPOConfig, train

    try:
        train(DPOConfig(
            model_path="/mnt/cs336-a5-supplement/models/SFT-Qwen2.5-7B",
            hh_dir="data/hh",
            output_dir="/mnt/cs336-a5-supplement-results/dpo-qwen2.5-7b",
        ))
    finally:
        results_volume.commit()


@app.local_entrypoint()
def main():
    run_dpo.remote()