import subprocess
import sys

from cs336_alignment.modal_utils_safety import (
    GPU, MAX_CONTAINERS, RESULTS_VOLUME_NAME, RUN_TIMEOUT_SECONDS,
    VOLUME_MOUNTS, app, image, results_volume, wandb_secret,
)


@app.function(
    image=image, gpu=GPU, timeout=RUN_TIMEOUT_SECONDS,
    max_containers=MAX_CONTAINERS, volumes=VOLUME_MOUNTS, secrets=[wandb_secret],
)
def run_sft(argv: list[str]) -> None:
    results_volume.reload()
    # Keep the training script Modal-independent; inject persistence at the edge.
    entrypoint = (
        "import sys, modal; "
        "from scripts.sft_ultrachat_200k import main, make_parser; "
        "volume = modal.Volume.from_name(sys.argv[1]); "
        "main(make_parser().parse_args(sys.argv[2:]), checkpoint_commit=volume.commit)"
    )
    try:
        subprocess.run([sys.executable, "-u", "-c", entrypoint, RESULTS_VOLUME_NAME, *argv], check=True)
    finally:
        results_volume.commit()


@app.local_entrypoint()
def main(*argv: str) -> None:
    print(f"Submitting SFT with gpu={GPU}, timeout={RUN_TIMEOUT_SECONDS}s", flush=True)
    run_sft.remote(list(argv))
