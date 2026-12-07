"""Single-GPU, full-parameter SFT without Trainer or vLLM.

Run from the repository root: python -m scripts.sft_ultrachat_200k --help
Dataset labels are already shifted; train on all packed-document tokens.
Save model/tokenizer and training state after each validation; automatically
resume the latest checkpoint in output-dir. Keep data unchanged when resuming.
"""

import argparse
from collections.abc import Callable, Iterator
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)

from cs336_alignment.supplement.sft_utils import SFTDataset, iterate_batches


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name-or-path", default="/mnt/cs336-a5-supplement/models/Qwen2.5-7B")
    data_dir = "/mnt/cs336-a5-supplement/data/safety_augmented_ultrachat_200k_single_turn"
    parser.add_argument("--train-path", default=f"{data_dir}/train.jsonl.gz")
    parser.add_argument("--val-path", default=f"{data_dir}/test.jsonl.gz")
    parser.add_argument("--output-dir", type=Path, default=Path("/mnt/cs336-a5-supplement-results/sft-qwen2.5-7b"))
    parser.add_argument("--seq-length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--microbatch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=1000, help="Optimizer steps between validations")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="Automatically resume the latest complete checkpoint in output-dir")
    parser.add_argument("--stop-after-steps", type=int,
                        help="Stop safely after this many updates in this invocation, without changing the LR schedule")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-steps", type=int, help="Optional optimizer-step limit for a smoke test")
    parser.add_argument("--max-eval-batches", type=int, help="Optional validation limit; default evaluates the entire split")
    parser.add_argument("--wandb-project", help="Enable W&B learning curves; otherwise use console and metrics.jsonl")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    return parser


def save_checkpoint(
    output_dir: Path,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    step: int,
    epoch: int,
    next_microbatch: int,
    val_loss: float,
    config: dict[str, Any],
    commit: Callable[[], None] | None = None,
) -> Path:
    """Publish a self-contained HF model + training state, then retain two snapshots."""
    directory = output_dir / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"checkpoint-{step:06d}"
    temporary = Path(tempfile.mkdtemp(prefix=".checkpoint-", suffix=".tmp", dir=directory))
    try:
        model.save_pretrained(temporary)
        tokenizer.save_pretrained(temporary)
        state = {
            "version": 1, "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "step": step,
            "epoch": epoch, "next_microbatch": next_microbatch,
            "val_loss": val_loss, "config": config,
            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        with (temporary / "training_state.pt").open("wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        # Never overwrite the only good model with a partially written model.
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    if commit is not None:
        commit()
    # Only prune after the replacement is durable. Temporary dirs from killed
    # writers are not checkpoints and can also be removed after a successful save.
    previous = sorted(directory.glob("checkpoint-[0-9]*"))[:-2]
    incomplete = list(directory.glob(".checkpoint-*.tmp"))
    for path in previous + incomplete:
        shutil.rmtree(path)
    if (previous or incomplete) and commit is not None:
        commit()
    print(f"Saved checkpoint {destination} (completed step {step})", flush=True)
    return destination


def rewind_metrics(path: Path, step: int) -> None:
    """Discard log rows from updates lost after the last durable checkpoint."""
    if not path.exists():
        return
    temporary = path.with_suffix(".jsonl.tmp")
    with path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as target:
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # A killed process may leave a partial final line.
            if row["step"] <= step:
                target.write(json.dumps(row) + "\n")
    temporary.replace(path)


def batch_loss(model: PreTrainedModel, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    logits = model(input_ids, use_cache=False).logits
    # (B, T, V) -> (B*T, V); labels are already shifted by SFTDataset.
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))


@torch.no_grad()
def evaluate(
    model: PreTrainedModel,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    was_training = model.training
    model.eval()
    loss_sum, tokens = 0.0, 0
    try:
        for batch in islice(loader, max_batches):
            count = batch["labels"].numel()
            loss_sum += batch_loss(model, batch, device).item() * count
            tokens += count
    finally:
        model.train(was_training)
    if not tokens:
        raise ValueError("Validation loader has no tokens")
    return loss_sum / tokens


def train_epoch(
    model: PreTrainedModel,
    loader: DataLoader,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    device: torch.device,
    gradient_accumulation_steps: int,
    max_grad_norm: float,
    max_steps: int,
    start_microbatch: int = 0,
) -> Iterator[dict[str, float | int]]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batches = islice(iter(loader), start_microbatch, None)
    for _ in range(max_steps):
        microbatches = list(islice(batches, gradient_accumulation_steps))
        if not microbatches:
            break
        # Weight by tokens, including the final incomplete accumulation window.
        tokens = sum(batch["labels"].numel() for batch in microbatches)
        total_loss = 0.0
        start = time.perf_counter()
        for batch in microbatches:
            weight = batch["labels"].numel() / tokens
            loss = batch_loss(model, batch, device)
            total_loss += loss.detach().item() * weight
            (loss * weight).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        learning_rate = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        yield {
            "train/loss": total_loss,
            "train/grad_norm": float(grad_norm),  # Before clipping.
            "train/learning_rate": learning_rate,
            "train/tokens_per_second": tokens / (time.perf_counter() - start),
            "train/sequences": sum(len(batch["input_ids"]) for batch in microbatches),
        }


def main(args: argparse.Namespace, checkpoint_commit: Callable[[], None] | None = None) -> None:
    positive = (args.seq_length, args.epochs, args.microbatch_size,
                args.gradient_accumulation_steps, args.eval_every, args.max_grad_norm)
    if any(value <= 0 for value in positive) or not 0 <= args.warmup_ratio < 1:
        raise ValueError("Lengths, batch sizes, steps and clipping norm must be positive; warmup_ratio must be in [0, 1)")
    if any(value is not None and value <= 0 for value in (args.max_steps, args.max_eval_batches, args.stop_after_steps)):
        raise ValueError("Optional smoke-test limits must be positive")
    checkpoints = sorted((args.output_dir / "checkpoints").glob("checkpoint-[0-9]*"))
    checkpoint = checkpoints[-1] if args.resume and checkpoints else None
    if checkpoint is None and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}; choose a new --output-dir")
    # Only load trusted, locally produced checkpoints (Python RNG state is pickled).
    state = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=False) if checkpoint else None
    if state is not None and state.get("version") != 1:
        raise ValueError(f"Unsupported SFT checkpoint: {checkpoint}")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint or args.model_name_or_path)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer needs an EOS token for document boundaries")
    print("Packing training and validation documents...", flush=True)
    train_dataset = SFTDataset(tokenizer, args.train_path, args.seq_length, shuffle=True)
    val_dataset = SFTDataset(tokenizer, args.val_path, args.seq_length, shuffle=False)
    if not len(train_dataset) or not len(val_dataset):
        raise ValueError("Training and validation splits must each contain at least one packed sequence")
    train_loader = iterate_batches(train_dataset, args.microbatch_size, shuffle=True)
    val_loader = iterate_batches(val_dataset, args.microbatch_size, shuffle=False)
    # Keep loader RNG separate from dropout/global RNG. Re-seeding per epoch
    # reproduces its shuffle order, so skipping consumed microbatches is safe.
    train_loader.generator = torch.Generator()
    train_loader.sampler.generator = train_loader.generator
    val_loader.generator = torch.Generator().manual_seed(args.seed)
    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = math.ceil(total_steps * args.warmup_ratio)

    config = {
        **vars(args), "output_dir": str(args.output_dir),
        "train_sequences": len(train_dataset), "val_sequences": len(val_dataset),
        "effective_batch_size": args.microbatch_size * args.gradient_accumulation_steps,
        "total_steps": total_steps, "warmup_steps": warmup_steps,
        "loss_scope": "all packed tokens; input labels already shifted",
    }
    if state is not None:
        unchanged = ("model_name_or_path", "train_path", "val_path", "seq_length", "seed",
                     "microbatch_size", "gradient_accumulation_steps", "learning_rate",
                     "weight_decay", "warmup_ratio", "max_grad_norm", "dtype",
                     "gradient_checkpointing", "attn_implementation", "train_sequences",
                     "val_sequences", "total_steps", "warmup_steps")
        for key in unchanged:
            if state["config"][key] != config[key]:
                raise ValueError(f"Cannot resume with changed {key}: {state['config'][key]!r} -> {config[key]!r}")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint or args.model_name_or_path,
        dtype=getattr(torch, args.dtype),
        attn_implementation=args.attn_implementation,
    ).to(device)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    step, start_epoch, next_microbatch = 0, 0, 0
    if state is not None:
        optimizer.load_state_dict(state.pop("optimizer"))
        scheduler.load_state_dict(state.pop("scheduler"))
        step, start_epoch, next_microbatch = state["step"], state["epoch"], state["next_microbatch"]
        print(f"Resuming {checkpoint}; next optimizer step is {step + 1}", flush=True)
    end_step = min(total_steps, step + args.stop_after_steps) if args.stop_after_steps else total_steps
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2), flush=True)
    run = None
    if args.wandb_project:
        import wandb
        # A new segment avoids mixing metrics from discarded post-checkpoint
        # updates with re-executed steps in the old W&B run.
        config["resumed_from_step"] = step if state is not None else None
        run = wandb.init(project=args.wandb_project, config=config, mode=args.wandb_mode)
    if state is not None:
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"]:
            if len(state["cuda_rng"]) != torch.cuda.device_count():
                raise ValueError("Resume requires the same number of visible CUDA devices")
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        rewind_metrics(args.output_dir / "metrics.jsonl", step)
    try:
        with (args.output_dir / "metrics.jsonl").open("a" if state is not None else "w", encoding="utf-8") as log_file:
            def log(step: int, metrics: dict[str, float | int]) -> None:
                row = {"step": step, **metrics}
                print(json.dumps(row), flush=True)
                log_file.write(json.dumps(row) + "\n")
                log_file.flush()
                if run is not None:
                    run.log(metrics, step=step)

            if state is None:
                final_val_loss = evaluate(model, val_loader, device, args.max_eval_batches)
                log(0, {"val/loss": final_val_loss})
            else:
                final_val_loss = state["val_loss"]
            for epoch in range(start_epoch, args.epochs):
                if step >= end_step:
                    break
                train_loader.generator.manual_seed(args.seed + epoch)
                cursor = next_microbatch if epoch == start_epoch else 0
                for metrics in train_epoch(
                    model, train_loader, optimizer, scheduler, device,
                    args.gradient_accumulation_steps, args.max_grad_norm,
                    end_step - step, start_microbatch=cursor,
                ):
                    step += 1
                    cursor = min(cursor + args.gradient_accumulation_steps, len(train_loader))
                    metrics["epoch"] = epoch + 1
                    should_save = step % args.eval_every == 0 or step == end_step
                    if should_save:
                        final_val_loss = evaluate(model, val_loader, device, args.max_eval_batches)
                        metrics["val/loss"] = final_val_loss
                    log(step, metrics)
                    if should_save:
                        next_epoch, next_batch = (epoch + 1, 0) if cursor == len(train_loader) else (epoch, cursor)
                        checkpoint = save_checkpoint(
                            args.output_dir, model, tokenizer, optimizer, scheduler,
                            step, next_epoch, next_batch, final_val_loss, config, checkpoint_commit,
                        )
                if step == end_step:
                    break

        model_dir = checkpoint
        if step == total_steps:
            model_dir = args.output_dir / "model"
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
        summary = {"completed_steps": step, "complete": step == total_steps,
                   "final_val_loss": final_val_loss, "model_dir": str(model_dir),
                   "checkpoint_dir": str(checkpoint)}
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if checkpoint_commit is not None:
            checkpoint_commit()
        if run is not None:
            run.summary.update(summary)
        print(json.dumps(summary), flush=True)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main(make_parser().parse_args())
