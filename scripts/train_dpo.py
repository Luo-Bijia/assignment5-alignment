import argparse
import json
import random
import math
from dataclasses import asdict
from transformers import get_cosine_schedule_with_warmup
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple
import wandb
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from cs336_alignment.supplement.dpo_utils import *


@dataclass
class DPOConfig:
    model_path: str                      # SFT checkpoint 路径
    hh_dir: str                          # data/hh 目录
    hh_files: Tuple[str, ...] = (
        "harmless-base.jsonl.gz",
        "helpful-base.jsonl.gz",
        "helpful-online.jsonl.gz",
        "helpful-rejection-sampled.jsonl.gz",
    )
    output_dir: str = "/mnt/cs336-a5-supplement-results/dpo-qwen2.5-7b"
    beta: float = 0.1
    lr: float = 1e-6
    grad_accum_steps: int = 64           # effective batch size = 64
    num_epochs: int = 1
    val_size: int = 200
    eval_every_steps: int = 20           # 每多少个 optimizer step 评估一次
    max_grad_norm: float | None = 1.0
    seed: int = 42
    device_policy: str = "cuda:0"
    device_ref: str = "cuda:1"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_and_split_hh(cfg: DPOConfig) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_jsonl = Path(cfg.hh_dir) / "train.jsonl"
    if not train_jsonl.exists():
        load_hh(cfg.hh_dir, list(cfg.hh_files))

    with open(train_jsonl, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]

    rng = random.Random(cfg.seed)
    rng.shuffle(data)
    val_data = data[: cfg.val_size]
    train_data = data[cfg.val_size :]
    return train_data, val_data


def load_models_and_tokenizer(
    cfg: DPOConfig,
) -> Tuple[PreTrainedModel, PreTrainedModel, PreTrainedTokenizerBase]:
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)

    model_kwargs = {"torch_dtype": torch.bfloat16, "attn_implementation": "flash_attention_2"}

    lm = AutoModelForCausalLM.from_pretrained(cfg.model_path, **model_kwargs).to(cfg.device_policy)
    lm_ref = AutoModelForCausalLM.from_pretrained(cfg.model_path, **model_kwargs).to(cfg.device_ref)

    lm_ref.eval()
    lm_ref.requires_grad_(False)
    return lm, lm_ref, tokenizer


@torch.no_grad()
def evaluate(
    lm: PreTrainedModel,
    lm_ref: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    val_data: List[Dict[str, Any]],
    beta: float,
) -> Dict[str, float]:
    # 分类正确性标准：chosen 的 implicit reward 高于 rejected
    lm.eval()
    total_loss = 0.0
    correct_reward = 0

    for ex in val_data:
        loss = compute_per_instance_dpo_loss(
            lm=lm,
            lm_ref=lm_ref,
            tokenizer=tokenizer,
            beta=beta,
            prompt=ex["instruction"],
            response_chosen=ex["chosen_response"],
            response_rejected=ex["rejected_response"],
        )
        loss_value = loss.item()
        total_loss += loss_value
        # 记 chosen 与 rejected 的隐式奖励差（margin）为 \Delta
        # 单条样本的 DPO loss 为：$$\mathcal{L}_{\text{DPO}} = -\log \sigma(\Delta)$$
        # 而对于一条 example 的分类正确信号为：
        # $$r_\theta(x, y_w) \gt r_\theta(x, y_l) \iff 
        # \Delta \gt 0 \iff \sigma(\Delta) \gt \frac{1}{2} \iff 
        # -\log \sigma(\Delta) \lt \log 2$$
        if loss_value < math.log(2):
            correct_reward += 1

    lm.train()
    n = len(val_data)
    # val 后加"/" - W&B 会自动建一个 val 分组
    return {
        "val/loss": total_loss / n,
        "val/acc_reward": correct_reward / n
    }


def save_checkpoint(
    lm: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    output_dir: str | Path,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lm.save_pretrained(out)
    tokenizer.save_pretrained(out)


def train(cfg: DPOConfig) -> None:
    set_seed(cfg.seed)
    train_data, val_data = load_and_split_hh(cfg)
    lm, lm_ref, tokenizer = load_models_and_tokenizer(cfg)

    optimizer = torch.optim.RMSprop(lm.parameters(), lr=cfg.lr)
    steps_per_epoch = math.ceil(len(train_data) / cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.num_epochs
    warmup_steps = math.ceil(total_steps * 0.03)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    run = wandb.init(project="cs336-a5-dpo", config=asdict(cfg))

    # Step 0 baseline 评估
    opt_step = 0
    best_val_acc = -1.0
    init_metrics = evaluate(lm, lm_ref, tokenizer, val_data, cfg.beta)
    print(f"total steps: {total_steps}")
    print(f"[step 0] {init_metrics}")
    run.log(init_metrics, step=opt_step)
    lm.train()
    optimizer.zero_grad(set_to_none=True)

    accum_loss = 0.0
    micro_in_window = 0

    for epoch in range(cfg.num_epochs):
        for idx, ex in enumerate(train_data):
            loss = compute_per_instance_dpo_loss(
                lm=lm,
                lm_ref=lm_ref,
                tokenizer=tokenizer,
                beta=cfg.beta,
                prompt=ex["instruction"],
                response_chosen=ex["chosen_response"],
                response_rejected=ex["rejected_response"],
            )

            # 立刻反传以释放当前样本的计算图，避免 64 条样本的激活同时驻留显存
            (loss / cfg.grad_accum_steps).backward()
            accum_loss += loss.item()
            micro_in_window += 1

            is_last_sample = (idx == len(train_data) - 1)
            if micro_in_window == cfg.grad_accum_steps or is_last_sample:
                # 边界处理：若 is_last_sample 且 micro_in_window < grad_accum_steps，按 (grad_accum_steps / micro_in_window) 缩放梯度
                if micro_in_window < cfg.grad_accum_steps:
                    scale = cfg.grad_accum_steps / micro_in_window
                    for p in lm.parameters():
                        if p.grad is not None:
                            p.grad.mul_(scale)

                if cfg.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(lm.parameters(), cfg.max_grad_norm)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                avg_train_loss = accum_loss / micro_in_window
                print(f"[epoch {epoch} | step {opt_step}] train_loss={avg_train_loss:.4f}")
                run.log({"train/loss":avg_train_loss}, step=opt_step)
                accum_loss = 0.0
                micro_in_window = 0

                if opt_step % cfg.eval_every_steps == 0 or is_last_sample:
                    metrics = evaluate(lm, lm_ref, tokenizer, val_data, cfg.beta)
                    print(f"[epoch {epoch} | step {opt_step}] {metrics}")
                    run.log(metrics, step=opt_step)
                    current_val_acc = metrics["val/acc_reward"]
                    if current_val_acc > best_val_acc:
                        best_val_acc = current_val_acc
                        save_checkpoint(lm, tokenizer, cfg.output_dir)
                        print(f"Saved new best checkpoint (val_acc={best_val_acc:.4f}) -> {cfg.output_dir}")
    run.finish()


if __name__ == "__main__":
    cfg = DPOConfig(
        model_path="/mnt/cs336-a5-supplement/models/SFT-Qwen2.5-7B",
        hh_dir="data/hh",
    )
    train(cfg)
