import os
import gzip
import json
from pathlib import Path
import re
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from cs336_alignment.rl_utils import get_response_log_probs


def load_hh(hh_prefix:str | os.PathLike, 
            file_paths:List[str | os.PathLike]
            ) -> str:
    # load the Anthropic HH dataset. Make a combined training set containing examples from four .jsonl.gz files in data/hh.
    train_data : List[Dict[str, Any]] = []
    for filename in file_paths:
        with gzip.open(Path(hh_prefix) / filename, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                pattern = r"\n\n(Human|Assistant):\s*"
                # 在单轮对话中 part 形如 ['', 'Human', 'How do I...', 'Assistant', 'Fake vaccine...']
                part_chosen = re.split(pattern, obj["chosen"])
                part_rejected = re.split(pattern, obj["rejected"])
                if len(part_chosen) != 5 or len(part_rejected) != 5:
                    continue        # multi-turn conversations
                if part_chosen[2] != part_rejected[2]:
                    continue        # instruction不一致
                tr_line = {
                    "instruction":part_chosen[2],
                    "chosen_response":part_chosen[-1],
                    "rejected_response":part_rejected[-1],
                    "source":filename.split('.')[0]
                }
                train_data.append(tr_line)
    result_filename = "train.jsonl"
    with open(Path(hh_prefix) / result_filename, 'w', encoding='utf-8') as fout:
        for obj in train_data:
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    
    return result_filename

def get_instance_log_prob(model: PreTrainedModel,
                          input_ids: torch.Tensor, 
                          labels: torch.Tensor
                          ) -> torch.Tensor:
    # unconditional log-probabilities：π_θ(x,y)
    outputs = model(input_ids)
    logits = outputs.logits
    all_log_probs = F.log_softmax(logits, dim=-1)   # (B, T, V)
    index = labels.unsqueeze(dim=-1)     # (B, T) -> (B, T, 1)
    log_probs = torch.gather(input=all_log_probs, dim=-1, index=index).squeeze(-1)       # (B, T, V) -> (B, T) 沿词表维取出对 label token 计算的log prob
    return torch.sum(log_probs, dim=-1)     # (B,)

def compute_per_instance_dpo_loss(
    lm: torch.nn.Module,    # in cuda:0
    lm_ref: torch.nn.Module,    # in cuda:1
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    dpo_template = Path("cs336_alignment/prompts_safety/alpaca_sft.prompt").read_text(encoding='utf-8')
    prefered_example = dpo_template.format(instruction=prompt, response=response_chosen)
    rejected_example = dpo_template.format(instruction=prompt, response=response_rejected)
    prefered_ids = tokenizer.encode(prefered_example, add_special_tokens=False)
    rejected_ids = tokenizer.encode(rejected_example, add_special_tokens=False)
    prefered_labels = prefered_ids[1:] + [tokenizer.eos_token_id]
    rejected_labels = rejected_ids[1:] + [tokenizer.eos_token_id]
    
    # lm - 正在训练的模型, lm_ref - 固定的参考模型，通常是 DPO 开始前的 SFT 模型副本
    # encode 返回的 list 转成 tensor：(1, T)
    prefered_ids = torch.tensor(prefered_ids, dtype=torch.long).unsqueeze(0)
    prefered_labels = torch.tensor(prefered_labels, dtype=torch.long).unsqueeze(0)
    rejected_ids = torch.tensor(rejected_ids, dtype=torch.long).unsqueeze(0)
    rejected_labels = torch.tensor(rejected_labels, dtype=torch.long).unsqueeze(0)
    # 根据 loss 公式要计算标量loss：l_DPO(πθ,πref,x,yw,yl) = − log σ(β log( πθ(yw | x) / πref(yw | x) ) − β log( πθ(yl | x) / πref(yl | x) ))
    # 实现上用unconditional log-probabilities 来代替计算 conditional log-probabilities
    # device-aware
    lm_prefered_log_prob = get_instance_log_prob(lm, prefered_ids.to(lm.device), prefered_labels.to(lm.device))
    lm_rejected_log_prob = get_instance_log_prob(lm, rejected_ids.to(lm.device), rejected_labels.to(lm.device))
    lm_ref_prefered_log_prob = get_instance_log_prob(lm_ref, prefered_ids.to(lm_ref.device), prefered_labels.to(lm_ref.device))
    lm_ref_rejected_log_prob = get_instance_log_prob(lm_ref, rejected_ids.to(lm_ref.device), rejected_labels.to(lm_ref.device))
    # 促成 loss 计算的 tensor 全部搬到 lm 所在的设备上
    lm_ref_prefered_log_prob = lm_ref_prefered_log_prob.to(lm.device)
    lm_ref_rejected_log_prob = lm_ref_rejected_log_prob.to(lm.device)

    prefered_reward = beta * (lm_prefered_log_prob - lm_ref_prefered_log_prob)
    rejected_reward = beta * (lm_rejected_log_prob - lm_ref_rejected_log_prob)
    loss = -torch.log(F.sigmoid(prefered_reward - rejected_reward))
    
    return loss     # (B,) scalar