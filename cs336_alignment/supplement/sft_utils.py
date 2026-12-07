import gzip
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal

import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizerBase

class SFTDataset(Dataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        dataset_path: str | os.PathLike,
        seq_length: int,
        shuffle: bool = True,
    ):
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.shuffle = shuffle

        # Load the dataset from the specified path
        data_records:List[Dict[str:Any]] = []
        opener = gzip.open if str(dataset_path).endswith(".gz") else open
        with opener(dataset_path, "rt", encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data_records.append(json.loads(line))

        ids_stream:List[int] = []
        seqs:List[str] = []
        sft_template = Path("cs336_alignment/prompts_safety/alpaca_sft.prompt").read_text(encoding='utf-8')
        for record in data_records:
            seqs.append(sft_template.format(instruction=record["prompt"], response=record["response"]).strip())
        if shuffle:
            import random
            random.shuffle(seqs)
        for seq in seqs:
            seq_ids = tokenizer(seq)["input_ids"]
            ids_stream.extend(seq_ids)
            if seq != seqs[-1]:
                ids_stream.append(tokenizer.eos_token_id)       # delimiter between documents
        # chunk
        p = 0
        self.dataset:List[dict[str, Tensor]] = []
        while p + seq_length < len(ids_stream):
            # 每次需要看 seq_length + 1 个 token，构造等长的 input/label
            data = {}
            data["input_ids"] = torch.tensor(ids_stream[p:p+seq_length],dtype=torch.int64)
            data["labels"] = torch.tensor(ids_stream[p+1:p+seq_length+1], dtype=torch.int64)
            self.dataset.append(data)
            p += seq_length


    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        return self.dataset[idx]


def iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    # dataset - (N, seq_length)
    return DataLoader(dataset, batch_size, shuffle)
