import os
from dataclasses import dataclass, asdict
from typing import List, Optional
import json

@dataclass
class ClownfishConfig:
    block_size: int = 128
    n_layer: int = 4
    n_embd: int = 256
    n_head: int = 8
    n_kv_heads: int = 2
    dropout: float = 0.1
    vocab_size: int = 100256
    tokenizer_name: str = "cl100k_base"
    data_files: Optional[List[str]] = None
    model_dir: str = "models"
    batch_size: int = 16
    learning_rate: float = 3e-4
    max_iters: int = 3000
    grad_clip: float = 1.0
    log_interval: int = 50
    save_interval: int = 500
    eval_interval: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95

    def __post_init__(self):
        if self.data_files is None:
            self.data_files = ["data/sharp1.txt", "data/sharp2.txt"]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d.pop("model_version", None)
        return cls(**d)

    def save_json(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
