import torch
import tiktoken
from config import ClownfishConfig

def parse_dialogs(file_paths):
    dialogs = []
    for path in file_paths:
        with open(path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        i = 0
        while i < len(lines):
            if lines[i].startswith("q:"):
                q = lines[i][2:].strip()
                if i + 1 < len(lines) and lines[i + 1].startswith("a:"):
                    a = lines[i + 1][2:].strip()
                    dialogs.append((q, a))
                    i += 2
                else:
                    i += 1
            else:
                i += 1
    return dialogs

def build_corpus(dialogs):
    parts = []
    for q, a in dialogs:
        parts.append(f"q: {q}\na: {a}\n")
    return "\n".join(parts)

class ClownfishDataset:
    def __init__(self, data_ids, block_size):
        self.data = data_ids
        self.block_size = block_size

    def __len__(self):
        return max(0, len(self.data) - self.block_size - 1)

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

def load_and_tokenize(config: ClownfishConfig):
    dialogs = parse_dialogs(config.data_files)
    corpus = build_corpus(dialogs)
    enc = tiktoken.get_encoding(config.tokenizer_name)
    ids = enc.encode(corpus)
    return ids, enc, len(ids)
