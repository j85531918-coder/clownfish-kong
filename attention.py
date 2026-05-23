import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class HybridAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.n_embd // config.n_head
        self.n_rep = self.n_head // self.n_kv_heads
        self.c_attn = nn.Linear(config.n_embd, config.n_head * self.head_dim + 2 * self.n_kv_heads * self.head_dim, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.gate = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q_end = self.n_head * self.head_dim
        k_end = q_end + self.n_kv_heads * self.head_dim
        q = qkv[..., :q_end].view(B, T, self.n_head, self.head_dim)
        k = qkv[..., q_end:k_end].view(B, T, self.n_kv_heads, self.head_dim)
        v = qkv[..., k_end:].view(B, T, self.n_kv_heads, self.head_dim)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=2)
            v = v.repeat_interleave(self.n_rep, dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool)).view(1, 1, T, T)
        att = att.masked_fill(~mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        g = torch.sigmoid(self.gate(x))
        y = y * g
        y = self.resid_dropout(self.c_proj(y))
        return y


def absmax_quantize(tensor, bits=8):
    if tensor.numel() == 0:
        return tensor.to(torch.int8), torch.tensor(1.0, dtype=torch.float16)
    max_val = tensor.abs().max(dim=1, keepdim=True)[0] if tensor.dim() > 1 else tensor.abs().max()
    if tensor.dim() == 1:
        max_val = max_val.unsqueeze(0)
    scale = max_val / (2 ** (bits - 1) - 1)
    scale = torch.clamp(scale, min=1e-8)
    q = torch.round(tensor / scale).clamp(-2 ** (bits - 1), 2 ** (bits - 1) - 1).to(torch.int8)
    return q, scale.to(torch.float16)


def dequantize(q, scale, dtype=torch.float16):
    return (q.to(torch.float32) * scale.to(torch.float32)).to(dtype)

