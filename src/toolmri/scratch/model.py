"""The scratch GPT, forward pass only, opened up so hidden states can be read and edited.

Weights, shapes and arithmetic follow gpt-from-scratch-toolcalling (same author, MIT): pre-norm
blocks, rotary positions, RMSNorm, tied output matrix. Training code and caches are left out.
"""

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 192
    mlp_ratio: int = 4
    rope_base: float = 10_000.0

    @classmethod
    def from_checkpoint(cls, raw: dict[str, Any]) -> "GPTConfig":
        if raw.get("pos") != "rotary" or raw.get("norm") != "rmsnorm":
            raise ValueError("only the rotary + RMSNorm variant of the scratch GPT is supported")
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass(frozen=True)
class StateEdit:
    """Add `additions[layer, row]` at token `position` to the state that leaves block `layer`."""

    position: int
    additions: Tensor  # [layer, row, width]


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.weight


class Attention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.d_model // config.n_head
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, mask: Tensor) -> Tensor:
        batch, steps, width = x.shape
        q, k, v = (
            part.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
            for part in self.qkv(x).chunk(3, dim=-1)
        )
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = F.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
        out: Tensor = self.proj((weights @ v).transpose(1, 2).reshape(batch, steps, width))
        return out


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class MLP(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(config.d_model, config.mlp_ratio * config.d_model, bias=False)
        self.proj = nn.Linear(config.mlp_ratio * config.d_model, config.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.proj(F.gelu(self.fc(x)))
        return out


class Block(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = Attention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, mask: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, mask)
        out: Tensor = x + self.mlp(self.norm2(x))
        return out


class ScratchGPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.norm_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for name, parameter in self.named_parameters():
            if parameter.dim() == 2:
                std = residual_std if name.endswith("proj.weight") else 0.02
                nn.init.normal_(parameter, mean=0.0, std=std)
        head_dim = config.d_model // config.n_head
        inverse = 1.0 / (config.rope_base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        angles = torch.outer(torch.arange(config.block_size).float(), inverse)
        self.cos, self.sin = angles.cos(), angles.sin()
        self.mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))

    @classmethod
    def load(cls, path: Path) -> "ScratchGPT":
        # weights_only keeps unpickling to tensors, so a checkpoint file cannot run code.
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(GPTConfig.from_checkpoint(payload["model_config"]))
        model.load_state_dict(payload["model_state"])
        return model.eval()

    def states(self, idx: Tensor, edit: StateEdit | None = None) -> list[Tensor]:
        """The residual stream after the embedding and after every block, each `[B, T, C]`."""
        steps = idx.shape[1]
        if steps > self.config.block_size:
            raise ValueError(f"{steps} tokens exceed the context of {self.config.block_size}")
        cos, sin, mask = self.cos[:steps], self.sin[:steps], self.mask[:steps, :steps]
        x: Tensor = self.tok_emb(idx)
        out = [x]
        for layer, block in enumerate(self.blocks, start=1):
            x = block(x, cos, sin, mask)
            if edit is not None:
                x = x.clone()
                x[:, edit.position] += edit.additions[layer]
            out.append(x)
        return out

    def logits(self, last_state: Tensor) -> Tensor:
        out: Tensor = self.lm_head(self.norm_f(last_state))
        return out
