"""Tensor shapes through layers, sizes and einops (basedpyright fork; see README.md).

shape_demonstrations.py shows shape comments and the operations the fork works shapes out
from. This file shows where the shapes come from in a model, with almost no comments:

    - layers: nn.Linear(n_embed, vocab_size) is Linear([..., E]) -> [..., V], so a call on
      [B, T, E] gives [B, T, V]; nn.Embedding, norms, dropouts and activations too, and
      nn.Sequential and nn.ModuleList pass shapes through their layers
    - tensors made from sizes: torch.zeros(batch_size, n), torch.randint(V, (batch_size,)),
      torch.arange(block_size), torch.full, torch.eye
    - einops.rearrange: the pattern's names take the input's dims
    - slices with names are honest: xs[i : i + batch_size] is at most B rows, [≤B, ...]
    - return shapes: `# [?]` after a return, after the signature, or in an `out:` line

The letters come from the legend below: a `dims:` section in the module docstring, one letter
per line, `letter = variable   description`. A size written with the variable prints as the
letter, matched by the last name (cfg.n_embed, self.n_embed and n_embed are all E). A letter
can also be defined from others (hs = E/nh): E/nh then prints as hs, and nh*hs is E again.

dims:
    B = batch_size   batch size
    T = block_size   context length
    E = n_embed      embedding size
    V = vocab_size   tokens in the vocabulary
    nh = n_head      attention heads
    hs = E/nh        head size

Each reveal_type(...) shows the checker's result as a note in the editor (and prints the runtime
type when run).
"""

from dataclasses import dataclass
from typing import reveal_type

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn


@dataclass
class Config:
    block_size: int = 8
    n_embed: int = 32
    n_head: int = 4
    vocab_size: int = 65


# %% 🆕 Layers: their call shapes follow from their arguments
cfg = Config()
lm_head = nn.Linear(cfg.n_embed, cfg.vocab_size, bias=False)
reveal_type(lm_head)  # Linear([..., E]) -> [..., V]   (stock: Linear)
tok = nn.Embedding(cfg.vocab_size, cfg.n_embed)
reveal_type(tok)  # Embedding([...]) -> [..., E]
reveal_type(nn.LayerNorm(cfg.n_embed))  # LayerNorm([...]) -> [...]   (norms, dropouts, activations)
hidden = 4 * cfg.n_embed
reveal_type(nn.Linear(cfg.n_embed, hidden))  # Linear([..., E]) -> [..., hidden]   (as written)


class ResidualProj(nn.Linear):
    """A Linear without its own forward keeps Linear's signature."""


reveal_type(ResidualProj(cfg.n_embed, cfg.n_embed))  # ResidualProj([..., E]) -> [..., E]

idx = torch.randint(cfg.vocab_size, (2, cfg.block_size))  # [B, T]
x = tok(idx)
reveal_type(x)  # Tensor[B, T, E]   (stock: Tensor)
reveal_type(lm_head(x))  # Tensor[B, T, V]

mlp = nn.Sequential(
    nn.Linear(cfg.n_embed, 4 * cfg.n_embed), nn.GELU(), nn.Linear(4 * cfg.n_embed, cfg.n_embed)
)
reveal_type(mlp(x))  # Tensor[B, T, E]   (through each layer: [B, T, 4*E], then back)

# A signature comment says it outright, for any callable, and wins over the inferred one.
double = nn.Linear(cfg.n_embed, 2 * cfg.n_embed)  # ([..., E]) -> [..., 2*E]
reveal_type(double(x))  # Tensor[B, T, 2*E]


# %% 🆕 Tensors made from sizes
def sizes(batch_size: int, block_size: int, n: int) -> None:
    reveal_type(torch.zeros(batch_size, n))  # Tensor[B, n]
    reveal_type(torch.randint(10, (batch_size, block_size)))  # Tensor[B, T]
    reveal_type(torch.arange(block_size))  # Tensor[T]
    reveal_type(torch.arange(1, block_size + 1))  # Tensor[T]   (end - start)
    reveal_type(torch.arange(0, n, 2))  # Tensor   (a step divides: not worked out)
    reveal_type(torch.full((batch_size, n), 0.5))  # Tensor[B, n]
    reveal_type(torch.eye(n))  # Tensor[n, n]


# %% 🆕 Attention, with einops: the pattern's names take the input's dims
class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embed, 3 * cfg.n_embed)
        self.proj = nn.Linear(cfg.n_embed, cfg.n_embed)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        # out: [?]
        qkv = rearrange(self.qkv(x), 'b t (three e) -> three b t e', three=3)
        reveal_type(qkv)  # Tensor[3, B, T, E]   ((three e) on 3*E with three=3: e is E)
        q, k, v = (rearrange(t, 'b t (nh hs) -> b nh t hs', nh=self.n_head) for t in qkv)
        reveal_type(q)  # Tensor[B, nh, T, hs]   (E/nh, which the legend calls hs)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        reveal_type(out)  # Tensor[B, nh, T, hs]
        out = rearrange(out, 'b nh t hs -> b t (nh hs)')
        reveal_type(out)  # Tensor[B, T, E]   (nh*hs is E again)
        return self.proj(out)  # [?]


attn = Attention(cfg)
reveal_type(attn(x))  # Tensor[B, T, E]


# %% 🆕 Slices with names: at most their length
def batches(xs: Tensor, ixs: Tensor, batch_size: int, block_size: int) -> None:
    # xs: [N, T]
    # ixs: [B]
    for i in range(0, len(xs), batch_size):
        chunk = xs[i : i + batch_size]
        reveal_type(chunk)  # Tensor[≤B, T]   (the last chunk is shorter)
    windows = torch.stack([xs[0, j : j + block_size] for j in ixs])
    reveal_type(windows)  # Tensor[B, ≤T]   (stack over a comprehension: one per index)
    reveal_type(xs[1:3])  # Tensor[2, T]   (int bounds stay exact)


# %% 🆕 Return shapes: `# [?]` after the return, after the signature, or in an `out:` line
# With my-vscode-extension's shape markers, each `?` is shown as the worked-out shape:
# `return x @ w  # [B, V]`, `) -> Tensor:  # [B, V]`, `# out: [B, V]`. A written shape there
# gives callers that shape.
def project(
    x: Tensor,  # [B, E]
    w: Tensor,  # [E, V]
) -> Tensor:  # [?]
    return x @ w  # [?]


reveal_type(project(torch.zeros(2, 4), torch.zeros(4, 3)))  # Tensor[B, V]


def scaled(x: Tensor) -> Tensor:
    return x * 2  # [N, M]   (a written shape on the return)


reveal_type(scaled(torch.zeros(2, 3)))  # Tensor[N, M]

print(
    lm_head(x).shape,
    attn(x).shape,
    mlp(x).shape,
    project(torch.zeros(2, 4), torch.zeros(4, 3)).shape,
)
