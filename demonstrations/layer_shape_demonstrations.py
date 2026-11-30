"""Tensor shapes through layers, sizes and einops (basedpyright fork; see README.md).

shape_demonstrations.py shows shape comments and the operations the fork works shapes out
from. This file shows where the shapes come from in a model, with almost no comments:

    - layers: nn.Linear(n_embed, vocab_size) is Linear([..., E]) -> [..., V], so a call on
      [B, T, E] gives [B, T, V]; nn.Embedding, norms, dropouts and activations too, and
      nn.Sequential and nn.ModuleList pass shapes through their layers
    - tensors made from sizes: torch.zeros(batch_size, n), torch.randint(V, (batch_size,)),
      torch.arange(block_size), torch.full, torch.eye
    - einops.rearrange: the pattern's names take the input's dims; einops.einsum too, input
      by input (`'b nh t hs, b nh s hs -> b nh t s'` on q, k is [B, nh, T, T])
    - nn.ModuleList counts its modules (ModuleList[nh * Head]), so torch.cat over them can
      add the heads back up: nh heads of [B, T, hs] are [B, T, E]
    - a factory returning one of several modules keeps the shape they agree on
    - slices with names are honest: xs[i : i + batch_size] is at most B rows, [≤B, ...]
    - buffers: self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
      makes self.tril a Tensor[T, T]
    - parameters: nn.Linear(n_embed, vocab_size).weight is Tensor[V, E] ([out, in], as torch
      stores it), .bias [V]; nn.Embedding's weight, a norm's weight and bias too
    - properties: a `-> Tensor` property shows the shape its body gives, as a call does
    - return shapes: after a return, after the signature, or in an `out:` line (`# [?]` fills in)
    - a call keeps the callee's names unless it passes names: attn(torch.zeros(2, 8, n_embed))
      is [B, T, E] (the hover's call line adds `# B=2, T=8`), attn(xs) with xs [N, S, E] is
      [N, S, E] (`# N is B, S is T`)

The letters come from the legend below: a `dims:` section in the module docstring, one TOML
entry per line, `letter = "variable"  # description`. A size written with the variable prints as
the letter, matched by the last name (cfg.n_embed, self.n_embed and n_embed are all E). A letter
can also be defined from others (hs = "E/nh"): E/nh then prints as hs, and nh*hs is E again.
With a variable too, `hs = "head_size = E/nh"` (as a chained assignment reads), head_size prints
as hs. The same lines in `[tool.basedpyright.dims]` (pyproject.toml) give every file in the
project the letters; a docstring's entries win over those.

Hovering a module shows its class with what calling it does, built-in or your own:
`lm_head: Linear(input: Tensor[..., E]) -> Tensor[..., V]`, and in a call the call's result:
`lm_head(x)` shows `-> Tensor[B, T, V]`. reveal_type prints the type: Linear([..., E]) -> [..., V].
A Sequential takes what its first layer takes and returns what its layers give:
`mlp: Sequential(input: Tensor[..., E]) -> Tensor[..., E]`.

dims:
B = "batch_size"  # batch size
T = "block_size"  # context length
E = "n_embed"  # embedding size
V = "vocab_size"  # tokens in the vocabulary
nh = "n_head"  # attention heads
hs = "head_size = E/nh"  # head size

Each reveal_type(...) shows the checker's result as a note in the editor (and prints the runtime
type when run).
"""

from dataclasses import dataclass
from typing import reveal_type

import torch
import torch.nn.functional as F
from einops import einsum, rearrange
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
    reveal_type(torch.randint(10, (batch_size, block_size)))  # Tensor long[B, T]
    reveal_type(torch.arange(block_size))  # Tensor long[T]
    reveal_type(torch.arange(1, block_size + 1))  # Tensor long[T]   (end - start)
    reveal_type(torch.arange(0, n, 2))  # Tensor long   (a step divides: not worked out)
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
        # out: [B, T, E]
        qkv = rearrange(self.qkv(x), 'b t (three e) -> three b t e', three=3)
        reveal_type(qkv)  # Tensor[3, B, T, E]   ((three e) on 3*E with three=3: e is E)
        q, k, v = (rearrange(t, 'b t (nh hs) -> b nh t hs', nh=self.n_head) for t in qkv)
        reveal_type(q)  # Tensor[B, nh, T, hs]   (E/nh, which the legend calls hs)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        reveal_type(out)  # Tensor[B, nh, T, hs]
        out = rearrange(out, 'b nh t hs -> b t (nh hs)')
        reveal_type(out)  # Tensor[B, T, E]   (nh*hs is E again)
        # One pattern for both splits: 3*E over three=3 and nh leaves E/nh, again hs.
        q2, _, _ = rearrange(
            self.qkv(x), 'b t (three nh hs) -> three b nh t hs', three=3, nh=self.n_head
        )
        reveal_type(q2)  # Tensor[B, nh, T, hs]
        return self.proj(out)  # [B, T, E]


attn = Attention(cfg)
reveal_type(attn(x))  # Tensor[B, T, E]


# %% 🆕 ModuleList counts its modules; torch.cat over them adds them up
class Head(nn.Module):
    def __init__(self, n_embed: int, head_size: int):
        super().__init__()
        self.query = nn.Linear(n_embed, head_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        return self.query(x)  # [B, T, hs]


class MultiHead(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        head_size = cfg.n_embed // cfg.n_head
        self.heads = nn.ModuleList([Head(cfg.n_embed, head_size) for _ in range(cfg.n_head)])
        reveal_type(self.heads)  # ModuleList[nh * Head]   (stock: ModuleList)
        # Hover: heads: ModuleList[nh * Head(x: Tensor[B, T, E]) -> Tensor[B, T, hs]]

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        reveal_type(out)  # Tensor[B, T, E]   (nh heads of [B, T, hs]: nh*hs is E)
        return out


# %% 🆕 A factory's union of modules keeps the shape they agree on
def make_mixer(kind: str, cfg: Config):
    return Attention(cfg) if kind == 'attention' else MultiHead(cfg)


mixer = make_mixer('attention', cfg)
reveal_type(mixer)  # Attention | MultiHead
reveal_type(mixer(x))  # Tensor[B, T, E]   (both forwards give it)
# Hover: mixer: (Attention | MultiHead)(x: Tensor[B, T, E]) -> Tensor[B, T, E]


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


# %% 🆕 Buffers: a registered buffer is the tensor it was registered with
class CausalMask(nn.Module):
    def __init__(self, block_size: int):
        super().__init__()
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)), persistent=False)

    def forward(self, scores: Tensor) -> Tensor:
        # scores: [B, T, T]
        B, T, _ = scores.shape
        reveal_type(self.tril)  # Tensor[T, T]   (stock: Tensor | Module, from Module.__getattr__)
        reveal_type(self.tril[:T, :T])  # Tensor[T, T]   (x[:T] of a T dim is all of it)
        return scores.masked_fill(self.tril[:T, :T] == 0, float('-inf'))


# %% 🆕 Parameters: a layer's weight and bias take their shapes from its arguments
reveal_type(lm_head.weight)  # Tensor[V, E]   (nn.Linear stores [out, in]; stock: Tensor)
reveal_type(lm_head.weight.T)  # Tensor[E, V]
reveal_type(tok.weight)  # Tensor[V, E]   (nn.Embedding: [num, dim])
reveal_type(nn.LayerNorm(cfg.n_embed).weight)  # Parameter[E]
reveal_type(nn.Linear(cfg.n_embed, 4 * cfg.n_embed).bias)  # Parameter[4*E]
reveal_type(ResidualProj(cfg.n_embed, cfg.n_embed).weight)  # Tensor[E, E]


# %% 🆕 Properties: a `-> Tensor` property shows the shape its body gives
class Unembed(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.unembed = nn.Linear(cfg.n_embed, cfg.vocab_size, bias=False)

    @property
    def W_U(self) -> Tensor:
        """The unembedding as TransformerLens shapes it: resid @ W_U is the logits."""
        return self.unembed.weight.T  # [E, V]


reveal_type(Unembed(cfg).W_U)  # Tensor[E, V]   (before: Tensor, the annotation's)
reveal_type(x @ Unembed(cfg).W_U)  # Tensor[B, T, V]


# %% 🆕 Return shapes: after the return, after the signature, or in an `out:` line
# A `# [?]` typed in any of the three fills in with the shape the returns give (my-vscode-
# extension; or `basedpyright --shapes --fill`): `) -> Tensor:  # [B, V]` and
# `return x @ w  # [B, V]` below were typed as `# [?]`. A written shape there gives callers that
# shape, and is checked against the returns like any shape comment.
def project(
    x: Tensor,  # [B, E]
    w: Tensor,  # [E, V]
) -> Tensor:  # [B, V]
    return x @ w  # [B, V]


reveal_type(project(torch.zeros(2, 4), torch.zeros(4, 3)))  # Tensor[B, V]


def scaled(x: Tensor) -> Tensor:
    return x * 2  # [N, M]   (a written shape on the return)


reveal_type(scaled(torch.zeros(2, 3)))  # Tensor[N, M]

# %% 🆕 einops.einsum: each input's names take its dims, by position
def contract(q: Tensor, k: Tensor, z: Tensor, W_O: Tensor):
    # q: [B, nh, T, hs]
    # k: [B, nh, T, hs]
    # z: [B, T, nh, hs]
    # W_O: [nh, hs, E]
    reveal_type(einsum(q, k, 'b nh t hs, b nh s hs -> b nh t s'))  # Tensor[B, nh, T, T]
    reveal_type(einsum(z, W_O, 'b t nh hs, nh hs e -> b t nh e'))  # Tensor[B, T, nh, E]
    reveal_type(einsum(z, W_O, 'b t nh hs, nh hs e -> b t e'))  # Tensor[B, T, E]   (heads summed)
    reveal_type(einsum(z, 'b t nh hs -> b t'))  # Tensor[B, T]
    reveal_type(einsum(z, 'b t (nh hs) -> b t'))  # Tensor   (einops refuses groups in einsum)


# %% 🆕 A call keeps the callee's names; only names replace them
# attn's forward takes x: [B, T, E]. Numbers don't replace B, T: the result reads as the model
# names it, and hovering attn in the call shows `# B=2, T=8`. Names do (`# N is B, S is T`).
reveal_type(attn(torch.zeros(2, 8, cfg.n_embed)))  # Tensor[B, T, E]


def on_windows(xs: Tensor):
    # xs: [N, S, E]
    reveal_type(attn(xs))  # Tensor[N, S, E]


print(
    lm_head(x).shape,
    attn(x).shape,
    MultiHead(cfg)(x).shape,
    mixer(x).shape,
    mlp(x).shape,
    CausalMask(8)(torch.zeros(2, 8, 8)).shape,
    project(torch.zeros(2, 4), torch.zeros(4, 3)).shape,
    Unembed(cfg).W_U.shape,
)
