# The unknown dim `_` (built): where one size can't be worked out, the other dims are kept.
# Each line: the hover now, and what it was before `_` (a plain Tensor: every dim lost).
from typing import Protocol, reveal_type

import torch

B, T, E, V = 2, 6, 4, 11
x = torch.randn(B, T, E)  # [B, T, E]
logits = torch.randn(B, T, V)  # [B, T, V]


# %% 1. Stacking or joining a list whose length isn't known (my_hooks.py: decompose)
class Cache(Protocol):
    embed: torch.Tensor  # [B, T, E]
    attn: list[torch.Tensor]  # each [B, T, E]
    ffn: list[torch.Tensor]  # each [B, T, E]


def decompose(cache: Cache):
    parts = [cache.embed]
    for a, f in zip(cache.attn, cache.ffn, strict=True):
        parts += [a, f]
    reveal_type(parts)  # list[Tensor[B, T, E]]   (already)
    reveal_type(torch.stack(parts))  # Tensor[_, B, T, E]   (before: Tensor)
    reveal_type(torch.cat(parts))  # Tensor[_, T, E]   (before: Tensor) (B summed an unknown number of times)
    reveal_type(torch.cat(parts, dim=-1))  # Tensor[B, T, _]   (before: Tensor)


# %% 2. Batches collected in a loop (an eval loop, gathering activations)
def collect(n_batches: int) -> torch.Tensor:
    outs = []
    for _ in range(n_batches):
        outs.append(torch.randn(B, V))  # [B, V]
    reveal_type(torch.cat(outs))  # Tensor   (still: `outs = []` is list[Unknown], appends don't type it; `outs: list[Tensor] = []  # each [B, V]` gives Tensor[_, V])
    return torch.cat(outs)


# %% 3. Masks: how many entries are kept depends on the data
mask = logits.argmax(-1) == 0
reveal_type(mask)  # Tensor bool[B, T]   (already)
reveal_type(x[mask])  # Tensor[_, E]   (before: Tensor) (the masked positions, each with its E)
reveal_type(logits[logits > 0])  # Tensor[_]   (before: Tensor)
reveal_type(x.masked_select(x > 0))  # Tensor[_]   (before: Tensor)
reveal_type(mask.nonzero())  # Tensor long[_, 2]   (before: Tensor long) (one row per hit, one column per dim)


# %% 4. Data-dependent sizes
reveal_type(logits.argmax(-1).unique())  # Unknown   (this torch's stub; where unique returns a Tensor: Tensor long[_])
reveal_type(x.view(-1, 2))  # Tensor[_, 2]   (before: Tensor) (B*T*E/2, when the fork can't divide)


# %% 5. Your own count, when the comprehension's range isn't a size the fork knows
def windows(data: torch.Tensor, starts: list[int]):
    # data: [N]
    return torch.stack([data[s : s + T] for s in starts])  # Tensor[_, ≤T]   (before: Tensor) (len(starts) unknown)


# Accepting a `_` later (the double-click idea): `# [?]` turns into `# [_, B, T, E]`, then you
# rename `_` to `C` and the comment becomes the shape everyone downstream sees.
print(collect(2).shape, windows(torch.arange(20), [0, 5]).shape)
