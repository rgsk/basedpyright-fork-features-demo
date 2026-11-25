# my_logit_lens.py without the shape comments the fork could work out (NOT built yet).
# Each `# Tensor[...]` comment is the planned result: no comment needed on that line.
# Three keep theirs (last section): rows, where the shape starts; per_layer's docstring; rise.
# Shapes print the way the source shape is written: [C, B, T, V] keeps the commas.
from typing import reveal_type

import torch
import torch.nn.functional as F

B, T, V, C = 2, 6, 11, 3

logits = torch.randn(C, B, T, V)  # [C, B, T, V]   (stands in for lens.logits)
rows = torch.randint(0, V, (B, T + 1))  # [B, T+1]   (stands in for val_rows(B, T=T))


# %% 1. Ops that keep the shape, int indexing, and reducing along given dims
logp = logits.log_softmax(-1)
reveal_type(logp)  # Tensor[C, B, T, V]   (line 18: keeps the shape)
final = logp[-1]
reveal_type(final)  # Tensor[B, T, V]   (line 19: an int index drops the first dim)
top = final.argmax(-1, keepdim=True)
reveal_type(top)  # Tensor[B, T, 1]   (line 20: keepdim makes the last dim 1)
hits = logp.argmax(-1, keepdim=True) == top
agree = hits.float().mean((1, 2, 3))
reveal_type(agree)  # Tensor[C]   (line 24: mean over dims 1, 2, 3 drops them)


# %% 2. Broadcasting two shapes: line them up from the right, a 1 or a missing dim takes the other's
reveal_type(hits)  # Tensor[C, B, T, 1]   (line 23: [C, B, T, 1] == [B, T, 1])
kl_pos = (final.exp() * (final - logp)).sum(-1)
reveal_type(final - logp)  # Tensor[C, B, T, V]   ([B, T, V] - [C, B, T, V])
reveal_type(kl_pos)  # Tensor[C, B, T]   (line 60: then sum(-1) drops V)
kl = kl_pos.mean((1, 2))
reveal_type(kl)  # Tensor[C]   (line 61)


# %% 3. expand, gather, squeeze, [..., None], expand_as, kl_div(reduction="none")
p_top = logp.gather(-1, top.expand(C, -1, -1, -1)).squeeze(-1)
reveal_type(top.expand(C, -1, -1, -1))  # Tensor[C, B, T, 1]   (a new dim named by the argument: C)
reveal_type(p_top)  # Tensor[C, B, T]   (line 38: gather has the index's shape; squeeze(-1) drops the 1)
y = rows[:, 1:]
p_real = logp.gather(-1, y[..., None].expand(C, -1, -1, -1)).squeeze(-1)
reveal_type(y[..., None])  # Tensor[B, T, 1]   (None adds a dim of 1)
reveal_type(p_real)  # Tensor[C, B, T]   (line 39)
loss = -p_real.mean((1, 2))
reveal_type(loss)  # Tensor[C]   (line 43)
torch_kl = F.kl_div(logp, final.expand_as(logp), log_target=True, reduction="none").sum(-1)
reveal_type(torch_kl)  # Tensor[C, B, T]   (line 62: reduction="none" keeps the input's shape)


# %% 4. Slices, with + and - worked out on dim sizes
x, y = rows[:, :-1], rows[:, 1:]
reveal_type(x)  # Tensor[B, T]   (line 15: T+1 sliced by :-1 is T+1-1, which is T)
reveal_type(y)  # Tensor[B, T]
up = p_top[1:] > p_top[:-1]
reveal_type(up)  # Tensor[C-1, B, T]   (line 53: C sliced by 1: is C-1, both sides alike)
rise_mean = up.float().mean((1, 2))
reveal_type(rise_mean)  # Tensor[C-1]   (line 54)


# %% Still needs its comment
# line 14: rows = val_rows(B, T=T)  # [B, T+1]  -- where the shape starts: a function's result
#   (a later step: `returns: [n, T+1]` in val_rows's docstring, with n and T replaced by the
#   call's arguments B and T)
# line 30: per_layer's docstring `t: [C]` -- a parameter is a declaration; nothing to work out
# line 55: rise = torch.cat([rise_mean.new_tensor([nan]), rise_mean])  # [C]
#   (cat adds 1 + (C-1) = C: possible, but new_tensor([...]) of a list is too niche to be worth it)
rise = torch.cat([rise_mean.new_tensor([float("nan")]), rise_mean])  # [C]
reveal_type(rise)  # Tensor[C]   (from the comment, as today)

print(agree.shape, kl.shape, p_top.shape, loss.shape, torch_kl.shape, x.shape, up.shape, rise.shape)
