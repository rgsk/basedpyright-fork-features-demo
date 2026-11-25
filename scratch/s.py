# Shape comments, set 2: NOT built yet. Each `# Tensor[...]` comment is the planned result,
# "(today: ...)" is what the fork says now. Three parts:
#   A. einops calls take the shape from the pattern (the text after ->)
#   B. operations that keep the shape keep it (exp, float, softmax, x * 2, ...)
#   C. return shapes from the docstring: `returns: [B T+1]`
#   plus a bug fix: a generic function (einops' `def rearrange(tensor: T, ...) -> T`) passes
#   its argument's shape through today, which is wrong whenever the call changes the shape.
# A comment on the line still wins over a worked-out shape. Nothing is checked yet: a
# comment that disagrees with the code is not an error (that's a later set).
from typing import reveal_type

import torch
import torch.nn.functional as F
from einops import einsum, rearrange, reduce, repeat
from torch import Tensor, nn

B, T, V, C, E = 2, 6, 11, 3, 16

logits = torch.randn(C, B, T, V)  # [C B T V]
hits = logits.argmax(-1, keepdim=True) == 0  # [C B T 1]
y = torch.randint(0, V, (B, T))  # [B T]


# %% A. einops: the output shape is the pattern's right side, as written
agree = reduce(hits.float(), "C B T 1 -> C", "mean")
reveal_type(agree)  # Tensor[C]   (today: Tensor)

flat = rearrange(logits[-1], "B T V -> (B T) V")
reveal_type(flat)  # Tensor[(B T) V]

tiled = repeat(y, "B T -> C B T 1", C=C)
reveal_type(tiled)  # Tensor[C B T 1]   (today: Tensor[B T], the input's shape: wrong)

q = torch.randn(B, T, E)  # [B T E]
scores = einsum(q, q, "b i d, b j d -> b i j")
reveal_type(scores)  # Tensor[b i j]   (today: Tensor[B T E]: wrong)

# Lowercase patterns print lowercase: the text is kept as written, not matched to names.
heads = rearrange(q, "b t (h d) -> b h t d", h=4)
reveal_type(heads)  # Tensor[b h t d]   (today: Tensor[B T E]: wrong)

# The pattern must be a literal string; otherwise a plain Tensor.
pattern: str = "B T E -> B E T"
reveal_type(rearrange(q, pattern))  # Tensor   (a str variable, not a literal; today: Tensor[B T E])

# Any other generic function drops the shape too: it may return a different tensor.
# (Identity-like helpers lose it; a comment on the line gives it back.)

# A comment on the line wins.
mean_t = reduce(q, "B T E -> B E", "mean")  # [batch embed]
reveal_type(mean_t)  # Tensor[batch embed]


# %% B. Operations that keep the shape
logp = logits.log_softmax(-1)
reveal_type(logp)  # Tensor[C B T V]   (today: Tensor)
reveal_type(logp.exp())  # Tensor[C B T V]
reveal_type(hits.float())  # Tensor[C B T 1]   (dtype changes, shape doesn't)
reveal_type(logits.detach().cpu().clone())  # Tensor[C B T V]   (chains keep it)
reveal_type(logits.to("cpu"))  # Tensor[C B T V]
reveal_type(-logits)  # Tensor[C B T V]
reveal_type(logits * 2)  # Tensor[C B T V]   (with a number)
reveal_type(logits / logits.shape[-1])  # Tensor[C B T V]   (an int is a number too)
reveal_type(logits > 0)  # Tensor[C B T V]   (a bool tensor, same shape)

# Functions too: torch.exp(x), torch.sigmoid(x), F.softmax(x, -1), F.relu(x), F.gelu(x).
reveal_type(F.softmax(logits, -1))  # Tensor[C B T V]
reveal_type(torch.tanh(q))  # Tensor[B T E]

# Two tensors: the shape stays only when both have the same one, written the same way.
reveal_type(logp - logits)  # Tensor[C B T V]
final = logp[-1]  # [B T V]
reveal_type(final - logp)  # Tensor   (different shapes: broadcasting isn't worked out yet)

# Operations that change the shape give a plain Tensor (indexing, reductions: a later set).
reveal_type(logp.sum(-1))  # Tensor
reveal_type(logp[0])  # Tensor
reveal_type(logp.view(-1))  # Tensor


# %% C. Return shapes from the docstring
def val_rows(n: int, T: int = 512) -> Tensor:
    """
    returns: [B T+1]
    """
    return torch.randint(0, V, (n, T + 1))


rows = val_rows(B, T=T)
reveal_type(rows)  # Tensor[B T+1]   (today: Tensor)
reveal_type(val_rows)  # (n: int, T: int = 512) -> Tensor[B T+1]


# Parameters and the return in one docstring; a tuple return takes `each`.
def split(rows: Tensor) -> tuple[Tensor, Tensor]:
    """
    rows: [B T+1]
    returns: each [B T]
    """
    return rows[:, :-1], rows[:, 1:]


x, y2 = split(rows)
reveal_type(x)  # Tensor[B T]   (no `# each` comment needed on this line)


# A module's forward: calls go through it, so head(h) gets the return shape.
class Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(E, V)

    def forward(self, h: Tensor) -> Tensor:
        """
        h: [B T E]
        returns: [B T V]
        """
        return self.proj(h)


head = Head()
reveal_type(head(q))  # Tensor[B T V]


# %% Not in this set
#   own-line comments ("# frames: [B, T, C, H, W]"), def-line comments,
#   indexing and reductions (logp[-1] drops C, argmax(-1, keepdim=True) makes the last 1),
#   broadcasting two different shapes, torch.einsum("bid,bjd->bij", ...), np.ndarray,
#   and a warning when a comment disagrees with the code.
print(agree.shape, flat.shape, scores.shape, rows.shape, head(q).shape)
