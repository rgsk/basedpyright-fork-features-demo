"""Tensor shape comments show on hover (basedpyright fork; see README.md).

ML code already writes a tensor's shape in a comment on the line that makes it:

    logp = logits.log_softmax(-1)  # [C B T V]

Stock basedpyright ignores the comment, so hovering logp, three lines later, says only Tensor.

The rule:
    A comment that starts with a bracket, after an assignment or a variable annotation,
    gives the tensors on that line a shape: the text inside the brackets, kept as written
    (spaces or commas, C-1, (B*T), B=4). `# each [B T]` gives every name of a tuple target
    the shape. A docstring line `name: [shape]` gives a parameter its shape.

The shape travels with the type: copies, later reads, globals read in a function, attributes,
tuples and dict keys keep it. Any operation (x.exp(), x[0], x + 1) gives a plain Tensor: the
fork doesn't work shapes out, and nothing is checked against them. A shape never makes an
assignment or a call fail.

Hover, reveal_type and errors print the shape as Tensor[C B T V]. That spelling is display
only, not valid in annotations; the comments are plain comments, so the code never needs the
fork.

Each reveal_type(...) shows the checker's result as a note in the editor (and prints the runtime
type when run).
"""

from typing import Protocol, reveal_type

import torch
from torch import Tensor, nn

B, T, V, C = 2, 6, 11, 3

# %% 🆕 A comment at the end of an assignment line
logits = torch.randn(C, B, T, V)  # [C B T V]
reveal_type(logits)  # Tensor[C B T V]   (stock: Tensor)

frames = torch.randn(B, T, 3, 8, 8)  # [B, T, C, H, W]
reveal_type(frames)  # Tensor[B, T, C, H, W]   (commas kept as written)

top = logits[-1].argmax(-1, keepdim=True)  # [B T 1]: the model's guess at each position
reveal_type(top)  # Tensor[B T 1]   (text after the ] is ignored)

loss = logits.mean()  # []
reveal_type(loss)  # Tensor[]   (a 0-d tensor)

# %% 🆕 Later uses keep the shape
logp = logits.log_softmax(-1)  # [C B T V]
same = logp  # a plain copy keeps it
reveal_type(same)  # Tensor[C B T V]
hits = logp.argmax(-1, keepdim=True) == top  # [C B T 1]
reveal_type(logp)  # Tensor[C B T V]   (still, lines later)

# Any operation gives a plain Tensor: the fork doesn't work shapes out.
probs = logp.exp()
reveal_type(probs)  # Tensor


def later() -> None:
    reveal_type(logp)  # Tensor[C B T V]   (a global read in a function)


# %% 🆕 Reassigning with a new comment: each use shows the shape at that point
x = torch.randn(B, T, 16)  # [B T E]
x = x.reshape(B * T, 16)  # [(B*T) E]
reveal_type(x)  # Tensor[(B*T) E]

# %% 🆕 Several names on one line: "each"
inp, tgt = logits[:, :, :-1], logits[:, :, 1:]  # each [C B T-1 V]
reveal_type(inp)  # Tensor[C B T-1 V]
reveal_type(tgt)  # Tensor[C B T-1 V]

# %% 🆕 A statement over several lines: the comment after its closing )
agree = (
    hits.float()
    .mean((1, 2, 3))
)  # [C]
reveal_type(agree)  # Tensor[C]


# %% 🆕 Protocol and class fields: shapes show through attribute access
class Lens(Protocol):
    names: list[str]
    logits: Tensor  # [C, B, T, V]


def first_layer(lens: Lens) -> Tensor:
    reveal_type(lens.logits)  # Tensor[C, B, T, V]
    return lens.logits[0]


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Parameter(torch.randn(16, 48))  # [E 3E]

    def show(self) -> None:
        reveal_type(self.qkv)  # Parameter[E 3E]   (a Tensor subclass)


# %% 🆕 Parameters: a docstring line "name: [shape]"
def per_layer(t: Tensor, names: list[str]) -> dict[str, float]:
    """
    t: [C]
    """
    reveal_type(t)  # Tensor[C]
    return {n: round(float(v), 2) for n, v in zip(names, t)}


reveal_type(per_layer)  # (t: Tensor[C], names: list[str]) -> dict[str, float]

# %% 🆕 Containers: tuples and dict keys keep shapes, lists and sets drop them
pair = (logits, x)
reveal_type(pair)  # tuple[Tensor[C B T V], Tensor[(B*T) E]]
heads = {'logits': logits, 'x': x}
reveal_type(heads)  # dict[{'logits': Tensor[C B T V], 'x': Tensor[(B*T) E]}]
xs = [logits]
xs.append(x)  # a list can hold other shapes later, so its element type has none
reveal_type(xs)  # list[Tensor]

# %% Not a shape (on purpose)
img = (frames.float() + 1) / 2  # -> [0,1]
reveal_type(img)  # Tensor   (the comment doesn't start with [: a value range, not a shape)

n_layers = len(logits)  # [C]
reveal_type(n_layers)  # int   (not a tensor)

w: Tensor = logits
reveal_type(w)  # Tensor   (a declared type wins over the value's shape, as with dicts)

# Shapes never cause errors: a plain Tensor fits a Tensor[C] parameter, and back.
per_layer(probs.sum((1, 2, 3)), ['embed', 'attn0', 'ffn0'])

print(agree.shape, inp.shape, per_layer(agree, ['embed', 'attn0', 'ffn0']))
