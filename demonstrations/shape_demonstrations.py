"""Tensor shapes show on hover (basedpyright fork; see README.md).

ML code already writes a tensor's shape in a comment on the line that makes it:

    logp = logits.log_softmax(-1)  # [C B T V]

Stock basedpyright ignores the comment, so hovering logp, three lines later, says only Tensor.

The rule:
    A comment that starts with a bracket, after an assignment or a variable annotation,
    gives the tensors on that line a shape: the text inside the brackets (spaces or commas,
    C-1, (B*T), B=4). Shapes print in the project's style, `shapeSeparator = "comma"` (or
    "space") in [tool.basedpyright]; without the setting the fork shows no shapes. On a tuple
    (several names, a returned tuple), `# each [B T]` gives every element the shape and
    `# [B, T+1], [B, T]` one shape per element, also when unpacking a generator or a list; a
    plain `# [B T]` there gives none.
    Containers are written as Python writes them: `[[B, T]]` a list of [B, T]
    (`L * [[B, T]]` with a count), `{str: [B, T]}` a dict's values, `([B], [T])` a tuple
    inside one of them. A line `name: [shape]` in a function's docstring, or in a comment at
    the top of its body, gives a parameter its shape (an unannotated one becomes a Tensor),
    and `out: [shape]` (or `out: x, y each [B, T]`) gives its return value one.

The shape travels with the type: copies, later reads, globals read in a function, attributes,
tuples and dict keys keep it.

From there the fork works shapes out, so most lines need no comment:
    - ops that keep the shape: x.exp(), x.float(), x.log_softmax(-1), -x, x * 2, F.gelu(x)
    - an int index drops a dim: x[-1]; None adds a 1: x[..., None]
    - reductions: x.sum(-1), x.mean((1, 2)), x.argmax(-1, keepdim=True), x.sum()
    - broadcasting: [C, B, T, 1] == [B, T, 1] is [C, B, T, 1]
    - expand(C, -1), gather, squeeze, unsqueeze, expand_as, view, flatten, transpose, permute,
      x @ y, torch.cat, torch.stack, F.kl_div(..., reduction="none")
    - slices with int bounds, with + and - on dim sizes: rows[:, :-1] of [B, T+1] is [B, T]
    - view/reshape with one -1: [B, T, V].reshape(B * T, -1) is [B*T, V]; multinomial
    - your own functions' results (inferred, or bounded by a `-> Tensor` annotation), and a
      module call runs its forward: model(x) has forward's shape
A tensor that isn't a float also shows its dtype before the shape: x > 0 is Tensor bool[B, T],
argmax(-1) is Tensor long[B, T]; a comment can write one too (`# long[B, T]`, `idx: long[B, T]`).
A comment on the line wins over a worked-out shape. Anything else (x[mask], two shapes that
don't broadcast, x[i : i + n], a generic function's result) gives a plain Tensor, and nothing
is checked: a shape never makes an assignment or a call fail. Hovering the method, function
or module in a call shows the call's shape as the return type: def argmax(...) ->
Tensor[C, B, T, 1].

Hover, reveal_type and errors print the shape as Tensor[C B T V]. That spelling is display
only, not valid in annotations; the comments are plain comments, so the code never needs the
fork.

Each reveal_type(...) shows the checker's result as a note in the editor (and prints the runtime
type when run).
"""

from types import SimpleNamespace
from typing import Protocol, reveal_type

import numpy as np
import torch
from torch import Tensor, nn

B, T, V, C = 2, 6, 11, 3

# %% 🆕 A comment at the end of an assignment line
logits = torch.randn(C, B, T, V)  # [C B T V]
reveal_type(logits)  # Tensor[C, B, T, V]   (stock: Tensor)

frames = torch.randn(B, T, 3, 8, 8)  # [B, T, C, H, W]
reveal_type(frames)  # Tensor[B, T, C, H, W]   (written with commas: either style reads)

top = logits[-1].argmax(-1, keepdim=True)  # [B T 1]: the model's guess at each position
reveal_type(top)  # Tensor long[B, T, 1]   (text after the ] is ignored)

loss = logits.mean()  # []
reveal_type(loss)  # Tensor[]   (a 0-d tensor)

# %% 🆕 Later uses keep the shape
logp = logits.log_softmax(-1)  # [C B T V]
same = logp  # a plain copy keeps it
reveal_type(same)  # Tensor[C, B, T, V]
hits = logp.argmax(-1, keepdim=True) == top  # [C B T 1]
reveal_type(logp)  # Tensor[C, B, T, V]   (still, lines later)

probs = logp.exp()
reveal_type(probs)  # Tensor[C, B, T, V]   (an op that keeps the shape: no comment needed)


def later() -> None:
    reveal_type(logp)  # Tensor[C, B, T, V]   (a global read in a function)


# %% 🆕 Reassigning with a new comment: each use shows the shape at that point
x = torch.randn(B, T, 16)  # [B T E]
x = x.reshape(B * T, 16)  # [(B*T) E]
reveal_type(x)  # Tensor[(B*T), E]

# %% 🆕 Several names on one line: `each` shape for all, or one per name
inp, tgt = logits[:, :, :-1], logits[:, :, 1:]  # each [C B T-1 V]
reveal_type(inp)  # Tensor[C, B, T-1, V]
reveal_type(tgt)  # Tensor[C, B, T-1, V]

full, short = logits[0], logits[0, :, :-1]  # [B, T, V], [B, T-1, V]
reveal_type(short)  # Tensor[B, T-1, V]   (left to right; a count that doesn't match gives nothing)

qkv = torch.randn(3, B, T, 16)  # [3, B, T, E]
q_, k_, v_ = (t.reshape(B, 4, T, 4) for t in qkv)  # each [B, nh, T, hs]
reveal_type(k_)  # Tensor[B, nh, T, hs]   (unpacking a generator or a list works too)

one, two = logits[0], logits[1]  # [B T V]
reveal_type(two)  # Tensor[B, T, V]   (worked out: a plain shape on several names is ignored, `each` says it)

# %% 🆕 A statement over several lines: the comment after its closing )
agree = hits.float().mean((1, 2, 3))  # [C]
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
        reveal_type(self.qkv)  # Parameter[E, 3E]   (a Tensor subclass)


# %% 🆕 Parameters: a docstring line "name: [shape]"
def per_layer(t: Tensor, names: list[str]) -> dict[str, float]:
    """
    t: [C]
    """
    reveal_type(t)  # Tensor[C]
    return {n: round(float(v), 2) for n, v in zip(names, t)}


reveal_type(per_layer)  # (t: Tensor[C], names: list[str]) -> dict[str, float]


# %% 🆕 The same lines as comments at the top of the body; unannotated parameters
def norm(x, conditioning=None):
    # x: [B, T, P, E]
    # conditioning: [B, T, E]
    reveal_type(x)  # Tensor[B, T, P, E]   (no annotation: the shape line makes it a Tensor)
    reveal_type(conditioning)  # Tensor[B, T, E] | None   (None default)
    return x


# %% 🆕 Several parameters with one shape: names before the colon
def logit_gap(right, wrong):
    # right, wrong: long[B], one token id per prompt
    reveal_type(right)  # Tensor long[B]   (before: no shape, only one name per line worked)
    reveal_type(wrong)  # Tensor long[B]
    return right - wrong


# %% 🆕 Return shapes: from the body, through a `-> Tensor` annotation, or `out:`
def get_batch(d: Tensor, *, batch_size: int, block_size: int):
    ix = torch.randint(len(d) - block_size, (batch_size,))  # [B]
    xb = torch.stack([d[i : i + block_size] for i in ix])  # [B, T]
    yb = torch.stack([d[i + 1 : i + 1 + block_size] for i in ix])  # [B, T]
    return xb.to('cpu'), yb.to('cpu')


reveal_type(get_batch)  # (d: Tensor, *, batch_size: int, block_size: int) -> tuple[Tensor[B, T], Tensor[B, T]]
xb, yb = get_batch(torch.arange(100), batch_size=B, block_size=T)
reveal_type(xb)  # Tensor[B, T]   (no comment needed at the call)


def get_batch_declared(d: Tensor) -> tuple[Tensor, Tensor]:
    return d[None], d[None]


reveal_type(get_batch_declared(per_row := torch.randn(T))[0])  # Tensor   (d has no shape here)


# The returns give [n, T], so the `out:` line is a reportShapeMismatch error; it still wins.
def windows(d: Tensor, n: int) -> tuple[Tensor, Tensor]:
    # d: [N]
    # out: x, y each [B, T]   error: the fork works out each [n, T]
    return d[: n * T].view(n, T), d[1 : n * T + 1].view(n, T)


reveal_type(windows(torch.arange(100), 4))  # tuple[Tensor[B, T], Tensor[B, T]]   (out: wins)


# %% 🆕 Calling a module runs its forward: its shapes come through
class Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, V)

    def forward(self, h: Tensor) -> Tensor:
        """
        h: [B, T, E]
        out: [B, T, V]
        """
        return self.proj(h)


head = Head()
out_logits = head(torch.randn(B, T, 16))
reveal_type(out_logits)  # Tensor[B, T, V]   (stock: Any)
reveal_type(out_logits.reshape(B * T, -1))  # Tensor[B*T, V]   (a -1 takes what's left)
nxt = torch.multinomial(out_logits[:, -1].softmax(-1), num_samples=1)
reveal_type(nxt)  # Tensor long[B, 1]

# %% 🆕 Containers: tuples, dict keys, and lists of one shape keep shapes
pair = (logits, x)
reveal_type(pair)  # tuple[Tensor[C, B, T, V], Tensor[(B*T), E]]
heads = {'logits': logits, 'x': x}
reveal_type(heads)  # dict[{'logits': Tensor[C, B, T, V], 'x': Tensor[(B*T), E]}]
xs = [logits, logits]  # a list's element type is fixed by its first contents, shapes too
reveal_type(xs)  # list[Tensor[C, B, T, V]]
reveal_type(xs + [x])  # list[Tensor]   (+ or += with another shape drops it)
reveal_type([logits, x])  # list[Tensor]   (different shapes: none)

# %% 🆕 Worked out from operations: my_logit_lens.py with only the comments it still needs
lens_logits = torch.randn(C, B, T, V)  # [C, B, T, V]
rows = torch.randint(0, V, (B, T + 1))  # [B, T+1]

lp = lens_logits.log_softmax(-1)
reveal_type(lp)  # Tensor[C, B, T, V]   (keeps the shape)
last = lp[-1]
reveal_type(last)  # Tensor[B, T, V]   (an int index drops the first dim)
guess = last.argmax(-1, keepdim=True)
reveal_type(guess)  # Tensor long[B, T, 1]   (keepdim makes the last dim 1)
hit = lp.argmax(-1, keepdim=True) == guess
reveal_type(hit)  # Tensor bool[C, B, T, 1]   (broadcasting: [C, B, T, 1] == [B, T, 1])
reveal_type(hit.float().mean((1, 2, 3)))  # Tensor[C]   (mean over dims 1, 2, 3 drops them)
kl_pos = (last.exp() * (last - lp)).sum(-1)
reveal_type(kl_pos)  # Tensor[C, B, T]

x_in, y_out = rows[:, :-1], rows[:, 1:]
reveal_type(x_in)  # Tensor long[B, T]   (T+1 sliced by :-1 is T)
reveal_type(y_out[..., None])  # Tensor long[B, T, 1]   (None adds a dim of 1)
p_real = lp.gather(-1, y_out[..., None].expand(C, -1, -1, -1)).squeeze(-1)
reveal_type(p_real)  # Tensor[C, B, T]   (expand names the new dim C; gather, squeeze)
up = p_real[1:] > p_real[:-1]
reveal_type(up)  # Tensor bool[C-1, B, T]
rise_mean = up.float().mean((1, 2))
rise = torch.cat([rise_mean.new_tensor([float('nan')]), rise_mean])
reveal_type(rise)  # Tensor[C]   (cat adds 1 + (C-1))

q = torch.randn(B, T, 16)  # [B T E]
reveal_type(q @ q.transpose(-1, -2))  # Tensor[B, T, T]
reveal_type(q.flatten(0, 1))  # Tensor[B*T, E]
reveal_type(q[q > 0])  # Tensor[_]   (a mask keeps `_` entries, how many isn't known)

# %% 🆕 Operations that return two tensors: topk, sort, max(dim), min(dim), median, ...
top_probs, top_ids = lens_logits[-1, 0, -1].softmax(-1).topk(5)
reveal_type(top_probs)  # Tensor[5]
reveal_type(top_ids)  # Tensor long[5]   (indices are long)
top3 = lens_logits.topk(3)
reveal_type(top3)  # topk[Tensor[C, B, T, 3], Tensor long[C, B, T, 3]]
reveal_type(top3.indices)  # Tensor long[C, B, T, 3]   (top3[1] too)
reveal_type(lens_logits.max(-1).values)  # Tensor[C, B, T]

# %% 🆕 Several tensor indices pick pairs, like zip; diagonal
L, H, N = 2, 4, 3
pat = torch.rand(L, B, H, T, T)  # [L, B, H, T, T]
q = torch.arange(N, 2 * N)
reveal_type(q)  # Tensor long[N]
reveal_type(pat[..., q, q - N + 1])  # Tensor[L, B, H, N]   (q[i] with q[i]-N+1; before: Tensor)
reveal_type(pat[..., q[:, None], q])  # Tensor[L, B, H, N, N]   (every pair: [N, 1] with [N])
reveal_type(lens_logits[0, :, q])  # Tensor[N, B, V]   (a slice between: their dims go first)
reveal_type(pat.diagonal(-1, -2, -1))  # Tensor[L, B, H, T-1]   (attention to the token before)
reveal_type(pat.diagonal(0, -2, -1))  # Tensor[L, B, H, T]   (to itself)
reveal_type(lens_logits.diagonal(0, 0, 3))  # Tensor[B, T, _]   (C and V differ: length unknown)

# %% 🆕 Writing shapes: type `# [?]` and the fork writes the shape in
# In VS Code (my-vscode-extension), typing the `?` of `# [?]` replaces the marker with the shape
# the fork works out, as if you typed it: the three comments below were typed as `# [?]` (text
# after it stays). One undo brings the `[?]` back. A `[?]` the fork can't work out stays `[?]`.
# Markers not typed (pasted, or older code): the save action `source.fillShapes`, or
# `basedpyright --shapes --fill <files>` (notebooks too).
# (`?`, not an empty `[]`: typing `[` gets the `]` for free, and `# []` is a 0-d tensor.)
marked = lens_logits.log_softmax(-1)  # [C, B, T, V]
guess2 = marked[-1].argmax(-1, keepdim=True)  # long[B, T, 1] the model's guess
x2, y2 = rows[:, :-1], rows[:, 1:]  # each long[B, T]
reveal_type(guess2)  # Tensor long[B, T, 1]

# %% 🆕 Written shapes are checked against the code, dim by dim
# Each dim of a written comment is compared with what the fork works out without the comment.
# Confirmed dims show in italics in VS Code (my-vscode-extension), the look of a filled-in
# marker, so writing a shape out costs nothing. A dim the fork doesn't know (`_`, `≤T`, a number
# for a name) stays upright: only the comment says so. A comment that disagrees is a
# reportShapeMismatch error (quick fix: the fork's shape), and the comment still wins.
# `basedpyright --shapes <files>` lists every comment's status; `--update` rewrites mismatches.
confirmed = lens_logits[0].exp()  # [B, T, V]
reveal_type(confirmed)  # Tensor[B, T, V]   (all italic: the fork works out the same)
parts = [lens_logits[0], lens_logits[1]]
stacked = torch.stack(parts)  # [K, B, T, V]
reveal_type(stacked)  # Tensor[K, B, T, V]   (K upright: the fork has `_` there)
summed = lens_logits[0].sum(-1)  # [B, T, V]   error: the fork works out [B, T]
reveal_type(summed)  # Tensor[B, T, V]   (the comment wins)

# %% 🆕 Comments that follow the code: updateShapeComments
# Opt-in (`updateShapeComments = true` in [tool.basedpyright]). Change the 5 below to 4 and save:
# both comments are rewritten, since they matched before the change. `out:` lines and comments that
# never matched (`summed` above) stay. Needs the save action `source.fillShapes` (my-vscode-extension).
tk = lens_logits[0, 0, -1].topk(5)
p5, i5 = tk  # [5], long[5]
best_p = p5[:, None]  # [5, 1]
reveal_type(best_p)  # Tensor[5, 1]


# A `return` line's comment is checked too: the fork works out [B, T] for x.exp().
def exp_of(x: Tensor) -> Tensor:
    # x: [B, T]
    return x.exp()  # [B, T]


# %% 🆕 Dtypes: a tensor that isn't a float says so before its shape
# Masks are bool, indices long: from comparisons, argmax, randint, an int arange, torch.tensor of
# ints, dtype=torch.bool, x.long(), x.to(torch.bool). Floats show no dtype, as before; so does a
# tensor whose dtype isn't known.
tokens = torch.tensor([[5, 1, 4], [2, 2, 7]])  # [B, T]
reveal_type(tokens)  # Tensor long[B, T]   (stock: Tensor)
reveal_type(tokens + 1)  # Tensor long[B, T]   (long + 1 stays long)
reveal_type(tokens / 2)  # Tensor[B, T]   (/ gives floats)
mask = tokens == 2
reveal_type(mask)  # Tensor bool[B, T]
reveal_type(~mask)  # Tensor bool[B, T]
reveal_type(mask.sum(-1))  # Tensor long[B]   (a count)
causal = torch.tril(torch.ones(3, 3, dtype=torch.bool))
reveal_type(causal)  # Tensor bool[3, 3]


def dtype_lines(ids):
    # ids: long[B, T]
    # out: long[B]
    reveal_type(ids)  # Tensor long[B, T]   (a dtype written before the bracket)
    return ids[:, -1]  # long[B]


as_float = tokens  # float[B, T]   error: the fork works out long[B, T]
reveal_type(as_float)  # Tensor[B, T]   (a written dtype wins; `float` clears it)

# %% 🆕 Lists, dicts and tuples: comments written the way Python writes the value
# `[[B, T, E]]` a list of [B, T, E] (`L * [[B, T, E]]` with a count), `{str: [B, T, E]}` a dict's
# values. A tuple is `each [B, T]` (every element) or `[B], [T]` (one each; `([B], [T])` inside
# another container). A plain `[B, T, E]` is always a tensor: it never reaches into a container.
class Cache(Protocol):
    embed: Tensor  # [B, T, E]
    attn: list[Tensor]  # [[B, T, E]]
    ffn: list[Tensor]  # [[B, T, E]]
    blocks: list[Tensor]  # L * [[B, T, E]]   (with a count)


def decompose(cache: Cache):
    reveal_type(cache.attn[0])  # Tensor[B, T, E]   (stock: Tensor)
    parts = [cache.embed]
    for a, f in zip(cache.attn, cache.ffn, strict=True):
        reveal_type(a)  # Tensor[B, T, E]
        parts += [a, f]
    reveal_type(parts)  # list[Tensor[B, T, E]]
    # A comment at the end of an argument's line shapes that argument, so a namespace's or
    # dict's entry keeps it.
    return SimpleNamespace(
        stack=torch.stack(parts),  # [C, B, T, E]
    )


def counted(cache: Cache, h: Tensor):
    # h has no shape of its own, so each comment below is the only place its shape comes from.
    reveal_type(cache.blocks)  # list[L * Tensor[B, T, E]]
    reveal_type(torch.stack(cache.blocks))  # Tensor[L, B, T, E]   (without a count: Tensor[_, B, T, E])
    norms = []  # [[C]]
    reveal_type(norms)  # list[Tensor[C]]   (an empty list: what it will hold)
    agree, kl = [], []  # each [[C]]
    reveal_type(kl)  # list[Tensor[C]]   (each name a list of [C])
    first, rest = h, [h]  # [B, T, E], [[B, T, E]]
    reveal_type(rest)  # list[Tensor[B, T, E]]   (stock: list[Tensor])
    pair = (h, h[0])  # [B, T, E], [T, E]
    reveal_type(pair)  # tuple[Tensor[B, T, E], Tensor[T, E]]
    chunks = h.chunk(4, dim=-1)  # each [B, T, E/4]   (any length, like tuple[Tensor, ...])
    reveal_type(chunks)  # tuple[Tensor[B, T, E/4], ...]
    qkv = (h, h, h)  # each [B, T, E]
    reveal_type(qkv)  # tuple[Tensor[B, T, E], Tensor[B, T, E], Tensor[B, T, E]]
    wrong = (h, h, h)  # [B, T, E]
    reveal_type(wrong)  # tuple[Tensor, Tensor, Tensor]   (a plain shape doesn't spread over a tuple)
    return norms


def acts_of(n: int):
    acts: dict[str, Tensor] = {}  # {str: [B, T, E]}   (a dict's values)
    reveal_type(acts['embed'])  # Tensor[B, T, E]
    reveal_type(acts.get('final'))  # Tensor[B, T, E] | None
    return [acts[f'attn{i}'] for i in range(n)]


def write_norms(cache: Cache):
    stack = decompose(cache).stack
    reveal_type(stack)  # Tensor[C, B, T, E]
    # norm reduces like sum, its dim second (p comes first).
    reveal_type(stack[:, 0, -1].norm(dim=-1))  # Tensor[C]
    # Hovering the [ or ] of a subscript shows `(index) Tensor[C, B, T, E][:, 0, -1] -> Tensor[C, E]`,
    # hovering an operator `(operator) Tensor[C, E] * Tensor[C, E] -> Tensor[C, E]`.
    return stack[:, 0, -1] * stack[:, 0, -1]


# %% 🆕 `_`: a size not known keeps the other dims
def joined(cache: Cache):
    parts = [cache.embed]
    for a, f in zip(cache.attn, cache.ffn, strict=True):
        parts += [a, f]
    stack = torch.stack(parts)
    reveal_type(stack)  # Tensor[_, B, T, E]   (as many as the list holds; before: Tensor)
    reveal_type(stack.sum(0))  # Tensor[B, T, E]   (reducing over `_` removes it)
    mask = cache.embed.sum(-1) > 0
    reveal_type(cache.embed[mask])  # Tensor[_, E]   (the positions the mask keeps)
    reveal_type(mask.nonzero())  # Tensor long[_, 2]
    return stack


# %% 🆕 zip, enumerate, reversed, list over a tensor give its rows, as a for loop does
def per_name(lens_logits: Tensor, names: list[str]):
    # lens_logits: [C, V]
    probs = lens_logits.softmax(-1)
    for name, l, p in zip(names, lens_logits, probs, strict=True):
        reveal_type(p)  # Tensor[V]   (stock and before: Tensor)
    for i, row in enumerate(lens_logits):
        reveal_type(row)  # Tensor[V]
    reveal_type(list(reversed(lens_logits)))  # list[Tensor[V]]
    return probs


# %% 🆕 Sizes read off a tensor: len(W), W.shape[0], W.size(-1) are its dims
def table(W: Tensor, d: Tensor):
    # W: [V, E]
    # d: long[N]
    ids = torch.arange(len(W), device=W.device)
    reveal_type(ids)  # Tensor long[V]   (before: Tensor long[len(W)])
    reveal_type(torch.zeros(W.shape[-1], len(d) - 4))  # Tensor[E, N-4]
    # Hovering T in W.T shows `(constant) T: Tensor[E, V]`, the access's shape, not the
    # attribute's declared Tensor.
    return W.T @ W[ids]


# %% 🆕 x.new_empty(...), new_zeros, new_ones, new_full: the sizes given
def fill_in(rows: Tensor, C: int, E: int):
    # rows: long[n, T + 1]
    T = rows.shape[1] - 1
    resid = rows.new_empty(C, len(rows) * T, E, dtype=torch.float32)
    reveal_type(resid)  # Tensor[C, n*T, E]   (before: Tensor)
    reveal_type(rows.new_zeros((C, E)))  # Tensor long[C, E]   (rows' dtype unless given)
    top = rows[:, :1, None]
    reveal_type(top)  # Tensor long[n, 1, 1]
    reveal_type(top.flatten())  # Tensor long[n]   (a 1 in a product drops: before, n*1*1)
    # Hovering a call puts the call on top: what goes in (a tensor as its type, anything else
    # as written, only what's passed) and what it gives. The def below is the function's own
    # signature again (before, it showed this call's shape as its return). Hovering new_empty:
    #     (call) Tensor long[n, T + 1].new_empty(C, len(rows) * T, E, dtype=torch.float32) -> Tensor[C, n*T, E]
    # `len(rows)` hovers `(call) len(Tensor long[n, T + 1]) -> n`, `rows.shape` hovers
    # `shape: Size[n, T + 1]`, and a Protocol of your own lists its fields with their shapes.
    return resid


# %% 🆕 A call to your own function shows the shape in the call's names (names beat numbers)
def get_rows(n: int, T: int = 512) -> Tensor:
    return torch.zeros(n, T + 1, dtype=torch.long)


def call_sizes(bs: int, blk: int):
    reveal_type(get_rows(bs, T=blk))  # Tensor long[bs, blk+1]   (before: Tensor long[n, T+1], get_rows's own names)
    reveal_type(get_rows(2, T=6))  # Tensor long[n, T+1]   (numbers don't replace names)
    # Hovering get_rows in that call shows what the names were bound to:
    #     (call) get_rows(2, T=6) -> Tensor long[n, T+1]  # n=2, T=6
    # and with names, which replace the callee's: `# n=bs, T=blk`
    reveal_type(get_rows(bs))  # Tensor long[bs, T+1]   (T left to its default keeps its name)
    return get_rows(bs, T=blk)


# A tensor argument binds its parameter's dims the same way, and a class the function says it
# returns (`-> Run`) reads its fields with them. (That takes Run's B, T to be the function's B, T.)
class Run(Protocol):
    logits: Tensor  # [B, T, V]
    attn: list[Tensor]  # [[B, T, E]]


def run_on(idx: Tensor) -> Run:
    # idx: long[B, T]
    B, T = idx.shape
    return SimpleNamespace(logits=torch.zeros(B, T, V), attn=[torch.zeros(B, T, 4)])


def batches(rows: Tensor, batch: int):
    # rows: long[n, T + 1]
    for i in range(0, len(rows), batch):
        run = run_on(rows[i : i + batch, :-1])
        reveal_type(run.logits)  # Tensor[≤batch, T, V]   (before: Tensor[B, T, V], Run's own names)
        reveal_type(run.attn[0])  # Tensor[≤batch, T, E]
    return run.logits


# %% 🆕 `...` in a parameter's shape takes the dims the call has there
def last_dim(resid: Tensor) -> Tensor:
    # resid: [..., E]
    # out: [..., 1]
    return resid.sum(-1, keepdim=True)


def rest_dims(x: Tensor):
    # x: [B, T, E]
    reveal_type(last_dim(x))  # Tensor[B, T, 1]   (before: Tensor[..., 1]); hover: # ...=[B, T]
    reveal_type(last_dim(x[0, 0]))  # Tensor[1]
    return last_dim(x)


# %% 🆕 numpy arrays take shapes too: ndarray int64[n, T+1]
def val_rows(n: int, T: int = 512):
    val = np.zeros(n * (T + 1) + 7, dtype=np.uint16)  # a token file, np.fromfile(...) in practice
    rows = val[: n * (T + 1)].astype(np.int64).reshape(n, T + 1)
    reveal_type(rows)  # ndarray int64[n, T+1]   (stock: ndarray[tuple[int, int], dtype[signedinteger[_64Bit]]])
    reveal_type(rows.T)  # ndarray int64[T+1, n]
    reveal_type(torch.from_numpy(rows))  # Tensor long[n, T+1]   (int64 is torch's long)
    return torch.from_numpy(rows)  # long[n, T+1]


# %% Not a shape (on purpose)
noise = torch.rand(*q.shape[:2])  # -> [0, 1)
reveal_type(noise)  # Tensor   (the comment doesn't start with [: a value range, not a shape)

n_layers = len(logits)  # [C]
reveal_type(n_layers)  # int   (not a tensor)

w: Tensor = logits
reveal_type(w)  # Tensor   (a declared type wins over the value's shape, as with dicts)

# Shapes never make a call or an assignment fail: a plain Tensor fits a Tensor[C] parameter, and
# back. (Only a comment that disagrees with the code is an error: reportShapeMismatch.)
per_layer(torch.rand(3), ['embed', 'attn0', 'ffn0'])

print(agree.shape, inp.shape, per_layer(agree, ['embed', 'attn0', 'ffn0']))
print(val_rows(2, T=4).shape)
print(per_name(torch.randn(3, 5), ['embed', 'attn0', 'ffn0']).shape, table(torch.randn(V, 4), torch.arange(20)).shape)
print(fill_in(torch.zeros(2, 5, dtype=torch.long), 3, 4).shape, call_sizes(2, 6).shape)
print(batches(torch.zeros(4, 6, dtype=torch.long), 2).shape)
print(rest_dims(torch.zeros(2, 3, 4)).shape)
