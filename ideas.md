# Ideas / issues

## Return shapes should use the call's arguments, not the callee's parameter names

A function's return shape is printed with its own parameter names, which mean nothing at the
call site:

```python
def val_rows(n: int, T: int = 512, device: str = "cuda") -> Tensor:
    ...
    rows = val[: n * (T + 1)].astype(np.int64).reshape(n, T + 1)
    return torch.from_numpy(rows).to(device)

B, T = 2, 6
rows = val_rows(B, T=T)  # [?]  shows long[n, T+1]
x, y = rows[:, :-1], rows[:, 1:]  # [?]  shows long[n, T]
```

So the caller has to write `# [B, T+1]` by hand, and a `# [?]` marker reads worse than a
written comment.

**Proposal:** at a call, put the argument as written at the call in place of an `int`
parameter's name in the returned shape, then simplify. This is the rule `torch.zeros(...)`
already follows, applied to your own functions:

| Call | Shows | Same as today's |
|---|---|---|
| `val_rows(B, T=T)` | `long[B, T+1]` | `torch.zeros(B, T)` → `[B, T]` |
| `val_rows(2, T=6)` | `long[2, 7]` | `torch.ones(3, 3)` → `[3, 3]`; sizes simplify (`1 + (C-1)` is `C`) |
| `val_rows(bs, T=blk_s)` | `long[bs, blk_s+1]` | `torch.zeros(batch_size, n)` → `[B, n]`: names as written, or their `dims:` letter |

- A literal shows the number; to see a letter, name it (`B = 2`, pass `B`).
- An argument that is more than a name, a number or simple arithmetic (`len(xs) - 1`) keeps
  the parameter's name: `(len(xs)-1)` inside a shape is noise.
- Defaults that aren't passed keep the parameter's name (`val_rows(B)` → `long[B, T+1]`,
  `T` from the default `512`? or `[B, 513]`? to decide).
- A written comment still wins; functions without `int` parameters are unchanged.
- Afterwards, `rows = val_rows(B, T=T)  # [B, T+1]` becomes redundant
  (`reportRedundantShapeComment`).

## `zip` over tensors loses the row shape

Iterating a tensor gives its rows (`for t in qkv` over `[3, B, T, E]` is `[B, T, E]`), and
`zip` over lists of shaped tensors keeps their shapes (`zip(cache.attn, cache.ffn)`). But a
tensor passed to `zip` gives a plain `Tensor`:

```python
logits = lens.logits[:, b, t]  # [C, V]
probs = logits.softmax(-1)  # [C, V]
for name, l, p in zip(lens.names, logits, probs, strict=True):
    ...  # l, p: Tensor   (should be Tensor[V])
```

Always sound: a tensor's `__iter__` yields rows, `zip` passes them through. Same for
`enumerate(x)` (`i, row`) and probably `reversed(x)`, if they don't already work.

## Module attributes set in `__init__` come out as `Tensor | Module`

`nn.LayerNorm` and `nn.RMSNorm` never declare `weight` in the class; they set it in `__init__`
(`self.weight = Parameter(...)`). So the fork falls back to `Module.__getattr__`, and anything
read off it loses the `int`:

```python
model.ln_f  # nn.LayerNorm | nn.RMSNorm (from make_norm)
model.ln_f.weight  # Tensor | Module
E = model.ln_f.weight.shape[0]  # int | Tensor | Any: not a size
resid = rows.new_empty(C, len(rows) * T, E)  # plain Tensor; needs int(...) around E
```

**Proposal:** type an attribute from its `self.x = Parameter(...)` / `nn.Module(...)`
assignment in `__init__` before falling back to `__getattr__`, so `model.ln_f.weight` is
`Tensor` and `.shape[0]` is `int`. The `int(...)` workaround then goes away.
