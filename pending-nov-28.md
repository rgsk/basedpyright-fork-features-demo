**einops name mismatch warning** (proposed 11-28, after `einops.einsum` support; not built)

An einops pattern name that is also a legend letter, but lands on a dim with a different name, is probably a wrong
layout. Example: §4 of `llm-interp/src/rough.ipynb`, where `z` is `hook_z`'s `[B, T, nh, dh]` but the pattern assumes `[B, nh, T, dh]`:

```python
# z: [B, T, nh, dh]
einops.einsum(z, W_O, 'b nh t dh, nh dh d -> b t d')
#                        ^^ `nh` binds to T
```

With `T == nh` (n_ctx = n_heads = 4) the sizes match, so torch and einops both run it and give wrong numbers.
Only the fork can see it, because the pattern uses the legend's names. With `torch.einsum('bhtd,...')`,
`h` is just a letter and nothing ties it to `nh`.

- **When:** a pattern name equals a legend letter (or its variable: `n_heads` for `nh`) and binds a dim that is a
  *different* legend letter. Example message: "`nh` binds to dim `T` of `z`".
- **Not flagged:**
  - names that aren't legend letters (`src`, `d_in`, `t`, `s`);
  - case differences (`b` on `B`, `d` on `D`; patterns are lowercase);
  - a dim that isn't a plain letter (`3*E`, `_`, `≤T`, a number).
- **Where:** `einops.einsum` and `rearrange` (left side, including group parts that bind directly). Later maybe
  `repeat`/`reduce`.
- **Rule:** a new `reportShapeNameMismatch` (or part of the general mismatch warning in pending2.md item 1). It's
  near-certain by the tiers sketched there: different names in the same spot. The only false positives are
  aliases, and the legend should rule those out.

**Open questions**

- Is lowercase `d` against `dh` a mismatch? Case-insensitive matching makes `d` = `D`, so `d` on a `dh` dim
  would be flagged. That is right for `rough.ipynb` §2 (`nh dh d` is fine, since `d` is on `D`), but a user who
  writes `d` for the head dim gets a warning.
- Should a repeated name binding dims that disagree be flagged too (e.g. `dh` on `dh` in one input and on `D` in
  another)? Today the first input's dim silently wins.
- Default severity: warning (it catches bugs, unlike the redundant check), or off until asked?
