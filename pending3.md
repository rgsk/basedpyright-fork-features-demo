Here's what's still open from today's work (and the bits of yesterday that today touched):

**Checks (nothing is checked against shapes yet)**

1. **Mismatch warning:** a written shape that disagrees with the worked-out one. Today added cases for it:
   - A count that doesn't fit, like `2 * ([B, T, E],)` on a 3-tuple, is silently ignored.
   - A tensor shape on a list, `attn: list[Tensor]  # [B, T, E]`, could say "did you mean `[[B, T, E]]`?".
   - `.append` (or `+=` on a list with a count) of another shape goes unnoticed.
2. **Quick fix for redundant comments:** remove the shape and keep the trailing text, or turn it into `# [?]`. You said "not now" on 11-26.

**Editor** 3. **Accept a marker:** double-click a `# [?]` to turn the shown shape into a written comment, then rename `_` to `C`. 4. **Hover a legend letter** (`E`) to see its `dims:` line. Proposed 11-26, not built.

**Inference** 5. **Empty list from its first `.append`:** `outs = []` then `outs.append(x)` stays `list[Unknown]`, which stock pyright does too. Learning the element from the first append would make `norms, finals = [], []` need no comment. 6. **numpy beyond `reshape`:** `np.zeros(...)` and other `np.*` functions, and iterating an array to get its rows. 7. **Container shapes on parameters:** `xs: list[Tensor],  # [[C]]` on a parameter. Parameters only take tensor shapes today. 8. **Non-builtin dict keys:** `acts = {}  # {Path: [B]}` types the values but leaves the key unknown.

**Offered, not taken** 9. **Bare `list`/`dict` in class fields:** `attn: list  # [[B, T, E]]`. I recommended keeping `list[Tensor]`. 10. **A comment after `)` of a call statement** (`norms.append(...)  # [C]`) read as the argument's comment. I recommended skipping it.

**Waiting on you** 11. **Old `# each [...]` comments that are now ignored:** - asr-final `src/model.py:42` - the three llm files whose migration was reverted: `gated_feed_forward.py`, `logit_lens.py`, `02a_lens_stats.ipynb`

    Should I migrate them or leave them?

12. **The llm repo's uncommitted changes:** `my_hooks.py`, `my_01_residual.ipynb` and `pyright_fork_usage_rules.md`. Yours to commit.

Want me to add these to `pending2.md`?
