Here's what's still open from this session, roughly by value:

**Parked, discussed**

1. **The mismatch warning:** a written shape that disagrees with the inferred one. This is the biggest one left. We sketched certainty tiers: a different rank or two different numbers is certain; names in a different order is near-certain; `≤B` against `B` is only "possible". Places it could check:
   - trailing comments and `out:` lines;
   - call sites, an argument against a parameter's declared shape;
   - inside a `Sequential`, the exact layer where the chain breaks (e.g. `[..., 3*E]` out, `[..., 4*E]` in).
2. **Several definitions of one legend letter:** `hs = B/ns` on a second line, for when a size is reached two ways. Parked as rare.
3. **Hover on a legend letter:** the cursor on `E` in a shape shows `E = n_embed   embedding size`.

**Proposed, not discussed yet**

4. **Quick fixes in the editor:**
   - turn a `[?]` marker into the written shape;
   - remove a redundant comment, keeping any text after it;
   - "fix all in file" versions of both.
5. **Calls with keyword arguments against a signature comment.** A signature comment's call is skipped entirely if it has any keyword argument. This is why `self.mha(x, x, x, attn_mask=…, need_weights=False)` got no shape: keywords that aren't tensors could just be ignored.
6. ~~**Buffers**~~: done (fork `dev` e86aed5d9), `self.tril` is `Tensor[T, T]`.

**Gaps listed in the README's "Not yet"**

7. Conv, LSTM and `nn.MultiheadAttention` layer signatures.
8. einops `repeat` / `reduce` / `einsum`.
9. `np.ndarray`.
10. Own-line comments in the middle of a body.
11. `self.a, self.b = …  # each [...]` (attribute targets in a tuple).

**Small loose ends**

12. A `ModuleList`'s count goes stale after `.append` / `.extend`. It could be dropped when the fork sees one.
13. `dict_demonstrations.py:47` reveals `Literal['jhi']` where its comment says `str`. It isn't from this work, but the demo comment is wrong.
14. Nothing is pushed: the fork's `dev` and latest-python-features `main` are both ahead of their remotes.

I'd do 1 next. Now that most shapes are inferred, it's what turns written shapes from documentation into checks.
