# Pending

## Tensor shapes: written comments vs worked-out shapes

A written shape comment still has value when the fork can work the shape out: it documents the shape for anyone
reading without the fork (GitHub, a plain editor, a reviewer). The risk is drift, and (2) removes it, since every
written comment gets checked. With (2), writing everything out becomes a safe workflow, and
`reportRedundantShapeComment` becomes an optional cleanup rather than a recommendation.

### 0. Quick fix for redundant shape comments

On a comment `reportRedundantShapeComment` flags (or the editor toggle strikes through):

- **Remove the shape, keep the rest:** `# [B, T, V]; == logp[-1] without maps` becomes `# == logp[-1] without
  maps`. A comment that's only the shape goes entirely, with the spaces before the `#`.
- **Turn it into a marker:** `# [?]`, plus any trailing text, so the line still shows the shape and it stays current.
- **Apply to all in the file.**

Where it would live: a code action provider in my-vscode-extension on the ranges from
`basedpyright.redundantShapeComments` (works whatever the project's config says; preferred), or a quick fix on the
fork's diagnostic (more standard, but needs the rule turned on). The fork already records where the shape ends and
the trailing text starts (`commentEnd`), so the edit is exact.

### 1. Worked-out → written

Write the shape the fork works out into a comment.

- A quick fix on a `# [?]` marker: "Write out `[B, T, V]`", keeping any text after it.
- A quick fix on an assignment with a worked-out shape and no comment: "Add `# [B, T, V]`".
- "Write out all markers in this file."

Open decisions:

- Which lines get offered "add a comment": every tensor assignment (noisy), only `[?]` markers, or only lines
  where the shape changes (reductions, reshapes, indexing), not ops that keep it.
- Separators: copy the source's style, use the file's most common one, or always commas (as the fallback does
  today).
- Computed dims: write `B*T`, `T+1`, `(B*T)` as the fork prints them, or tidy them (drop needless parentheses).
- Tuple targets: `each [S]` when all shapes match, positional when they differ (as the markers do); probably
  settled.
- Functions: also offer writing an `out: [...]` line from the inferred return (useful for `forward`).

### 2. Written vs worked-out mismatch, only when certain

Report a written comment that disagrees with the worked-out shape. The dims are text: `B` in two comments is the same
size only by name, so certainty depends on what differs.

| What differs | Certainty | Example |
|---|---|---|
| Number of dims | certain | written `[B, T]`, worked out `[B, T, 1]`: a missed `keepdim` or `squeeze` |
| A literal number | certain | `[3, B]` vs `[4, B]` |
| Same names, different order | near certain | `[B, T, E]` vs `[T, B, E]`: a missing transpose |
| A name vs a number | likely | `[B, 1]` vs `[B, V]` |
| Different names in the same place | not certain | `[N, T]` vs `[B, T]`: often another name for the same size |

Certainty also depends on where the worked-out shape comes from:

- **Certain:** operations the fork computes exactly. That's ops that keep the shape, int indexing, reductions with
  literal dims, `cat` and `stack`, `@`, `view` with every size given.
- **Weaker:** shapes that rest on a claim: another comment, a docstring `x:` or `out:` line, a dim that
  `expand(C, ...)` names from its argument's text. A mismatch there means two claims disagree. Report it, but point
  at the other one ("line 42 says `[B, T]`") instead of calling this line wrong.
- **Edge case:** literal slices can be shorter at the end (`x[:5]` on a dim of 3).

Open decisions:

- Which rows to report: certain only, certain plus near certain, or all of them at different levels.
- One rule (`reportShapeCommentMismatch`) or two (certain and possible). Default: on as a warning (it catches bugs,
  unlike the redundant check), or off until switched on like that one (`--rule`, the editor toggle).
- Scope beyond trailing comments: an `out:` line vs the function's real return, and **call sites**: an argument's
  shape vs the parameter's documented shape (`[B, T, E]` passed to `x: [B, T]`). Call sites are probably where most
  real bugs in model code are.
- Which shape a variable gets after a mismatch: the written one (as today), or the worked-out one when certain.
