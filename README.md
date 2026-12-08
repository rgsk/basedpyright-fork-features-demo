# basedpyright-fork-features-demo

*Last updated: 2026-12-08 (fork `dev` at 467948a11).*

Docs and demonstrations for a basedpyright fork, [rgsk/basedpyright (branch `dev`)](https://github.com/rgsk/basedpyright/tree/dev),
that gives each key of a dict or a
`frozendict` (PEP 814), and of PyTorch's `nn.ModuleDict`, its own type, inferred from how the dict is built, and
does the same for the attributes of a `types.SimpleNamespace`. It also keeps PyTorch code typed: calling a module,
`nn.Sequential`, `nn.ModuleList` and `float ** float` no longer give `Any`, and neither do the axes of matplotlib's
`plt.subplots(n, m)`. A tensor's shape comment (`x = f()  # [B, T, E]`) shows on hover as `Tensor[B, T, E]`, and shapes
are worked out from there (`x[-1]`, `x.sum(-1)`, `a == b`, `rows[:, 1:]`, your own functions and modules), and from
where tensors come from: layers (`nn.Linear(n_embed, vocab_size)` maps `[B, T, E]` to `[B, T, V]`), sizes
(`torch.zeros(batch_size, n)`) and einops patterns. So most lines need no comment.
It also fixes a stock bug: VS Code showed no errors in notebooks (`.ipynb`), because the server answered every cell's
diagnostics request with an empty list.

**The rule for the fork: code must never need it.** It only infers; it adds no new syntax. Other checkers see plain
`dict[str, ...]` and `frozendict[str, ...]` types and lose only precision. To declare a shape, use a class
(`TypedDict`, `NamedTuple`, `dataclass`), which every checker understands.

| Demo file | What it shows | Intended errors |
|---|---|---|
| [frozendict_demonstrations.py](demonstrations/frozendict_demonstrations.py) | frozendicts: exact shapes, typo'd keys are errors | 3 |
| [dict_demonstrations.py](demonstrations/dict_demonstrations.py) | plain dicts remember their keys; writes update them | 2 |
| [simplenamespace_demonstrations.py](demonstrations/simplenamespace_demonstrations.py) | `SimpleNamespace` remembers its attributes; typos are errors; fits Protocols | 6 |
| [ml_demonstrations.py](demonstrations/ml_demonstrations.py) | PyTorch: module calls, `Sequential`, `ModuleList`, `ModuleDict`, `float ** float` | 5 |
| [shape_demonstrations.py](demonstrations/shape_demonstrations.py) | PyTorch: a shape comment (`# [B, T, E]`) shows on hover as `Tensor[B, T, E]`; shapes worked out from operations, functions and module calls; lists, dicts and tuples of tensors (`# [[B, T, E]]`, `# {str: [B, T, E]}`), unknown sizes `_`, argument comments, numpy arrays | 0 |
| [layer_shape_demonstrations.py](demonstrations/layer_shape_demonstrations.py) | PyTorch: shapes from layers (`nn.Linear`, `nn.Embedding`, `nn.Sequential`), sizes, einops and slices, with a `dims:` legend in the docstring; layer parameters (`lm_head.weight`), `-> Tensor` properties, return shapes | 0 |
| [matplotlib_demonstrations.ipynb](demonstrations/matplotlib_demonstrations.ipynb) | matplotlib: the axes of `plt.subplots(n, m)` are `Axes`, not `Any` (a notebook, with its plots) | 2 |

Each `reveal_type(...)` line has the checker's result in a comment, each intended error is marked, and every file
runs as-is (`ml_demonstrations.py` needs torch, the notebook matplotlib: both dev dependencies here). [scratch/](scratch/) holds the
playground files and notebooks the features were tried out in; they aren't kept tidy.

## frozendict with per-key types

Stock basedpyright types `frozendict(name='rahul', age=27)` as `frozendict[str, str | int]`, so every key reads as
`str | int`. A frozendict can't change after it's built, so the fork records each key's own type (its *shape*) and
uses it everywhere. The keys are exact: a frozendict has exactly the keys in its shape.

| Feature | Example | Section in `frozendict_demonstrations.py` |
|---|---|---|
| Per-key types | `user['age']` is `int`, `user['name']` is `str` | Works today |
| Typo'd keys are errors | `user['nme']`: *Could not access item in frozendict* | Works today |
| Key completion | typing `user[` offers `"name"`, `"age"` | Works today |
| Key hover | hovering `'name'` in `user['name']` shows `(key) name: str`, as for a TypedDict key | Works today |
| Go to definition on keys | ctrl+click `'name'` in `user['name']` jumps to where the key was added (`name=`, `{'name': ...}`, `fromkeys`, either side of a `\|`) | (try it in the editor) |
| Keys coloured as properties | known keys get their own colour (see Setup); a typo'd key stays string-coloured | (try it in the editor) |
| Shapes print as types | errors, `reveal_type`: `frozendict[{'name': str, 'age': int}]`, also nested; hover shows one key per line | Works today |
| Inferred return types keep the shape | `def make(): return frozendict(...)` | Works today |
| Merging keeps the shape | `a \| b`, `a \| {...}`, `a \|= b`, `frozendict(a, k=v)`, `frozendict({**a, ...})`, `frozendict(**a, ...)` | Merging keeps the shape |
| `.get()` and `.copy()` | `.get('age')` is `int`; `.get('nme')` is `None` (no error); `.copy()` keeps the shape | .get() and .copy() |
| `**` unpacking | `greet(**user)` checks each key against its own parameter, also against `**kwargs: Unpack[TD]` | Like a TypedDict |
| `match` patterns | `case {'age': v}` gives `v: int` | Like a TypedDict |
| Narrowing by key | `if 'radius' in shape:` narrows a union of shapes | Like a TypedDict |
| `fromkeys` | `frozendict.fromkeys(['lr', 'momentum'], 0.0)` is `{'lr': float, 'momentum': float}` | fromkeys |

A declared return type bounds the shape instead of erasing it: `def f() -> frozendict[str, int]` returning
`frozendict(a=1)` gives callers `frozendict[{'a': int}]`, so `f()['b']` is an error (see the dict section).

### Python < 3.15: the `frozendict` package

Before 3.15 there's no built-in `frozendict`, but the [frozendict](https://pypi.org/project/frozendict/) package on
PyPI provides one (`from frozendict import frozendict`). The fork treats it like the built-in, so everything above
works with it.

Only what the built-in also has gets per-key types, so moving to 3.15 later just means dropping the import. The
package's own `.set()` and `.delete()` keep its stub's plain types; use `user | {'key': value}` instead of `.set()`.
`~/Documents/codes/ml/dream-robot` (Python 3.14) uses it: see `rough/scratch.py` there.

## dict: the keys the checker has seen

A dict can change, so its shape can't be exact. The fork uses one rule:

> A dict literal remembers its keys. Writes in the same function update that memory. A function reading a global
> dict sees the keys of the code (and notebook cells) above it. Wherever the checker can't follow the dict, it is a
> plain `dict[str, ...]`, as today.

| Feature | Example | Section in `dict_demonstrations.py` |
|---|---|---|
| Per-key types, also nested | `user['age']` is `int`, `user['details']['sex']` is `str`; `dict(lr=1e-3)` too | A dict literal remembers its keys |
| Shapes print as types | hover on `user`: `dict[{'name': str, 'age': int}]`, one key per line | A dict literal remembers its keys |
| Writes update the shape | `user['name'] = 2` changes the key's type, `user['joker'] = ...` adds a key, `del` removes one | Writes in the same function |
| Methods with literal keys | `.update(k=v)`, `.update({...})`, `\|=`, `.pop('k')`, `.setdefault(...)`, `.clear()`; `.get()`, `.copy()`, `{**d}`, `d \| {...}` keep it | Writes in the same function |
| `.update()` works like `\|=` | `user = {'name': 'rahul'}; user.update({'b': 20})` is `dict[{'name': str, 'b': int}]`, no error (stock pyright rejects the `int`); a declared `user: dict[str, str]` keeps the error | (try it in the editor) |
| Dict comprehensions over known keys | `{s: f(s) for s in rows}` (also `rows.keys()`, `k, v in rows.items()`, `['a', 'b']`, `[('a', x), ('b', y)]`) has `rows`' keys, each with the value's type; with an `if` clause it's plain | A dict comprehension over known keys |
| `dict(zip(keys, values))` | `dict(zip(('name', 'age'), load_person()))` with `load_person() -> tuple[str, int]` is `dict[{'name': str, 'age': int}]`, paired by position (`frozendict(zip(...))` too). Keys written in the call, values a fixed-length tuple of the same length; keys from a variable, or values of unknown length (a list), stay plain | dict(zip(keys, values)) |
| Branches | after an `if`, a key keeps every type it can have; a key set in one branch only is forgotten | Branches |
| Keys the checker can't read | `scores[subject] = 100` forgets every key | Unknown keys |
| Inferred return types keep the shape | `def make(): d = {...}; ...; return d` | Inferred return types |
| Return annotations bound the shape | `-> dict[str, float]` returning `{'lr': 1}` gives callers `dict[{'lr': float}]` (each key gets the declared value type); a bare `-> dict`, `dict[str, Any]` or `dict[str, object]` keeps the inferred value types. Also through `Callable[P, R]` decorators, on methods, and inside the annotation (`-> list[dict]`, `dict[str, dict]`, `dict | None`, `tuple[dict, int]`). A key or value that doesn't fit, or returns with different keys, keep the declared type; returns are still checked against it | A dict return annotation bounds the shape |
| Across notebook cells | a later cell sees the keys at the end of the cells before it, writes in between included (cells run in order) | (try it in a notebook) |
| Globals read in a function | have the keys of the code and cells above the function (read top to bottom, as a notebook is: an assignment below doesn't count) | A global read in a function |
| Dicts in lists, tuples and dict values | `rows = [summarize(l) for l in runs]` is `list[dict[{'best': float, ...}]]`, `rows[0]['best']` is `float`; `{name: summarize(l) for ...}` and `(d, 1)[0]` too. Still accepted wherever the plain type is (a `list[dict[str, float]]` parameter) | Dicts in a list |
| Writes through the list make them plain | `rows[i]['k'] = v`, `del rows[i]['k']`, `rows[i].update(...)`, `rows.append(...)`, `rows[i] = ...`: the checker can't tell which dict changed. Through literal keys (`by['x']['a'] = v`) only that dict's keys change | Dicts in a list |
| Plain where it can't follow | attributes (`self.cfg`) | Where the checker can't follow |
| Filled key by key | `d = {}; d['env'] = 22` is `dict[{'env': int}]` (a declared `d: dict[str, int] = {}` keeps its type) | (try it in the editor) |
| Key completion | typing `user[` offers the keys, also for `make()[` | (try it in the editor) |
| Go to definition on keys | ctrl+click `'sex'` in `prb['sex']` jumps to where the key was first added (literal, keyword, adding write, `setdefault`, `\|`), also across notebook cells | (try it in the editor) |
| Keys coloured as properties | known keys (also TypedDict keys) are coloured like attributes; a typo'd key stays string-coloured | (try it in the editor) |

It never adds errors by itself: an unknown key reads as today's type, and writes are checked against the dict's
value type, as today. The only new errors come from precise reads, like `user['age'].upper()` on an `int`.

**Known hole**, the same one pyright accepts for `d['k'] = v` narrowing: a call that changes the dict, like
`rename(user)` or `user.update(other)` through an alias, isn't seen, so the shape can be stale. So is a write
through a loop variable: after `for r in rows: r['loss'] = 'n/a'`, `rows[0]['loss']` still reads as `float`.

## PyTorch: modules keep their types

Stock basedpyright loses most types in PyTorch code. torch declares `nn.Module.__call__` as
`Callable[..., Any]`, leaves `Sequential.forward` unannotated, and types `ModuleList` items as `Module`; typeshed
types `float ** float` as `Any`. So `layer(x)`, `mlp(x)`, `blocks[0]` and `d ** -0.5`, and everything computed from
them, are `Any`: no completion, no errors. The fork:

```python
layer = nn.Linear(4, 8)
layer(x)                     # Tensor            (stock: Any)
mlp = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 4))
mlp(x)                       # Tensor            (stock: Any)
blocks = nn.ModuleList([Block(4) for _ in range(3)])
blocks[0]                    # Block             (stock: Module)
q @ k.transpose(-1, -2) * head_size**-0.5   # Tensor   (stock: Any)
```

| Feature | Example | Section in `ml_demonstrations.py` |
|---|---|---|
| Calling a module uses its `forward` | `Linear(3, 4)(x)` is `Tensor`; your own `forward`'s parameters and return type are checked and used; hover on `layer` in `layer(x)` shows `def layer(input: Tensor) -> Tensor`. A class with its own `__call__` keeps it; a module without its own `forward` stays `Any` | Calling a module |
| `Sequential` remembers its modules | `Sequential[Linear, GELU, Linear]` (shortened: each built-in layer also prints its signature, `Linear([..., 4]) -> [..., 16]`, see [shapes from layers](#pytorch-shapes-from-layers-sizes-and-einops)); a call passes the argument through each module's call in turn (nested `Sequential`s and your own modules too); hover shows the first module's parameters and the chain's return type. If a module can't take what the one before returns, it's `Unknown`, as today. Built from a list (`nn.Sequential(*layers)`, or a plain `-> nn.Sequential`), the modules can't be seen, so a call gives back the argument's type: `Tensor` in, `Tensor` out (a guess: wrong only if the last module returns something else, like a `dict`) | Sequential remembers its modules |
| `ModuleList` remembers its module type | `ModuleList[Block]`: `for b in blocks`, `blocks[0]`, `zip`/`enumerate`/`list(...)` give `Block`, a slice keeps `ModuleList[Block]`; from `list[nn.Module]` it's `ModuleList[Module]`. Built from `[Block() for _ in range(n_layer)]` or a written list, it also remembers how many: `ModuleList[n_layer * Block]` (`ModuleList[2 * Block]`; a slice drops the count), hover shows each module's call (`ModuleList[nh * Head(x: Tensor[B, T, E]) -> Tensor[B, T, hs]]`), and `torch.cat([h(x) for h in heads], dim=-1)` multiplies by it | ModuleList remembers its module type |
| Methods that return self keep them | `.to(dev)`, `.cuda()`, `.train()`, ... (declared `-> Self`) | Sequential remembers its modules |
| Attributes keep them | `self.blocks = nn.ModuleList([...])` in `__init__` is `ModuleList[Block]` in `forward`, so `self.video: list[Block] = nn.ModuleList(...)` (an error anyway: a `ModuleList` isn't a `list`) isn't needed. A `ModuleDict` attribute is still plain (see roadmap.md) | Inside a model |
| Return annotations keep them | `def make_backbone() -> nn.Sequential:` returning `nn.Sequential(...)` gives callers its modules; `-> nn.ModuleList` and `-> nn.ModuleDict` too. Bodies that build different ones, or ones the checker can't see (`nn.Sequential(*layers)`), keep the plain annotation | A return annotation keeps what the body builds |
| Different modules are different types | `Sequential[Linear] \| Sequential[ReLU]` keeps both, like dicts with different keys | (in the fork's tests) |
| `float ** float` is `float` | `head_size ** -0.5`, `32 ** 0.5`, `x ** y`, `pow(x, 0.5)`, `x **= 0.5` are `float` (stock: `Any`), so `scores = q @ k.T * head_size**-0.5` stays a `Tensor`. Literal numbers that make a complex number give `complex` (`(-8) ** 0.5`), and `(-8) ** 2.0` is `float` (stock: `complex`) | float ** float is float |

What stays as today: `int ** int` with a non-literal exponent is `Any` (it's an `int` or a `float` depending on
the exponent's sign). **Known holes:** a non-literal negative base with a fractional exponent is typed `float`
although it gives a `complex` at runtime; modules added after construction (`mlp.append(...)`,
`blocks.extend(...)`) aren't seen, so the remembered modules can be stale; and a typo'd attribute on a module
(`blocks[0].prj`) is never an error, in stock either, because `nn.Module` defines `__getattr__`.

### nn.ModuleDict

Stock basedpyright types every read of a `ModuleDict` as `Module`, because that's what its `__getitem__` declares.
The fork gives a `ModuleDict` built from a dict with literal keys the same per-key shape:

```python
core = nn.ModuleDict(dict(tau=nn.Linear(1, D), body=nn.TransformerEncoder(layer, num_layers=4))).to(dev)
core['body']   # TransformerEncoder
core['bdy']    # error: Could not access item in ModuleDict
```

| Feature | Example |
|---|---|
| Built from a dict | `nn.ModuleDict(dict(k=v, ...))`, `nn.ModuleDict({'k': v, ...})`, or a dict variable that has a shape |
| Shapes print as types | `ModuleDict[{'tau': Linear, 'body': TransformerEncoder}]` (shortened: `Linear` prints with its signature, `Linear([..., 1]) -> [..., D]`) |
| Methods that return self keep it | `.to(...)`, `.cuda()`, `.cpu()`, `.train()`, `.eval()`, `.requires_grad_()` and chains of them (torch declares them `-> Self`), also `copy.deepcopy(core)` |
| Typo'd keys are errors | `core['bdy']`; a key that isn't a literal reads as `Module`, as today |
| `.update()` adds keys | `enc.update(dict(film=nn.Linear(8, 256)))` makes `enc['film']` a `Linear` (its only way to add keys: no `\|=`) |
| Other writes make it plain | `core['x'] = ...`, `del core['x']`, `.update()` with unknown keys, `.pop()`, `.clear()`, `.add_module()`, `.register_module()`: from there on it's a plain `ModuleDict` and reads are `Module` |
| Like a dict elsewhere | key completion, key hover, inferred return types, a `-> nn.ModuleDict` return annotation, notebook cells and globals read in a function work; attributes (`self.core`) are plain |

Two rules differ from a dict's, so that a missing key can be an error:

- **Any write the checker sees makes it plain** (except `.update()` with known keys), instead of updating the shape. With an updated shape, a key added in
  only one branch of an `if` would be forgotten, and reading it afterwards would be a false error. Two branches that
  build ModuleDicts with different keys make it plain too.
- **Inside a function, a missing key isn't an error.** Code that runs before the call may have added it, so
  `enc['not_yet']` in a function reads as `Module`, as today.
- **Known hole:** a key added where the checker can't see it (through an alias, `add_head(core)`, or `core.x = ...`)
  is reported as missing although it works at runtime. With a dict, the same hole only leaves the shape stale.

Only `torch.nn.ModuleDict` itself gets a shape, not its subclasses. `nn.ParameterDict` is left alone: its stub takes
and returns `Any`, and at runtime it wraps plain tensors in `Parameter`, so the argument types would be wrong.
`~/Documents/codes/ml/dream-robot/rough/dino_parts.py` uses it (`student`, and `teacher` made from it with
`copy.deepcopy(...).requires_grad_(False)`).

## matplotlib: the axes of plt.subplots(n, m)

matplotlib types `fig, axes = plt.subplots(3, 1)` as `tuple[Figure, Any]`: `axes` is a numpy array of `Axes`, and
numpy's types can't say what an object array holds. So `axes[0]`, `for ax in axes` and every `ax.set_title(...)` after
them are `Any`. The rest of matplotlib is already typed (`plt.subplots()` with no grid, `ax.plot`, `ax.imshow`,
`fig.add_subplot`, ...), so this is the one gap. When the call says the grid's shape, the fork types the array:

```python
fig, axes = plt.subplots(3, 1)       # axes: ndarray[Axes, ndim=1]   (stock: Any)
axes[0]                              # Axes                          (stock: Any)
fig, grid = plt.subplots(2, 3)       # grid: ndarray[Axes, ndim=2]
grid[0, 1]                           # Axes
plt.subplots(1, len(pics), squeeze=False)   # ndarray[Axes, ndim=2], whatever the sizes
```

| Feature | Example |
|---|---|
| The shape comes from the call | Literal `nrows` and `ncols`: numpy drops the dimensions of size 1, so `(3, 1)` is 1-D and `(2, 3)` is 2-D. `squeeze=False` is always 2-D. `fig.subplots(...)` too |
| Reading one plot gives `Axes` | `axes[0]`, `grid[0, 1]`, `grid[0][1]`, `axes.flat[2]`; `grid[0]` and `grid[:, 0]` are 1-D arrays of `Axes` |
| Iterating gives `Axes` | `for ax in axes`, `zip(axes, pics)`, `enumerate(grid.flat)`, `fig, (top, bottom) = plt.subplots(2, 1)`; `for row in grid` gives 1-D arrays |
| Flattening keeps it | `.flat` is `flatiter[Axes]`; `.ravel()` and `.flatten()` are `ndarray[Axes, ndim=1]`; `.tolist()` is `list[Axes]` or `list[list[Axes]]` |
| Errors stock misses | `axes[0].set_titel(...)` (no such method), `axes[1].set_xlim(0, 'ten')` |

What stays as today: sizes that aren't literal numbers with the default `squeeze=True` (`plt.subplots(3, n)` is
1-D or 2-D depending on `n`, and a single `Axes` when every size is 1), so pass `squeeze=False` there; a `squeeze`
that isn't a literal; and anything else on the array (`.shape`, `.T`, `.reshape(...)`). `ndarray[Axes, ndim=1]` is
display only, not valid in annotations. The fork code is one file (`matplotlibAxes.ts`) plus a few calls into it.

## PyTorch: tensor shapes, from comments and operations

ML code writes a tensor's shape in a comment on the line that makes it, but stock basedpyright's hover says only
`Tensor`. The fork reads the comment:

```python
rows = val_rows(B, T=T)        # [B, T+1]
x, y = rows[:, :-1], rows[:, 1:]               # Tensor[B, T] each: worked out, no comment
logp = lens.logits.log_softmax(-1)             # Tensor[C, B, T, V]   (stock: Tensor)
top = logp[-1].argmax(-1, keepdim=True)        # Tensor long[B, T, 1]
hits = logp.argmax(-1, keepdim=True) == top    # Tensor bool[C, B, T, 1]
```

**The rule:** a comment that starts with a bracket, after an assignment or a variable annotation, gives the tensors on
that line a shape: the text inside the brackets. Spaces or commas, `C-1`, `(B*T)`, `B=4` all read, so both
`# [C B T V]` and `# [B, T, C, H, W]` work; text after the `]` is ignored. Shapes print in the project's style, which
the fork needs to show any: `shapeSeparator = "comma"` (`[B, T]`) or `"space"` (`[B T]`) in `[tool.basedpyright]`.

| Feature | Example |
|---|---|
| An assignment line | `top = ...  # [B, T, 1]: the guess at each position` gives `Tensor[B, T, 1]`; `# []` is a 0-d tensor |
| Markers: `# [?]` | type `# [?]` and the shape is written in for you: in VS Code, typing the `?` replaces the marker with the shape the fork works out, as if you typed it (`top = ...  # [?] the guess` becomes `# long[B, T, 1] the guess`; one undo brings the `[?]` back). A `[?]` the fork can't work out stays `[?]`, so one left in the code is a place the fork can't follow. Markers not typed (pasted, older code) fill with the save action `source.fillShapes` (`"editor.codeActionsOnSave": {"source.fillShapes": "explicit"}`) or `basedpyright --shapes --fill <files>`, notebooks included. A marker gives no shape of its own (`?`, not `[]`: typing `[` gets the `]` for free, so only the `?` says a shape was asked for). The fork's server answers `basedpyright.fillShapes` with the edits; my-vscode-extension (a personal extension) applies them. Markers used to show the shape drawn on screen without writing it; dropped, as a drawn shape looked like a written one |
| A statement over several lines | the comment after its closing `)`: `)  # [C B T]` |
| Several names | `x, y = rows[:, :-1], rows[:, 1:]  # each [B, T]` gives both `Tensor[B, T]`; `# [B, T+1], [B, T]` gives one shape per name, left to right (nested tuples flattened; a count that doesn't match gives nothing). A plain `# [B T]` on several names gives none: `each` says it's every one's. Both also reach names unpacked from a generator or a list: `q, k, v = (f(t) for t in qkv)  # each [B, nh, T, hs]`; with lists, `agree, kl = [], []  # each [[C]]`. A name holding a container takes a container spec: `logits, cache = model(x)  # [B, T, V], [[B, T, E]]`. A generator's elements keep their shapes without a comment (unlike a list's, nothing can be added later) |
| Fields | `logits: Tensor  # [C, B, T, V]` in a Protocol or class shows through `lens.logits`; `self.w = nn.Parameter(...)  # [E, E]` is `Parameter[E, E]` |
| Lists, dicts and tuples | a container's comment is written the way Python writes the value. `attn: list[Tensor]  # [[B, T, E]]` is `list[Tensor[B, T, E]]` (also for `Sequence`, `Iterator`, sets), so `cache.attn[0]`, `cache.attn[1:]`, `for a in cache.attn` and `zip(cache.attn, cache.ffn)` keep the shape. A count, `L * [[B, T, E]]` (or `[[B, T, E]] * L`), prints `list[L * Tensor[B, T, E]]` and makes `torch.stack(cache.attn)` `[L, B, T, E]`. `acts: dict[str, Tensor] = {}  # {str: [B, T, E]}` shapes a dict's values (`acts["embed"]`, `acts.get(k)`, `.values()`; the key is for the reader). A tuple is `each [B, T]` (every element, any length: `chunks = h.chunk(4, dim=-1)  # each [B, T, E/4]`) or `[B], [T]` (one per element; inside another container it takes parens, `[([B], [T])]`). `each` is for tuples only: a list's elements are `[[B, T]]`. An empty list or dict takes its types from the comment, as a parameter's comment makes it a `Tensor`: `norms = []  # [[C]]` is `list[Tensor[C]]`, `acts = {}  # {str: [B, T, E]}` is `dict[str, Tensor[B, T, E]]` (the key a builtin: `str`, `int`, ...), and `norms, finals = [], []  # [[C]], [[]]` does two (when the file imports torch). A dict with known keys shapes each value. A plain `[B, T, E]` is always a tensor and never reaches into a container. Without a comment, a list, set or dict built from tensors of one shape keeps it, as its element type is fixed by its first contents: `parts = [cache.embed]; parts += [a, f]` is `list[Tensor[B, T, E]]`. Tensors of different shapes in one display, or `+`/`+=` with another shape, give none (`.append` of another shape isn't noticed: nothing is checked) |
| Arguments | a comment at the end of an argument's line shapes that argument: `stack=torch.stack(parts),  # [C, B, T, E]` inside `SimpleNamespace(...)` or `dict(...)` gives that entry the shape. Only a comma may come between the argument and the `#`; `# [?]` works there too |
| Parameters | a line `t: [C]` in the docstring, or in a comment at the top of the body (`# t: [C]`, before the first statement), gives `t` its shape, inside the body and in the signature (`(t: Tensor[C]) -> ...`). Several names share one shape: `# right, wrong: long[B]` (all must be parameters; `each` is allowed, not needed). An unannotated parameter becomes a `Tensor` of that shape (`def forward(self, x, cond=None):` with `# x: [B, T, E]`; a `None` default gives `Tensor[...] \| None`), when the file imports torch. `x: [B, T, C] or [B, T-1, C]` isn't one shape and gives nothing. The shape is the first value's: `idx = torch.cat([idx, nxt], dim=1)  # [B, T+1]` reassigns it. In a signature with one parameter per line, a comment at the end of the parameter's line does the same, and wins: `x: Tensor,  # [B, T]` |
| Return shapes | `out: [B, T, V]` (or `returns:`) in the docstring or top comments gives the return value that shape, also `out: x, y each [B, T]` (names first: one shape for both, `out: each [B, T]` without names), and `out: x, y [B, T+1], [B, T]` for a tuple. Without one, your own function's result keeps the shapes worked out in its body: `return x.to(device), y.to(device)` gives callers `tuple[Tensor[B, T], Tensor[B, T]]`. A `-> Tensor` or `-> tuple[Tensor, Tensor]` annotation bounds the shape instead of erasing it, as for dicts; a generic one (`-> T`) and library functions give a plain `Tensor`. At a call, names beat numbers: a name passed replaces the callee's, a number doesn't. `val_rows(B, T=T)` of `def val_rows(n: int, T: int = 512)` returning `long[n, T+1]` is `long[B, T+1]`; `val_rows(2, T=6)` stays `long[n, T+1]`, and hovering `val_rows` in that call shows what the names were bound to: `(call) val_rows(2, T=6) -> Tensor long[n, T+1]  # n=2, T=6` (a name that replaced one is written the same way: `# n=batch`). An `int` parameter's name becomes the size passed when that's a name or arithmetic on names (`T=blk - 1` gives `blk`); one left to its default, or passed anything else (`xs[0]`), keeps its name. A tensor argument binds its parameter's dims too, also through a module's call to `forward`: `run_with_cache(model, rows[i : i + batch, :-1])` with `idx: long[B, T]` makes `B` `≤batch`; `model(torch.zeros(2, 3))` stays `[B, T, V]` (`# B=2, T=3` on the call line), `model(xs)` with `xs: [N, S]` is `[N, S, V]`; a name two arguments size differently keeps its name. `...` takes the dims the argument has there: `logit_lens(model, resid)` of `resid: [..., D]` returning `[..., V]` is `[B, T, V]` for a `[B, T, D]`, and the call line shows `# ...=[B, T]`. A class the function declares it returns (`-> Cache`) reads its fields with these sizes: `cache.logits` (`logits: Tensor  # [B, T, V]` in `Cache`) is `Tensor[≤batch, T, V]`. That takes the class's letters to mean the function's, the way they're usually written. A comment after the signature's colon (`) -> Tensor:  # [B, T, V]`) wins over an `out:` line; a comment after a `return` (`return x  # [B, T]`) shapes what that return gives. `# [?]` works in all three places: after a `return` it shows that return's shape, after the signature or in `out: [?]` the one all returns agree on (names may come first: `# out: x, y [?]`; all the same fills in as `each [B, T]`) |
| Module calls | `model(x)` runs `forward`, so it has `forward`'s shape: with `out: [B, T, V]` there, `logits = model(x)` is `Tensor[B, T, V]`, and `x = block(x)` in a loop over blocks keeps its shape. Hovering `model` in the call shows `(call) model(Tensor[B, T]) -> Tensor[B, T, V]` above `def model(idx: Tensor[B, T]) -> Tensor[B, T, V]`, also when `model` is a parameter. Built-in layers (`nn.Linear`, `nn.Embedding`) have shapes from their arguments: see the next section |
| The shape travels | copies (`same = logp`), later lines, reassignments (each use shows the shape at that point), globals read in a function, tuples, and dict keys keep it |
| Ops that keep the shape | `x.exp()`, `x.float()`, `x.log_softmax(-1)`, `x.detach()`, `x.to(...)`, `-x`, `x * 2`, `x += 1`, `torch.exp(x)`, `F.gelu(x)`, `torch.zeros_like(x)` |
| Indexing | an int drops a dim (`logp[-1]`), `None` adds a 1 (`y[..., None]`), `...` stands for the rest, slices with int bounds work out sizes (`rows[:, :-1]` of `[B, T+1]` is `[B, T]`, `p[1:]` is `[C-1, ...]`). A bound that's a name or an expression gives an at-most size, since the slice is shorter at the end: `xs[i : i + n]` and `xs[:n]` are `[≤n, ...]`, `xs[i:]` is `[≤N, ...]`, `xs[a:b]` is `≤(b-a)`; a negative bound gives a plain `Tensor`. `≤B` broadcast with `B` is `≤B`; `<=B` in a comment reads as `≤B`. Iterating a tensor gives its rows: `for t in qkv` over `[3, B, T, E]` is `[B, T, E]`, and so do `zip`, `enumerate`, `reversed`, `iter`, `list` and `sorted` over one: `for name, l, p in zip(names, logits, probs)` with `[C, V]` tensors gives `l, p: Tensor[V]` (stock and before: `Tensor`) |
| Indexing with tensors | index tensors pick entries in pairs, like `zip`: their shapes broadcast and take the place of the dims they index. With `q: long[N]`, `pat[..., q, q - N + 1]` on `[L, B, H, T, T]` is `[L, B, H, N]` (stock and before: `Tensor`), `pat[..., q[:, None], q]` is `[L, B, H, N, N]`. Ints beside them join in, and when a slice, `...` or `None` sits between them their dims go first, as in torch: `x[0, :, q]` of `[C, B, V]` is `[N, B]`. A mask counts as `_` over the dims it covers |
| Reductions | `x.sum(-1)`, `x.mean((1, 2))`, `x.argmax(-1, keepdim=True)`, `x.sum()` is `Tensor[]`; `x.norm(dim=-1)` and `torch.norm(x, p, dim)` (the dim comes second; `Tensor.norm`'s unannotated `Any \| Tensor` result gets the shape too); `F.kl_div(..., reduction="none")` keeps the input's shape, the default reduction gives `Tensor[]` |
| Two tensors at once | `probs, ids = x.topk(5)` on `[B, V]` gives `Tensor[B, 5]` and `Tensor long[B, 5]`, also as `x.topk(5).indices` and `x.topk(5)[1]`; the same for `sort`, `max(dim)`, `min(dim)`, `median(dim)`, `mode`, `kthvalue`, `cummax`, `cummin`, `aminmax` and their `torch.` functions |
| Broadcasting | two shapes lined up from the right, where a 1 or a missing dim takes the other's: `[C, B, T, 1] == [B, T, 1]` is `[C, B, T, 1]` |
| Reshaping | `expand(C, -1, -1)` (the new dim is named by the argument's text), `expand_as`, `gather` (the index's shape), `squeeze`, `unsqueeze`, `view`/`reshape` (one `-1` takes what the other sizes leave: `[B, T, V].reshape(B * T, -1)` is `[B*T, V]`; with every size given, the source's shape isn't needed), `flatten` (`B*T`), `transpose`, `permute`, `.T`, `x @ y`, `diagonal(offset, dim1, dim2)` (both dims go, the diagonal's length comes last: `[L, B, H, T, T].diagonal(-1, -2, -1)` is `[L, B, H, T-1]`; two differently named dims give `_`), `torch.cat` (sizes add: `1 + (C-1)` is `C`), `torch.stack` (also over a comprehension: `torch.stack([d[i : i + T] for i in ix])` with `ix` of `[B]` is `[B, ≤T]`), `multinomial(probs, num_samples=1)` (`[B, V]` gives `[B, 1]`), `F.scaled_dot_product_attention` (the query's dims with the value's last). A result whose source has 0 or 1 dims prints with commas. `3E` in a comment means `3*E` |
| Unknown sizes: `_` | a size that can't be known keeps the other dims as `_`: `torch.stack(parts)` of a list of `[B, T, E]` is `[_, B, T, E]` (`torch.cat(parts)` `[_, T, E]`; a tuple of known length counts: `[2, B, T, E]`), `x[mask]` with a `bool[B, T]` mask on `[B, T, E]` is `[_, E]`, `masked_select` `[_]`, `nonzero()` `long[_, 2]`, a `-1` that can't be worked out `view(-1, 2)` is `[_, 2]`. Anything worked out from `_` is `_`, reducing over it removes it (`stack.sum(0)` is `[B, T, E]`), it broadcasts to a known size, and two `_` are never the same size. A written `# [C, B, T, E]` wins; its `C` is unverified, not a mismatch |
| Sizes read off a tensor | `len(W)`, `W.shape[0]`, `W.size(-1)` as a size are that dim of `W`'s shape, also inside arithmetic: with `W: [V, E]` and `d: long[N]`, `torch.arange(len(W))` is `Tensor long[V]` (before: `long[len(W)]`), `torch.zeros(W.shape[-1], len(d) - 4)` is `[E, N-4]` |
| Hovering an attribute | `T` in `W.T` (also `mT`, `grad`, `data`) shows the access's shape, `(constant) T: Tensor[E, V]`, not the attribute's declared `Tensor`; `shape` in `resid.shape` shows `(variable) shape: Size[C, P, E]` |
| Hovering a call | the call goes on top, what goes in and what it gives, as for an operator: `(call) Tensor[C, B, T, V].gather(-1, Tensor long[C, B, T, 1]) -> Tensor[C, B, T, 1]`, `(call) len(Tensor long[n, T + 1]) -> n`. A tensor shows its type, a list or tuple written in the call its elements (`torch.cat([Tensor[1], Tensor[C-1]]) -> Tensor[C]`), anything else as written (`-1`, `keepdim=True`, `batch_size=batch_size`), and only the arguments passed. The call goes one parameter per line, like the def below it, when it fills more than one parameter (as the def wraps when it has more than one) or is wider than the hover (80 characters), so a shape is never broken across lines; what fills `*size` is one parameter and stays together: `expand(C, -1, -1, -1)`. The def below is the function's own signature: `def softmax(dim: int, ...) -> Tensor` for torch (before, it showed this call's shape as its return), your own function's comments' shapes for yours. Functions, methods and module calls (`model(Tensor[B, T]) -> Tensor[B, T, V]`) get it; calls with no shapes in them keep the plain hover |
| Hovering a Protocol | your own `Protocol` lists its fields with their shapes, as a dataclass's hover lists its constructor's: `class LensStats(Protocol):` then `agree: Tensor[C]` one per line (before: `class LensStats()`) |
| Hovering a subscript or operator | the `[` or `]` of a subscript (or a space inside it) shows the operand, the subscript and the result: `(index) Tensor[C, B, T, E][:, 0, -1] -> Tensor[C, E]`; an operator shows both sides: `(operator) Tensor[C-1, B, T] > Tensor[C-1, B, T] -> Tensor bool[C-1, B, T]`, `(operator) Tensor[B, T, E] @ Tensor[E, V] -> Tensor[B, T, V]`. For anything that isn't a tensor or array, the hover stays basedpyright's (the dunder method that runs) |
| numpy arrays | `np.ndarray` takes shapes like a tensor, printed with its dtype: `val[: n * (T + 1)].astype(np.int64).reshape(n, T + 1)` is `ndarray int64[n, T+1]` (stock: `ndarray[tuple[int, int], dtype[signedinteger[_64Bit]]]`). Comments, `reshape` (with every size given, no source shape needed), `astype`, `.T`, broadcasting and reductions (`axis=`, `keepdims=`) work. `torch.from_numpy(rows)` and `torch.tensor(rows)` keep the shape and turn the dtype into torch's (`int64` is `long`, `float64` is `double`, `float32` shows none): `Tensor long[n, T+1]`. Not yet: `np.zeros(...)` and other `np.*` functions, iterating an array |
| Dtypes | a tensor that isn't a float shows its dtype before the shape: `Tensor bool[T, T]`, `Tensor long[B, T]` (`Tensor bool` with no shape known); floats show none, as before, and so does a tensor whose dtype isn't known. Worked out from `dtype=torch.bool` (or `torch.long`, `torch.int64`, ...), comparisons and `isnan`/`logical_*` (bool), `argmax`/`argsort`/`multinomial`/`randint`/`randperm`, an `arange` of ints and `torch.tensor` of ints (long), casts (`x.long()`, `x.bool()`, `x.to(torch.bool)`; `x.float()` clears it), and Python numbers joining in as torch promotes them (`idx + 1` stays long, `idx * 0.5` and `idx / 2` are floats, a sum of bools or ints is long). Indexing, reshaping, `masked_fill`, `torch.tril`, `torch.cat` of one dtype, `.to(device)`, iterating and buffers keep it. A comment can write one before its bracket: `# long[B, T]`, `idx: long[B, T]` in a docstring, `out: bool[B, T]`, `# [B, T], long[B]` on a tuple (`int64` reads as `long`, `float` clears it); a comment without one keeps the worked-out dtype. A `# [?]` marker shows it too (`# bool[T, T]`), and a written dtype other than the worked-out one is a `reportShapeMismatch` (`long[B, T]` on a bool mask); `reportRedundantShapeComment` counts a written dtype only when it's the worked-out one. Display only, like shapes |
| Shape style | `shapeSeparator` picks how every shape prints (hover, `reveal_type`, markers, layer signatures), whatever style a comment was written in. Without it the fork shows no shapes, dtypes or signatures. `reportShapeCommentStyle` (off by default; `"information"` in the config shows them in the editor) reports comments written in the other style: trailing ones, parameters', a def's return comment, and `x: [...]` / `out: [...]` lines in a docstring or top comments |
| Written shapes are checked | every written shape comment (an assignment's, an argument's, a `return` line's, an `out:` line, `) -> T:  # [..]`) is compared, dim by dim, with what the fork works out without it. A dim is **confirmed** when the fork works out the same (spaces vs commas and `(B*T)` vs `B*T` aside), **unverified** when it doesn't know (`_`, `≤T`, a number other than 1 against a name since `randn(2, 6)  # [B, T]` is fine, a long name like `batch_size` against a letter since that may be what you call `B`), and a **mismatch** otherwise: another number or short name (`V` for `E`), a name where the fork has a 1 (`[B, T, D]` on `x.var(-1, keepdim=True)`), another number of dims, dtype, or kind of value (`[S]` on a list). A mismatch is a `reportShapeMismatch` error (`Shape comment "[B, T, D]" disagrees with the code: the fork works out [B, T, 1] (D vs 1)`; on by default, needs `shapeSeparator`); the comment still wins. In VS Code, my-vscode-extension draws confirmed dims in italics (a comment confirmed as a whole, all of it, `each` included), the look a filled-in marker has, so a shape written out in full is no longer something to delete; its quick fixes write the fork's shape over a mismatch and rewrite a comment in the other style. From a terminal, `basedpyright --shapes <files>` prints a line per comment (`hooks.py:109  [B T 1]  confirmed`, `[C B T D]  C unverified`, `mismatch: the fork works out ...`) and exits 1 while a mismatch is left; `--update` rewrites the mismatches, `--diff` shows the changes instead of writing them. `reportRedundantShapeComment` (off by default) still reports comments the fork works out anyway, for when you'd rather drop them |
| Comments that follow the code | opt-in, `updateShapeComments = true` in `[tool.basedpyright]`: on save, a shape comment that matched before you changed the code is rewritten. Change `topk(5)` to `topk(4)` and `# [5]` becomes `# [4]`, with the comments that depend on it (`i, p = tk  # [5], long[5]`). `out:` lines, comments that never matched and ones you edited since stay as they are. In VS Code it runs with the save action `source.fillShapes` (my-vscode-extension), and what matched is forgotten when the window reloads |

A comment on the line wins over a worked-out shape. Anything not worked out gives a plain `Tensor`: an
index with several tensors, two shapes that don't broadcast, and the result of a generic or library function the fork has no rule for.
A shape never makes an assignment or a call fail; only a comment that disagrees with the code is an error. Branches or a loop that
disagree on a shape give a plain `Tensor`. A comment that doesn't start with a bracket isn't a
shape (`# -> [0, 1]` is a value range), only tensors (`torch.Tensor` and subclasses) and numpy arrays take one, and a declared type
wins (`w: Tensor = logits` is a plain `Tensor`). Not yet: own-line comments in the middle of a body, attribute targets in a
tuple (`self.a, self.b = ...  # [...]`), einops' `repeat`/`reduce`/`einsum`, and conv layers.
`Tensor[B, T]` is display only, not valid in annotations. The fork code is one file (`tensorShapes.ts`) plus the
parser reading the comment and a hover hook.

## PyTorch: shapes from layers, sizes and einops

Most shapes in a model start at a layer or a size, so the fork works those out too
([layer_shape_demonstrations.py](demonstrations/layer_shape_demonstrations.py)):

```python
"""Mini GPT.

dims:
B = "batch_size"  # batch size
T = "block_size"  # context length
E = "n_embed"  # embedding size
V = "vocab_size"  # tokens in the vocabulary
nh = "n_head"  # attention heads
hs = "head_size = E/nh"  # head size
"""
self.lm_head = nn.Linear(cfg.n_embed, cfg.vocab_size)    # Linear([..., E]) -> [..., V]   (stock: Linear)
self.lm_head.weight                                      # Tensor[V, E]   (stock: Tensor)
x = self.tok(idx)                                        # Tensor[B, T, E]   (idx: [B, T])
q, k, v = (rearrange(t, "b t (nh hs) -> b nh t hs", nh=self.n_head) for t in qkv)   # Tensor[B, nh, T, hs], all three
ix = torch.randint(len(d) - block_size, (batch_size,))   # Tensor[B]
chunk = xs[i : i + batch_size]                           # Tensor[≤B, T]   (the last chunk is shorter)
self.heads = nn.ModuleList([Head(...) for _ in range(n_head)])   # ModuleList[nh * Head]
out = torch.cat([h(x) for h in self.heads], dim=-1)      # Tensor[B, T, E]   (nh heads of hs)
self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
self.tril                                                # Tensor[T, T]   (stock: Tensor | Module)
```

| Feature | Example |
|---|---|
| The `dims:` legend | one TOML entry per letter, `E = "n_embed"  # embedding size`, either for the whole project in `pyproject.toml` (`[tool.basedpyright.dims]`; `"dims"` in `pyrightconfig.json`) or in a `dims:` section of a module's docstring, with the same lines, so a line copies between the two (indented or not, as long as every line is alike). A size written with the variable prints as the letter, matched by the last name: `cfg.n_embed`, `self.n_embed` and `n_embed` are all `E`, and `4 * cfg.n_embed` is `4*E`; with the project's legend that holds in notebooks and files that have none of their own. A name not in the legend prints as written (`[..., hidden]`). A letter can be defined from others: `hs = "E/nh"` prints `E/nh` as `hs`, and `nh*hs` multiplies back to `E`. With its variable too, `hs = "head_size = E/nh"` (in that order, as a chained assignment reads) also prints `head_size` as `hs`. A docstring's entries win over the project's: the same letter (`nh = "n_kv_head"` for this file) or the same variable under another letter. The descriptions are for the reader. The older format (`E = n_embed   embedding size`, aligned columns) isn't read anymore |
| Layers | `nn.Linear(in, out)` is `Linear([..., in]) -> [..., out]`, `nn.Embedding(num, dim)` is `([...]) -> [..., dim]`, norms, dropouts and activations (`LayerNorm`, `Dropout`, `ReLU`, `GELU`, ...) keep the shape. The type prints the signature (`reveal_type`, errors); a call matches the argument against it: `lm_head(x)` with `x: [B, T, E]` is `[B, T, V]`. A subclass without its own `forward` (`class ResidualProj(nn.Linear)`) keeps it. `nn.Sequential` passes the shape through each layer (its hover too: `mlp: Sequential(input: Tensor[..., E]) -> Tensor[..., E]`), `nn.ModuleList` gives each module its own and remembers how many (`ModuleList[nh * Head]`) |
| Hover | every module, built-in or your own, shows its class with what calling it does: `lm_head: Linear(input: Tensor[..., E]) -> Tensor[..., V]`, `model: GPT(idx: Tensor[B, T]) -> Tensor[B, T, V]` (several parameters go one per line, as in a function's hover); in a call (also an attribute, `self.attn(x)`) the call line on top shows that call's result, and the signature keeps the layer's own. A `Sequential` lists its layers one per line, a `ModuleList` shows `ModuleList[nh * Head(x: Tensor[B, T, E]) -> Tensor[B, T, hs]]`. A union of modules (a factory picking one) shows one call when they agree, `(FlashAttention \| TorchMHA)(x: ...) -> ...` (without parameter names when those differ), one line per module otherwise; calling it keeps the shape they agree on |
| Signature comments | for any other callable: `self.f = SomeModule(...)  # ([..., E]) -> [..., 2*E]`; several inputs and outputs `([B, T], [B]) -> [B], [T]`; `# [([..., E]) -> [..., E]]` on a `ModuleList` (a list of callables). In a call, names bind to the argument's dims (`E` against `n_embed` is just another name), `...` takes the rest, numbers must agree; a call that doesn't fit gets no shape. A comment wins over the inferred signature |
| Sizes | `torch.zeros/ones/empty/rand/randn(B, T)` (or a tuple or list), `torch.full((B, T), v)`, `torch.randint(high, (B, T))`, `torch.arange(T)` and `arange(1, T + 1)` (`[T]`; with a step, no shape), `torch.linspace(a, b, n)`, `torch.eye(n)`, `torch.randperm(n)`; `x.new_empty/new_zeros/new_ones(C, n * T, E)` and `x.new_full((C, V), v)` take the sizes given, whatever `x`'s shape (`x`'s dtype unless `dtype=` says). A 1 in a product drops: flattening `[B, T, 1]` gives `[B*T]` (before, `B*T*1`) |
| einops `rearrange` | the pattern's names take the input's dims, whatever their case: `"b t (three e) -> three b t e"` with `three=3` on `[B, T, 3*E]` is `[3, B, T, E]`. A group works out its one unknown part, cancelling what it can (`(nh hs)` on `E` with `nh=...` gives `E/nh`; `(three nh hs)` on `3*E` gives the same), groups on the right multiply (`2*2*C` is `4*C`, `nh*(E/nh)` is `E`); `...`, `()` and `1` work |
| einops `einsum` | each input's names take its dims, by position: `einsum(q, k, "b nh t hs, b nh s hs -> b nh t s")` is `[B, nh, T, T]`, `einsum(z, W_O, "b t nh hs, nh hs e -> b t e")` is `[B, T, E]`. A name in several inputs gets their dims broadcast (`1` against `B` is `B`; when they disagree, the first input's); `...` is the inputs' leftover dims; a group (`(nh hs)`, which einops refuses in `einsum`) gives no shape. `torch.einsum` isn't worked out |
| Joining many | `torch.cat` / `torch.stack` over a comprehension count what's iterated (a tensor's rows, `range(n)`, a `ModuleList`): `torch.cat([h(x) for h in self.heads], dim=-1)` of `nh` heads of `[B, T, hs]` is `[B, T, nh*hs]`, which the legend makes `E` |
| Parameters | a layer's parameters take their shapes from its arguments: `nn.Linear(n_embed, vocab_size).weight` is `Tensor[V, E]` (torch stores `[out, in]`), `.bias` `Parameter[V]`, `.weight.T` `Tensor[E, V]`; `nn.Embedding(num, dim).weight` is `[num, dim]`; `nn.LayerNorm(n)` and `nn.RMSNorm(n)` weights (and LayerNorm's bias) are `[n]` (stock: `Tensor` or `Parameter`). A subclass that keeps the layer's `__init__` (`ResidualProj(nn.Linear)`) gets them too; one with its own `__init__` doesn't, since it may change what the arguments mean |
| Properties | a `-> Tensor` property shows the shape its body gives, as a call does: `def W_U(self) -> Tensor: return self.unembed.weight.T` makes `model.W_U` `Tensor[E, V]` (before: `Tensor`, the annotation's) |
| Buffers | `self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))` in any method makes `self.tril` that tensor, `Tensor[T, T]`, in the class, its subclasses and on instances (stock: `Tensor \| Module`, from `Module.__getattr__`); the name may be a keyword too (`name=..., tensor=...`), and a buffer registered as `None` keeps the stock type. `self.tril[:T, :T]` stays `[T, T]`: `x[:T]` of a `T` dim is all of it |

Not yet: conv and attention layers (`nn.Conv2d`, `nn.MultiheadAttention`), einops' `repeat`/`reduce`, `torch.einsum`, hovering a
legend letter to see its line.

## types.SimpleNamespace: the attributes the checker has seen

Stock basedpyright types every attribute of a `SimpleNamespace` as `Any`, and rejects one passed where a `Protocol`
is expected. The fork keeps its attributes the way it keeps a dict's keys:

```python
cfg = SimpleNamespace(host='localhost', port=8080)   # SimpleNamespace[{host: str, port: int}]
cfg.port      # int
cfg.prot      # error: Cannot access attribute "prot"
```

| Feature | Example |
|---|---|
| Built from keywords, or a dict with known keys | `SimpleNamespace(a=1)`, `SimpleNamespace(row)` (3.13+), `SimpleNamespace(**row, b=2)`; an import alias (`SimpleNamespace as namespace`) works the same |
| Shapes print as types | `SimpleNamespace[{host: str, port: int}]`: attribute names unquoted. Display only, like `dict[{...}]` (not subscriptable at runtime) |
| Writes update the shape | `ns.x = 1` adds or retypes, `del ns.x` removes, `setattr(ns, 'x', v)` / `delattr(ns, 'x')` with a literal name too (a non-literal name makes it plain); also through a path (`app.db.port = 1`, `del app.db.host`, `app.cfg['k'] = v` update `app`'s shape); `SimpleNamespace()` filled attribute by attribute |
| Typo'd or deleted attributes are errors | it raises `AttributeError` at runtime; class attributes (`ns.__dict__`) still work |
| Fits Protocols | `greet(SimpleNamespace(id=1, name='a'))` for `class HasName(Protocol): id: int; name: str`; a missing or wrong-typed attribute is an error. Attribute types are inferred, so invariance isn't enforced. Completion in `cfg: Config = SimpleNamespace(...)` offers the Protocol's attributes not given yet (`n_layer=`, with its type), counting those from `**vars(defaults)` as given |
| `vars(ns)` | `dict[{'id': int, 'name': str}]`. `vars(a)` for `a: Account` (a Protocol) has the Protocol's data attributes (not methods, properties or ClassVars), so `SimpleNamespace(**vars(a))` copies them; an object that keeps them elsewhere (a property, `__slots__`) isn't caught |
| Nesting | namespaces and dicts inside namespaces, and namespaces in lists, keep their shapes; `app.db.user = 'x'` updates `app.db` |
| Like a dict elsewhere | attribute completion (`cfg.` offers `host`, `port` with their types), branches (an attribute set in one branch only is forgotten), notebook cells, globals read in a function (where a missing attribute isn't an error, also in the namespaces nested in it: `app.db.x`), a `-> SimpleNamespace` return annotation keeps the shape the body returns, also inside `list[SimpleNamespace]`, `dict[str, SimpleNamespace]`, `SimpleNamespace | None` and `tuple[...]` (not under an abstract `Sequence[...]`, nor for a list written inside the returned dict); attributes (`self.cfg`) and parameters are plain |

**Known hole**, the same one as dicts and ModuleDict: an attribute added where the checker can't see it (a function
like `add_extra(cfg)`, an alias) is reported as missing although it works at runtime. Only `types.SimpleNamespace`
itself gets a shape, not subclasses or `argparse.Namespace`.

## Design decisions

- **No shape annotations.** `frozendict[{'name': str}]`, `dict[{'name': str}]` and `SimpleNamespace[{name: str}]` are display only; in an
  annotation they're errors, as in every other checker. Annotations would make code require the fork. The draft
  inline `TypedDict[{...}]` (PEP 764) also raises `TypeError` at runtime on 3.15 wherever it's evaluated. Shapes
  that cross functions are declared with a class instead, or come from the function body.
- **A return annotation is an upper bound, not a replacement.** `-> dict` or `-> dict[str, float]` keeps the keys
  the body returns, so annotating a function costs no shape. The declared value type wins when it says
  something (`float`, not the `int` of `{'lr': 1}`); `Any`, `object` or none keep the inferred ones. With very
  different values per key, a bare `-> dict` reads better than `dict[str, A | B]`, which gives every key `A | B`.
- **The checker reports an error only where the code would fail at runtime.** `user['nme']` on a frozendict raises
  `KeyError`, so it's an error. `user.get('nme')` returns `None`, so it isn't; its type is exactly `None`, and
  misuse such as `.upper()` is reported where it would actually fail.
- **A frozendict's keys are exact, and always present.** `'age': int | None` means the key is there and its value
  may be `None`. There's no `NotRequired`, so `user['key']` is always safe.
- **A frozendict's shape comes only from what it was built with.** Not from a TypedDict (a plain `dict` at runtime,
  so its keys are only a promise) and not from a dict's remembered keys (unseen code may have changed them):
  `frozendict(some_dict)` has no shape. Neither does merging with an unshaped side, or building from
  `(key, value)` pairs.
- **Hover breaks shapes one key per line** (indented, trailing commas, nested shapes indented further), like
  TypeScript's hover; errors, `reveal_type` and completion keep the single-line form. A shape always prints with the
  class's own name (`dict`, `frozendict`), even where a stub spells the type `typing.Dict`.
- **A dict's shape is advisory.** It never restricts what can be assigned to the dict or passed from it, and
  `'k' in d` doesn't narrow it.
- **Rejected:** `dict[{...}]`/`frozendict[{...}]` annotations (dropped 2026-11-05), `frozendict[SomeTypedDict]`,
  a `FrozenDict` base-class package (a frozen dataclass covers that), and a `class _(TypedDict)` block in hover.
- **Later, maybe:** a `sealeddict` package, a dict subclass whose keys can't be added or removed (checked at
  runtime too), for TS-style errors on writes. Parked ideas and plans are in [roadmap.md](roadmap.md).

## Known gaps

- **Literals in tuples:** `frozendict(size=(1, 2))` keeps `tuple[Literal[1], Literal[2]]`, because stock pyright
  solves the value type that way for keyword arguments. A dict display `frozendict({'size': (1, 2)})` gives
  `tuple[int, int]`. (`dict(size=(1, 2))` is widened to `tuple[int, int]`.)
- **Standard mode:** with `typeCheckingMode = "standard"` (this project), `strictDictionaryInference` is off, so
  stock basedpyright types a dict literal with mixed values as `dict[str, Unknown]`. The fork's shapes still give
  each key its type; the dict's value type stays `Unknown`, so writes aren't checked.

## Setup

- **The fork:** [github.com/rgsk/basedpyright](https://github.com/rgsk/basedpyright/tree/dev), cloned next to
  this repo as `../basedpyright-frozendict` (the paths below assume that). All work is on one branch, `dev`, on
  top of basedpyright `main`; commit there and build from it. The history has one commit per step (frozendict
  support, the PyPI package, dict keys, dropping the annotations, notebook cells, multi-line hover, `{}` shapes,
  key colouring, go-to-definition on keys, the VS Code switch, `nn.ModuleDict`, PyTorch module types, ...).

  Rebuild with `npx rspack build -c rspack.config.js --mode production` in `packages/pyright`, then restart the server
  (*BasedPyright: Restart Server*) or reload VS Code. Run tests one worker at a time (`jest --runInBand`); a full
  parallel run can take the machine down.
- **VS Code runs the fork in every project** through one user setting:

  ```jsonc
  "basedpyright.fork.enabled": true,   // false: stock basedpyright
  "basedpyright.fork.serverPath": "~/Documents/codes/projects/basedpyright-frozendict/packages/pyright/langserver.index.js",
  ```

  The switch comes from a hand-built VSIX installed in place of the marketplace extension
  (`../basedpyright-frozendict/packages/vscode-pyright/basedpyright-fork.vsix`): stock 1.40.2, including its
  stock server, with the fork's `extension.js`. Changing the setting asks to reload the window. It takes
  precedence over `importStrategy`; the per-project `.venv/bin/basedpyright-langserver` wrappers it replaced
  (here, rl, dream-robot) were removed. Turn off auto-update for the extension: a marketplace update replaces
  the VSIX and the switch with it.
  The usual window is the `../frozendict-dev.code-workspace` workspace (this project plus the fork).
- **Key colour:** the fork marks dict keys as semantic tokens `property` with a `key` modifier (plus `readonly`
  for frozendict and ReadOnly TypedDict keys). The colour is in user settings,
  `editor.semanticTokenColorCustomizations`: `property.key:python` and `property.key.readonly:python`, both
  `#C9848E`. After a reload, a notebook may need one edit before its keys are coloured.
- **Comparing against stock basedpyright:** set `basedpyright.fork.enabled` to `false`, or open
  `../playground-stock` in a second window: basedpyright 1.40.2 from PyPI, symlinks to the demo files, and
  `basedpyright.fork.enabled: false` in its `.vscode/settings.json`.
- **ruffgrid:** `pyproject.toml` takes the dev dependency `ruffgrid` (the VS Code formatter integration) from a
  sibling folder, `../ruffgrid`. Without that folder, `uv sync` fails: remove the `ruffgrid` lines from
  `[dependency-groups]` and `[tool.uv.sources]` first. Nothing else here needs it.
- **Checking from the shell:**
  `node ../basedpyright-frozendict/packages/pyright/index.js -p pyproject.toml demonstrations/`
