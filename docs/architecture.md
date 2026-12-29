# Architecture notes

Design decisions for the shared encoder, with the papers to cite. Decisions marked
**open** are to be tested on the validation period, never on test.

## Tokens: one per channel and patch

- A token is one channel over one patch of 16 grid steps (8 minutes), kept as raw values:
  `Linear(16 → d_model)`, not an average, so waves and one-sample spikes stay visible.
- A window is a grid of `C channels × T patches` tokens, shape `(B, C, T, d)`.
- Why not one token per patch with all channels inside: the JEPA would then predict one
  vector for all channels, so its error says *when* but not *which channel*, and the score
  contract needs `(time, channels)`. It would also build H3 (single-channel anomalies are
  missed) into the design instead of testing it.
- A learned channel embedding tells each token which channel it belongs to.

## Two-axis (factorised) attention

Each layer: **time attention → channel attention → feed-forward**, each with pre-LayerNorm
and a residual connection.

- **Time attention:** each channel of each window is its own sequence `(B·C, T, d)`.
  Causal mask: a token sees its own channel at its own patch and earlier. RoPE on patch index.
- **Channel attention:** each patch of each window is its own sequence `(B·T, C, d)`.
  No mask (same 8 minutes), no positions (channels have no order).
- Tokens from different windows never interact; the batch axis is never mixed.
- Cost: time attention grows with `T²`, channel attention with `C²` (tiny).

### Order of the two attentions (open)

- **Time first** (default): each token gathers its own channel's history, then channels
  exchange tokens that already know their past.
- **Channel first:** channels align on the present moment, then look back in time.
- Layers repeat, so only the first and last step really differ. Expected to matter little.
- **Hypothesis (ours, not from a paper):** if the last step is channel attention, a fault on
  one channel is mixed into the others' final vectors and becomes harder to locate. Ending
  the stack with time attention might help single-channel anomalies (H3). The encoder has an
  `order` option so this can be compared.

## Papers to cite

Quoted from memory: check authors, years and details against the PDFs before citing.

| Paper | What we take from it |
|---|---|
| Ho, Kalchbrenner, Weissenborn, Salimans (2019). *Axial Attention in Multidimensional Transformers*. arXiv:1912.12180 | Origin of attention along one axis of a grid at a time |
| Bertasius, Wang, Torresani (ICML 2021). *Is Space-Time Attention All You Need for Video Understanding?* (TimeSformer) | "Divided space-time attention": time then space in each block. Our layer with space → channels |
| Zhang & Yan (ICLR 2023). *Crossformer* | Same idea for multivariate time series ("two-stage attention", time then variables; check their router step) |
| Nie et al. (ICLR 2023). *PatchTST* | Patches of 16 steps. Treats channels independently (no channel attention): the contrast that motivates ours |
| Su et al. (2021). *RoFormer* | RoPE: rotary position embedding, relative positions in attention |

Suggested sentence: "We factorise attention over time and channels (axial attention,
Ho et al., 2019), as in divided space-time attention for video (Bertasius et al., 2021) and
two-stage attention for multivariate series (Zhang & Yan, 2023), on PatchTST-style patches
(Nie et al., 2023)."

## Starting sizes (open)

| | Channels 41-46 | All channels |
|---|---|---|
| `d_model` | 128 (64 also reasonable) | 256 |
| layers | 4 | 6 |
| heads | 4 | 8 |
| context | 1 day = 180 patches | same |

Effective rank of the embeddings shows whether `d_model` is actually used.
