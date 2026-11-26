# Changes to `_vdv_atn_fwd_inner`: from v0 to v4

## Version summary

| Version | Key change |
|---------|------------|
| v0 | Initial implementation (baseline) |
| v1 | Pre-scaling of `q`, removed `propagate_nan` |
| v2 | `q.type` → `q.dtype` for Ascend correctness |
| v3 | Optimized load order and statistics update |
| v4 | Switched to `exp2`, inline causal mask, direct-pointer mask, fp8 support |

---

## v0 → v1

- **Removed `propagate_nan`** from `tl.max` and `tl.maximum` — simplification and compatibility with the target backend.
- **Introduced pre-scaling of `q`**:
  ```python
  q_scaled = (q * qk_scale).to(q.type)
  qk = tl.dot(q_scaled, tl.trans(k))
  ```
  instead of scaling the already computed `qk` matrix via `qk = qk * qk_scale`. This saves one full-size operation over `qk` on each iteration and lets the Cube Core work directly with scaled data.
- **Removed `m_i = m_ij.to(m_i.type)`** — the types are already consistent.
- Loop: `tl.range(...)` → `range(...)` (without `loop_unroll_factor`).
- Removed redundant `tl.multiple_of` / duplicate comments.

---

## v1 → v2

- **`q.type` → `q.dtype`** in all casts (`q_scaled`, `p_cast`). The correct way to get a tensor type in Triton on Ascend is `.type`, which could be unstable.
- Added comments (in Russian) describing the stages: QK on Cube Core, mask, online-softmax on Vector Core, PV on Cube Core, accumulator update.
- Logic unchanged.

---

## v2 → v3

- **`v` is loaded at the beginning of the iteration** (before computing `qk`) to overlap loading with computation.
- **Changed the way the mask is applied**:
  ```python
  qk = tl.where(mask, -1.0e4, qk)   # v3
  ```
  instead of additive `qk = qk + tl.where(mask, -1.0e4, 0.0)` — direct substitution into masked positions without an extra addition.
- **Reused the variable `m_i`** for `alpha`:
  ```python
  m_i = tl.math.exp(m_i - m_ij)
  l_i = l_i * m_i + l_ij
  acc = acc * m_i[:, None] + pv
  m_i = m_ij
  ```
  Saves one intermediate tensor `alpha` in UB.

---

## v3 → v4 (main changes)

### Signature
- `stride_am: tl.constexpr` — the mask stride is now a compile-time constant.
- `start_m` → **`task_m_idx`** (semantic renaming).
- `qk_scale: tl.constexpr` → **`sm_scale: tl.constexpr`** — now the actual softmax scale is passed, not a precomputed `qk_scale`.
- `offs_m`, `offs_n` are **no longer** `tl.constexpr` — they become ordinary runtime tensors (needed for the inline mask).
- Removed `tl.static_assert(BLOCK_M >= BLOCK_N)`.

### Switch to `exp2` (key optimization)
A constant was introduced:
```python
RCP_LN2: tl.constexpr = 1.4426950408889634  # log2(e)
qk_scale: tl.constexpr = sm_scale * RCP_LN2
```
All exponentials were replaced with `exp2`:
- `tl.math.exp(qk - m_ij)` → `tl.math.exp2(qk - m_ij)`
- `tl.math.exp(m_i - m_ij)` → `tl.math.exp2(m_i - m_ij)`

This allows using the hardware `exp2` instruction on the Vector Core without an additional multiplication by `ln(2)` inside each exponential — a noticeable speedup for softmax.

### Mask: two independent mechanisms

1. **External mask `ATTEN_MASK`** (optional, from memory) — direct address arithmetic instead of `tl.make_block_ptr`:
   ```python
   if ATTEN_MASK is not None:
       am_ptrs = ATTEN_MASK + offs_m[:, None] * stride_am + (lo + offs_n[None, :])
   ...
   if ATTEN_MASK is not None:
       atten_mask = tl.load(am_ptrs)
       qk += atten_mask * RCP_LN2   # multiply by log2(e), since exp2 is used below
       am_ptrs += BLOCK_N
   ```
   `attn_mask_ptr = tl.make_block_ptr(...)` and `tl.advance(attn_mask_ptr, ...)` were removed — direct indexing is easier for the compiler to optimize and avoids block-ptr overhead.

2. **Causal mask for STAGE 2** — now generated inline rather than read from `ATTEN_MASK`:
   ```python
   mask = offs_m[:, None] >= (start_n + offs_n[None, :])
   qk = tl.where(mask, qk, -float("inf"))
   ```
   This eliminates the need for an external diagonal mask in causal mode.

### Accumulator update
Split into two steps for better register reuse:
```python
acc = acc * alpha[:, None]
...
acc += tl.dot(p, v)
```
instead of `acc = acc * alpha[:, None] + pv`.

### fp8 support
A branch was added:
```python
if fp8_v:
    p = p.to(tl.float8e5)
else:
    p = p.to(v.dtype)
```
Previously the cast was hardcoded to `q.type` — now it is correct for fp8-V and for mixed types.

### Other
- `p_cast` removed — `p` is used directly in `tl.dot(p, v)`.
- `STAGE == 1/2/else` initialize only `lo, hi` — all mask handling is moved outside the STAGE branch.
- `am_ptrs += BLOCK_N` — pointer increment instead of `tl.advance` on block-ptr.
