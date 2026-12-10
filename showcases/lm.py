"""The model side of the showcases: load a causal language model, run a pass with a custom attention
mask and positions, and process one segment on top of cached keys and values.

A minimal extract of the structctx experiments (Enis Olgac, 2026): only what the run scripts use.
Needs numpy, torch and transformers. CPU is the default; on a machine with a GPU set
  SD_DEVICE=cuda   (or mps on Apple silicon, or auto)
  SD_DTYPE=bfloat16 (float32 is the default and the reference)
"""

from __future__ import annotations

import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _device() -> str:
    d = os.environ.get("SD_DEVICE", "cpu")
    if d == "auto":
        d = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return d


DEVICE = _device()
DTYPE = getattr(torch, os.environ.get("SD_DTYPE", "float32"))
TOL = 1e-3 if DTYPE == torch.float32 else 5e-2   # exactness checks are looser in half precision


def load(model_name: str, attn: str = "eager"):
    """Returns (tokenizer, model, tokenize, bos): tokenize(text) gives token ids without special
    tokens; bos is [the beginning-of-sequence id] or []."""
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=DTYPE, attn_implementation=attn)
    model.to(DEVICE)
    model.eval()
    print(f"model {model_name} on {DEVICE}, {str(DTYPE).replace('torch.', '')}, attention {attn}")
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []

    def tokenize(text: str) -> list[int]:
        return tok(text, add_special_tokens=False)["input_ids"]

    return tok, model, tokenize, bos


def to_4d(allowed: np.ndarray, dtype=None) -> torch.Tensor:
    """Boolean (L, L) -> additive (1, 1, L, L): 0 where allowed, the dtype's minimum elsewhere."""
    dtype = dtype or DTYPE
    m = torch.from_numpy(allowed)
    out = torch.zeros(m.shape, dtype=dtype).masked_fill(~m, torch.finfo(dtype).min)
    return out[None, None].to(DEVICE)


@torch.no_grad()
def forward(model, input_ids, allowed=None, positions=None) -> torch.Tensor:
    """One full pass; returns the logits (L, vocabulary) on the CPU."""
    ids = torch.tensor([input_ids], device=DEVICE)
    kwargs = {}
    if allowed is not None:
        kwargs["attention_mask"] = to_4d(allowed)
    if positions is not None:
        kwargs["position_ids"] = torch.tensor([list(positions)], device=DEVICE)
    return model(input_ids=ids, **kwargs).logits[0].float().cpu()


def check_custom_mask(model, tokenize, bos) -> float:
    """A plain causal mask passed as 4D must reproduce the default logits, and blocking tokens must
    change them. Returns the largest absolute difference to the default pass."""
    ids = bos + tokenize("The quick brown fox jumps over the lazy dog.")
    L = len(ids)
    plain = forward(model, ids)
    custom = forward(model, ids, allowed=np.tril(np.ones((L, L), dtype=bool)))
    blocked = np.tril(np.ones((L, L), dtype=bool))
    blocked[-1, 1:-1] = False  # the last token may see only the first token and itself
    changed = forward(model, ids, allowed=blocked)
    if float((changed[-1] - plain[-1]).abs().max()) < 1e-4:
        raise RuntimeError("custom mask is ignored: blocking tokens changed nothing")
    return float((plain - custom).abs().max())


# ---------------------------------------------------------------- cached keys and values

def _layers(cache):
    """[(keys, values)] per layer, tensors (batch, heads, sequence, dimension)."""
    if hasattr(cache, "layers"):                       # transformers >= 4.56
        return [(l.keys, l.values) for l in cache.layers]
    if hasattr(cache, "key_cache"):                    # older DynamicCache
        return list(zip(cache.key_cache, cache.value_cache))
    return [(k, v) for k, v in cache]                  # legacy tuples


def _make_cache(layers):
    from transformers import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(layers):
        c.update(k, v, i)
    return c


def _concat(parts):
    """Concatenates per-layer (keys, values) lists along the sequence axis."""
    n = len(parts[0])
    return [(torch.cat([p[i][0] for p in parts], dim=2), torch.cat([p[i][1] for p in parts], dim=2))
            for i in range(n)]


@torch.no_grad()
def run_segment(model, ids, positions, past_layers, allowed_past, inner=None):
    """Processes `ids` (one segment) at `positions`, attending to the past tokens where
    `allowed_past` is True and, within the segment, causally (or as the boolean matrix `inner`
    says). Returns (logits, the segment's own layers)."""
    n, p = len(ids), (past_layers[0][0].shape[2] if past_layers else 0)
    m = np.zeros((n, p + n), dtype=bool)
    if p:
        m[:, :p] = allowed_past[None, :]
    m[:, p:] = np.tril(np.ones((n, n), dtype=bool)) if inner is None else inner
    kwargs = {"attention_mask": to_4d(m), "use_cache": True,
              "position_ids": torch.tensor([list(positions)], device=DEVICE)}
    if p:
        kwargs["past_key_values"] = _make_cache(past_layers)
    out = model(input_ids=torch.tensor([ids], device=DEVICE), **kwargs)
    return out.logits[0].float().cpu(), [(k[:, :, p:p + n], v[:, :, p:p + n]) for k, v in _layers(out.past_key_values)]
