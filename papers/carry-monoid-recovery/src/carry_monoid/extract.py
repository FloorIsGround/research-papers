"""Hard-table extraction and margin auditing from trained KStatePrefixScanAdder checkpoints."""

from __future__ import annotations

import hashlib
import io
from typing import Any

import torch
from torch import Tensor

from .model import KStatePrefixScanAdder
from .verifier import (
    BIT_PAIRS,
    REF_NAMES,
    VerificationResult,
    certificate_sha256,
    compute_reachable_states,
    verify_certificate,
)


def _argmax_margins(logits: Tensor) -> tuple[list[int], float]:
    """Return argmax indices and minimum top-1 minus top-2 logit margin.

    Returns ``-inf`` if any logit is non-finite (NaN or +/-inf).
    """
    if not torch.isfinite(logits).all():
        idx = logits.argmax(dim=-1).tolist()
        return idx, float("-inf")
    top2 = torch.topk(logits, k=2, dim=-1).values
    margins = top2[..., 0] - top2[..., 1]
    return logits.argmax(dim=-1).tolist(), float(margins.min().item())


def _binary_margins(logits: Tensor) -> tuple[list[int], float]:
    """Return binary threshold predictions (> 0) and minimum |logit| margin.

    Note: ``logits == 0`` yields margin 0.0 (fails strictly positive margin check).
    """
    if not torch.isfinite(logits).all():
        pred = (logits > 0).long().tolist()
        return pred, float("-inf")
    pred = (logits > 0).long().tolist()
    min_margin = float(logits.abs().min().item())
    return pred, min_margin


def model_state_sha256(model: KStatePrefixScanAdder) -> str:
    """Deterministic SHA-256 fingerprint of CPU float32 parameter tensors."""
    h = hashlib.sha256()
    for name, param in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        arr = param.detach().cpu().contiguous().float().numpy().tobytes()
        h.update(arr)
    return h.hexdigest()


@torch.no_grad()
def extract_certificate(
    model: KStatePrefixScanAdder,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, Any], VerificationResult]:
    """Exhaustively extract finite local tables and margins from ``model`` in eval mode."""
    model.eval()
    K = model.K
    use_autocast = dtype == torch.bfloat16

    ab4 = torch.tensor([[float(a), float(b)] for a, b in BIT_PAIRS], dtype=torch.float32, device=device)
    eye = torch.eye(K, dtype=torch.float32, device=device)

    with torch.autocast(device.type, dtype=dtype, enabled=use_autocast):
        enc_logits = model.encoder(ab4).float()
        init_logits = model.init_state_logit.float().unsqueeze(0)

        # Full K x K compose table (batched K^2 pairs)
        hi_idx = torch.arange(K, device=device).repeat_interleave(K)
        lo_idx = torch.arange(K, device=device).repeat(K)
        comp_logits_flat = model.compose_logits(eye[hi_idx], eye[lo_idx]).float()
        comp_logits = comp_logits_flat.view(K, K, K)

        # Full K x 4 decoder table
        dec_logits = torch.zeros((K, 4), dtype=torch.float32, device=device)
        for s in range(K):
            s_vec = eye[s].unsqueeze(0).expand(4, K)
            dec_logits[s] = model.decoder(torch.cat((ab4, s_vec), dim=-1)).squeeze(-1).float()

    enc_table, enc_min_margin = _argmax_margins(enc_logits)
    init_idx_list, init_min_margin = _argmax_margins(init_logits)
    init_state = int(init_idx_list[0])

    compose_table: list[list[int]] = [[0] * K for _ in range(K)]
    comp_all_margins = torch.topk(comp_logits, k=2, dim=-1).values
    comp_margin_mat = comp_all_margins[..., 0] - comp_all_margins[..., 1]
    comp_argmax = comp_logits.argmax(dim=-1)
    for h in range(K):
        for l in range(K):
            compose_table[h][l] = int(comp_argmax[h, l].item())

    decoder_table: list[list[int]] = []
    dec_margins_per_state: list[float] = []
    for s in range(K):
        bits, m_s = _binary_margins(dec_logits[s])
        decoder_table.append(bits)
        dec_margins_per_state.append(m_s)

    reach = compute_reachable_states(enc_table, compose_table)
    if not torch.isfinite(comp_logits).all():
        comp_reach_min_margin = float("-inf")
        comp_all_min_margin = float("-inf")
    else:
        comp_all_min_margin = float(comp_margin_mat.min().item())
        comp_reach_min_margin = min(float(comp_margin_mat[h, l].item()) for h in reach for l in reach)

    dec_reach_min_margin = min(dec_margins_per_state[s] for s in reach)
    dec_init_min_margin = dec_margins_per_state[init_state]

    margins = {
        "encoder_min_margin": round(enc_min_margin, 6),
        "compose_reachable_min_margin": round(comp_reach_min_margin, 6),
        "compose_all_min_margin": round(comp_all_min_margin, 6),
        "decoder_reachable_min_margin": round(dec_reach_min_margin, 6),
        "init_state_min_margin": round(init_min_margin, 6),
        "decoder_init_min_margin": round(dec_init_min_margin, 6),
        "global_relevant_min_margin": round(
            min(
                enc_min_margin,
                comp_reach_min_margin,
                dec_reach_min_margin,
                init_min_margin,
                dec_init_min_margin,
            ),
            6,
        ),
    }

    cert: dict[str, Any] = {
        "schema_version": "carry-monoid-cert-v1",
        "K": K,
        "device": str(device),
        "dtype": str(dtype),
        "argmax_tie_rule": "first_index_deterministic_with_strict_positive_margin_audit",
        "decoder_threshold_rule": "logit > 0",
        "encoder_table": enc_table,
        "init_state": init_state,
        "compose_table": compose_table,
        "decoder_table": decoder_table,
        "margins": margins,
        "model_state_sha256": model_state_sha256(model),
    }

    ver = verify_certificate(cert, require_margins=True, min_margin_threshold=0.0)
    if ver.phi is not None:
        cert["claimed_phi"] = {str(k): REF_NAMES[v] for k, v in sorted(ver.phi.items())}
    cert["certificate_sha256"] = certificate_sha256(cert)
    return cert, ver
