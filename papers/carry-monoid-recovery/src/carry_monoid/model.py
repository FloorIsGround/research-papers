"""K-state parallel-prefix (Kogge-Stone) binary adder and batch generators.

Implements the Track 3B architecture faithfully with explicit parameterization toggles
for predeclared ablations (compose parameterization, bottleneck mode, width curriculum,
and synthetic carry-stress mixture).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ComposeMode = Literal["bilinear_mlp", "mlp_only", "bilinear_only"]
BottleneckMode = Literal["annealed_softmax", "hard_ste"]


def bottleneck(
    logits: Tensor,
    training: bool,
    tau: float = 1.0,
    hard_ste: bool = False,
) -> tuple[Tensor, Tensor]:
    """Differentiable K-state simplex relaxation during training; hard one-hot at eval().

    At evaluation time (``training=False``), discretization uses PyTorch's deterministic
    ``argmax`` (first index on exact ties). The certificate extractor separately audits
    that all local decision margins are strictly positive (tie-free and finite).
    """
    if not training:
        idx = logits.argmax(dim=-1)
        hard = F.one_hot(idx, num_classes=logits.size(-1)).float()
        return hard, logits.new_zeros(())
    soft = (logits / tau).softmax(dim=-1)
    ent = -(soft * soft.clamp_min(1e-8).log()).sum(dim=-1).mean()
    if hard_ste:
        idx = logits.argmax(dim=-1)
        hard = F.one_hot(idx, num_classes=logits.size(-1)).float()
        return hard + (soft - soft.detach()), ent
    return soft, ent


class KStatePrefixScanAdder(nn.Module):
    """Fixed-topology Kogge-Stone parallel-prefix adder with a K-state discrete bottleneck.

    Architectural inductive biases supplied explicitly:
      1. LSB-first binary representation padded to W+1 columns (column W holds MSB carry-out).
      2. Position-shared local encoder MLP(2 -> d_model -> K) on (a_i, b_i).
      3. Fixed inclusive Kogge-Stone recursive-doubling scan of depth ceil(log2(W+1))
         with a single weight-shared compose cell applied to (hi, lo) = (state[i], state[i-2^d]).
      4. Learnable boundary state logit init_state_logit in R^K placed at bit 0 (feeds decoder only).
      5. Position-shared local decoder MLP(2 + K -> d_model -> 1) on (a_i, b_i, incoming_i).
    """

    def __init__(
        self,
        K: int,
        d_model: int = 64,
        compose_mode: ComposeMode = "bilinear_mlp",
    ) -> None:
        super().__init__()
        if K < 2:
            raise ValueError(f"K must be >= 2, got {K}")
        self.K = K
        self.d_model = d_model
        self.compose_mode = compose_mode

        self.encoder = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, K),
        )
        if compose_mode in ("bilinear_mlp", "bilinear_only"):
            self.compose_bilin: nn.Parameter | None = nn.Parameter(torch.randn(K, K, K) * 0.25)
        else:
            self.compose_bilin = None

        if compose_mode in ("bilinear_mlp", "mlp_only"):
            self.compose_mlp: nn.Module | None = nn.Sequential(
                nn.Linear(2 * K, d_model),
                nn.GELU(),
                nn.Linear(d_model, K),
            )
        else:
            self.compose_mlp = None

        self.decoder = nn.Sequential(
            nn.Linear(2 + K, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.init_state_logit = nn.Parameter(torch.zeros(K))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def compose_logits(self, hi: Tensor, lo: Tensor) -> Tensor:
        out: Tensor | None = None
        if self.compose_bilin is not None:
            out = torch.einsum("...i,...j,ijk->...k", hi, lo, self.compose_bilin)
        if self.compose_mlp is not None:
            mlp_out = self.compose_mlp(torch.cat((hi, lo), dim=-1))
            out = mlp_out if out is None else (out + mlp_out)
        assert out is not None
        return out

    def forward(
        self,
        a: Tensor,
        b: Tensor,
        tau: float = 1.0,
        hard_ste: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Compute (a + b) sum-bit logits on [B, L] LSB-first tensors (L = W + 1)."""
        B, L = a.shape
        enc_in = torch.stack((a, b), dim=-1)
        s_logits = self.encoder(enc_in)
        state, ent_sum = bottleneck(s_logits, self.training, tau=tau, hard_ste=hard_ste)
        n_ent = 1

        # Inclusive Kogge-Stone doubling scan (depth ceil(log2 L))
        offset = 1
        while offset < L:
            c_logits = self.compose_logits(state[:, offset:], state[:, :-offset])
            nxt, ent = bottleneck(c_logits, self.training, tau=tau, hard_ste=hard_ste)
            ent_sum = ent_sum + ent
            n_ent += 1
            state = torch.cat((state[:, :offset], nxt), dim=1)
            offset *= 2

        init_s, ent_init = bottleneck(
            self.init_state_logit.view(1, 1, self.K).expand(B, 1, self.K),
            self.training,
            tau=tau,
            hard_ste=hard_ste,
        )
        ent_sum = (ent_sum + ent_init) / (n_ent + 1)
        incoming = torch.cat((init_s, state[:, :-1]), dim=1)
        dec_in = torch.cat((enc_in, incoming), dim=-1)
        return self.decoder(dec_in).squeeze(-1), ent_sum


def ints_to_bits(vals: list[int], width: int, device: torch.device) -> Tensor:
    """Convert Python non-negative ints to [B, width] float32 LSB-first tensor."""
    if width <= 62:
        arr = torch.tensor(vals, dtype=torch.int64, device=device)
        shifts = torch.arange(width, dtype=torch.int64, device=device)
        return ((arr[:, None] >> shifts[None, :]) & 1).float()
    out = torch.zeros((len(vals), width), dtype=torch.float32)
    for row, v in enumerate(vals):
        x = int(v)
        bit = 0
        while x and bit < width:
            if x & 1:
                out[row, bit] = 1.0
            x >>= 1
            bit += 1
    return out.to(device)


def bits_to_ints(bits: Tensor) -> list[int]:
    """Convert [B, width] binary tensor (LSB-first) back to arbitrary-precision Python ints."""
    arr = bits.detach().cpu().long().tolist()
    res: list[int] = []
    for row in arr:
        v = 0
        for bit, b in enumerate(row):
            if b:
                v |= 1 << bit
        res.append(v)
    return res


@dataclass(frozen=True)
class TrainConfig:
    K: int
    seed: int
    steps: int = 1600
    batch_size: int = 256
    d_model: int = 64
    lr: float = 8e-3
    weight_decay: float = 1e-4
    eta_min: float = 2e-4
    tau_start: float = 1.2
    tau_end: float = 0.12
    grad_clip: float = 2.0
    use_curriculum: bool = True
    stress_fraction: float = 0.30
    bottleneck_mode: BottleneckMode = "annealed_softmax"
    compose_mode: ComposeMode = "bilinear_mlp"


def sample_training_batch(
    W: int,
    batch_size: int,
    stress_fraction: float,
    rng: random.Random,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample [B, W+1] LSB-first tensors (a, b, a+b) with optional carry-stress mixture.

    Note: stress_fraction = 0.30 matches the upstream Track 3B batch composition:
      - 70% uniform random (a, b) in [0, 2^W)^2
      - 10% full-width generate at bit 0 + propagate elsewhere
      - 10% full-width kill at bit 0 + propagate elsewhere
      - 10% generate at bit 0 + kill at random interior bit + propagate elsewhere
    All labels are strictly end-to-end sum bits y = a + b.
    """
    n_adv = int(batch_size * stress_fraction)
    n_uni = batch_size - n_adv
    mask = (1 << W) - 1

    a_list = [rng.randrange(0, 1 << W) for _ in range(n_uni)]
    b_list = [rng.randrange(0, 1 << W) for _ in range(n_uni)]

    for j in range(n_adv):
        aa = rng.randrange(0, 1 << W)
        bb = aa ^ mask  # every column is propagate (0,1) or (1,0)
        mode = j % 3
        if mode == 0:
            aa |= 1
            bb |= 1  # generate at bit 0, propagate elsewhere
        elif mode == 1:
            aa &= ~1
            bb &= ~1  # kill at bit 0, propagate elsewhere
        else:
            aa |= 1
            bb |= 1
            if W >= 3:
                mid = rng.randrange(1, W - 1)
                aa &= ~(1 << mid)
                bb &= ~(1 << mid)
        a_list.append(aa)
        b_list.append(bb)

    s_list = [x + y for x, y in zip(a_list, b_list)]
    a_t = ints_to_bits(a_list, W + 1, device)
    b_t = ints_to_bits(b_list, W + 1, device)
    y_t = ints_to_bits(s_list, W + 1, device)
    return a_t, b_t, y_t
