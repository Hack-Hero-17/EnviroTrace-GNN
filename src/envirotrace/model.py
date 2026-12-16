"""Module II - Inverse Inference Engine.

An edge-conditioned message-passing network over the detected product graph with
three prediction heads:

    Head A  which positions changed?      atom-level binary localisation
    Head B  which structural edit applied? conditioned on Head A
    Head C  by what mechanism?             conditioned on the pooled representation

Head B is conditioned on Head A by construction: the graph-level representation fed
to it includes a site-attention pooled vector whose weights are Head A's own
probabilities.  That is design principle P3 (localise before classifying) expressed
in the architecture rather than only in the loss.

Capacity is held deliberately low relative to corpus size (3 layers, 128 units).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .featurize import ATOM_FDIM, BOND_FDIM


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = torch.zeros(dim_size, src.shape[-1], dtype=src.dtype, device=src.device)
    return out.index_add_(0, index, src)


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    s = scatter_sum(src, index, dim_size)
    cnt = torch.zeros(dim_size, 1, dtype=src.dtype, device=src.device)
    cnt.index_add_(0, index, torch.ones(src.shape[0], 1, dtype=src.dtype,
                                        device=src.device))
    return s / cnt.clamp(min=1.0)


def scatter_max(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = torch.full((dim_size, src.shape[-1]), float("-inf"),
                     dtype=src.dtype, device=src.device)
    out = out.index_reduce_(0, index, src, "amax", include_self=True)
    return torch.nan_to_num(out, neginf=0.0)


def mlp(sizes, dropout: float = 0.0) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class MPNNLayer(nn.Module):
    """Edge-conditioned message passing with a GRU update."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float = 0.1):
        super().__init__()
        self.msg = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.gru = nn.GRUCell(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        m = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=-1))
        agg = scatter_sum(m, dst, h.shape[0])
        h = self.gru(self.drop(agg), h)
        return self.norm(h)


@dataclass
class ModelConfig:
    hidden: int = 128
    layers: int = 3
    dropout: float = 0.1
    n_rules: int = 1
    n_mechanisms: int = 1


class InverseInferenceGNN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.atom_in = nn.Sequential(nn.Linear(ATOM_FDIM, h), nn.ReLU(), nn.Linear(h, h))
        self.edge_in = nn.Sequential(nn.Linear(BOND_FDIM, h // 2), nn.ReLU())
        self.layers = nn.ModuleList(
            [MPNNLayer(h, h // 2, cfg.dropout) for _ in range(cfg.layers)])

        # Head A - atom level transformation site
        self.head_site = mlp([h, h, 1], cfg.dropout)

        # pooled graph representation: sum + mean + max + site-attention + site-pool
        pooled_dim = 5 * h
        self.head_rule = mlp([pooled_dim, h, h, cfg.n_rules], cfg.dropout)
        self.head_mech = mlp([pooled_dim, h, cfg.n_mechanisms], cfg.dropout)

    # ------------------------------------------------------------------ #
    def encode(self, batch) -> torch.Tensor:
        h = self.atom_in(batch.x)
        e = self.edge_in(batch.edge_attr)
        for layer in self.layers:
            h = layer(h, batch.edge_index, e)
        return h

    def forward(self, batch, teacher_site: bool = False) -> Dict[str, torch.Tensor]:
        h = self.encode(batch)
        site_logit = self.head_site(h).squeeze(-1)                 # [n_atoms]

        n = batch.n_graphs
        bi = batch.batch_idx
        attn = _segment_softmax(site_logit, bi, n).unsqueeze(-1)   # Head A -> Head B

        # Explicit site conditioning: which edit applied is identifiable only given
        # WHERE it applied (a product carrying both -OH and -Cl came from chlorination
        # or from hydroxylation depending on which atom changed).  During training the
        # true site is used (teacher forcing); at inference Head A's own probabilities
        # are, so Head B is conditioned on Head A in both regimes.
        w = batch.site if teacher_site else torch.sigmoid(site_logit)
        w = w.unsqueeze(-1)
        site_pool = (scatter_sum(h * w, bi, n)
                     / scatter_sum(w, bi, n).clamp(min=1e-6))

        pooled = torch.cat([
            scatter_sum(h, bi, n) / 10.0,
            scatter_mean(h, bi, n),
            scatter_max(h, bi, n),
            scatter_sum(h * attn, bi, n),
            site_pool,
        ], dim=-1)

        return {
            "site_logit": site_logit,
            "rule_logit": self.head_rule(pooled),
            "mech_logit": self.head_mech(pooled),
            "atom_h": h,
            "graph_h": pooled,
        }


def _segment_softmax(logit: torch.Tensor, index: torch.Tensor,
                     n_seg: int) -> torch.Tensor:
    m = scatter_max(logit.unsqueeze(-1), index, n_seg).squeeze(-1)
    z = torch.exp(logit - m[index])
    denom = scatter_sum(z.unsqueeze(-1), index, n_seg).squeeze(-1)
    return z / denom[index].clamp(min=1e-12)


# --------------------------------------------------------------------------- #
class MultiTaskLoss(nn.Module):
    """Weighted sum of the three head losses.

    The site head is heavily class-imbalanced (a handful of site atoms against every
    other heavy atom), so a positive weight is applied there; the rule head carries
    optional class weights for the long tail of rule frequencies.
    """

    def __init__(self, site_pos_weight: float = 8.0,
                 rule_class_weight: Optional[torch.Tensor] = None,
                 w_site: float = 1.0, w_rule: float = 1.0, w_mech: float = 0.5):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(site_pos_weight))
        self.rule_class_weight = rule_class_weight
        self.w_site, self.w_rule, self.w_mech = w_site, w_rule, w_mech

    def forward(self, out: Dict[str, torch.Tensor], batch) -> Tuple[torch.Tensor, Dict]:
        l_site = F.binary_cross_entropy_with_logits(
            out["site_logit"], batch.site, pos_weight=self.pos_weight.to(batch.site.device))
        w = (self.rule_class_weight.to(batch.rule.device)
             if self.rule_class_weight is not None else None)
        l_rule = F.cross_entropy(out["rule_logit"], batch.rule, weight=w)
        # Mechanism is masked (-100) wherever the source does not record the route.
        # Guessing a tag there would teach the head the library's default rather
        # than the chemistry (P6: absence of a rule is not evidence of absence).
        if bool((batch.mech >= 0).any()):
            l_mech = F.cross_entropy(out["mech_logit"], batch.mech, ignore_index=-100)
        else:
            l_mech = out["mech_logit"].sum() * 0.0
        total = self.w_site * l_site + self.w_rule * l_rule + self.w_mech * l_mech
        return total, {"loss": float(total.detach()), "site": float(l_site.detach()),
                       "rule": float(l_rule.detach()), "mech": float(l_mech.detach())}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
