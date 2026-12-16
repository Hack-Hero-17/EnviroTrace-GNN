"""Result figures.  Light surface, fixed categorical hue order, one axis per panel."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e4e4e4"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def _style(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, axis="y")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    if title:
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=10, loc="left", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=8)


def training_curves(history: List[Dict], outpath: Path) -> Path:
    ep = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True,
                                   facecolor=SURFACE)
    _style(ax1, "Validation accuracy per epoch (scaffold-split holdout)", "", "accuracy")
    series = [("valid_site_top1", "site (Head A)"),
              ("valid_rule_top1", "rule top-1 (Head B)"),
              ("valid_mech", "mechanism (Head C)")]
    for i, (key, label) in enumerate(series):
        y = [h[key] for h in history]
        ax1.plot(ep, y, color=SERIES[i], linewidth=2, label=label)
        ax1.annotate(f"{label}  {y[-1]:.2f}", (ep[-1], y[-1]),
                     xytext=(4, 0), textcoords="offset points",
                     color=TEXT_SECONDARY, fontsize=7, va="center")
    ax1.set_ylim(0, 1.05)
    ax1.legend(frameon=False, fontsize=7, labelcolor=TEXT_SECONDARY, loc="lower right")

    _style(ax2, "Training loss per epoch", "epoch", "loss")
    for i, (key, label) in enumerate([("train_site", "site"), ("train_rule", "rule"),
                                      ("train_mech", "mechanism")]):
        ax2.plot(ep, [h[key] for h in history], color=SERIES[i], linewidth=2, label=label)
    ax2.legend(frameon=False, fontsize=7, labelcolor=TEXT_SECONDARY)

    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return outpath


def per_mechanism_bars(per_mechanism: Dict[str, Dict], outpath: Path) -> Path:
    mechs = list(per_mechanism.keys())
    metrics = [("site_top1", "site (Head A)"), ("rule_top1", "rule top-1 (Head B)"),
               ("mechanism", "mechanism (Head C)")]
    fig, ax = plt.subplots(figsize=(6.8, 3.6), facecolor=SURFACE)
    _style(ax, "Test accuracy by transformation mechanism", "", "accuracy")
    w = 0.26
    for i, (key, label) in enumerate(metrics):
        xs = [j + (i - 1) * (w + 0.02) for j in range(len(mechs))]
        ax.bar(xs, [per_mechanism[m][key] for m in mechs], width=w,
               color=SERIES[i], label=label, edgecolor=SURFACE, linewidth=1.2)
    ax.set_xticks(range(len(mechs)))
    ax.set_xticklabels([f"{m}\n(n={per_mechanism[m]['n']})" for m in mechs],
                       fontsize=7, color=TEXT_SECONDARY)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7, labelcolor=TEXT_SECONDARY, ncols=3,
              loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return outpath


def baseline_comparison(rows: Sequence[Dict], outpath: Path) -> Path:
    """rows: [{'name': str, 'value': float}] - one measure, one hue."""
    rows = sorted(rows, key=lambda r: r["value"])
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(rows) + 1.4), facecolor=SURFACE)
    _style(ax, "Rule top-1 accuracy: GNN against non-model baselines", "accuracy", "")
    ax.grid(True, color=GRID, linewidth=0.8, axis="x")
    ax.grid(False, axis="y")
    ys = range(len(rows))
    colors = [SERIES[0] if r["name"].startswith("ENVIROTRACE") else "#b8b8b8"
              for r in rows]
    ax.barh(list(ys), [r["value"] for r in rows], color=colors, height=0.55,
            edgecolor=SURFACE, linewidth=1.2)
    for y, r in zip(ys, rows):
        ax.annotate(f"{r['value']:.3f}", (r["value"], y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8,
                    color=TEXT_PRIMARY)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r["name"] for r in rows], fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlim(0, 1.05)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return outpath


def corpus_composition(by_mechanism: Dict[str, int], outpath: Path) -> Path:
    items = sorted(by_mechanism.items(), key=lambda kv: -kv[1])
    fig, ax = plt.subplots(figsize=(6.0, 3.2), facecolor=SURFACE)
    _style(ax, "Labelled corpus composition by mechanism", "", "reactions")
    ax.bar([k for k, _ in items], [v for _, v in items], color=SERIES[0],
           width=0.6, edgecolor=SURFACE, linewidth=1.2)
    for i, (_, v) in enumerate(items):
        ax.annotate(str(v), (i, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT_PRIMARY)
    ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return outpath


def draw_site_prediction(smiles: str, site_probs: Sequence[float],
                         true_site: Sequence[int], outpath: Path,
                         threshold: float = 0.5) -> Path:
    """Molecule image with the predicted transformation site highlighted."""
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return outpath
    pred = [i for i, p in enumerate(site_probs) if p >= threshold]
    if not pred and site_probs:
        pred = [max(range(len(site_probs)), key=lambda i: site_probs[i])]
    colors, highlights = {}, []
    for i in set(pred) | set(true_site):
        highlights.append(i)
        if i in pred and i in true_site:
            colors[i] = (0.0, 0.72, 0.58)      # hit   - aqua
        elif i in pred:
            colors[i] = (0.96, 0.45, 0.19)     # false positive - orange
        else:
            colors[i] = (0.75, 0.75, 0.75)     # missed site - grey
    d = rdMolDraw2D.MolDraw2DCairo(520, 380)
    d.drawOptions().addStereoAnnotation = False
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, mol, highlightAtoms=highlights, highlightAtomColors=colors)
    d.FinishDrawing()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_bytes(d.GetDrawingText())
    return outpath
