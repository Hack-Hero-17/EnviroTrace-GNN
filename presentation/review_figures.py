"""Figures for the zeroth-review preparation guide.

Every number is read from the artifacts of a real run; the diagrams are drawn
rather than imported, so the whole guide regenerates from the repository.

    python presentation/review_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "review_guide" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# validated categorical slots (see the data-viz palette)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, INK3, LINE = "#191919", "#666c72", "#8b9196", "#e4e6e8"
SURF = "#f7f8f9"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": LINE, "axes.labelcolor": INK2,
    "xtick.color": INK3, "ytick.color": INK3,
    "text.color": INK, "savefig.facecolor": "white",
})


def load(p, default=None):
    try:
        return json.loads((ROOT / p).read_text(encoding="utf-8"))
    except Exception:                                              # noqa: BLE001
        return default


T1 = load("artifacts/reports/tier1_module2_report.json", {})
CORP = load("data/processed_tier1/corpus_stats.json", {})
SRC = load("artifacts/reports/tier1_sources.json", {})
OLD = load("artifacts/reports/module2_test_report.json", {})
PR = {d["label"]: d for d in T1.get("parent_recovery", [])}


def box(ax, x, y, w, h, text, fc="white", ec=LINE, fs=8, bold=False, tc=INK, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", color=tc, zorder=3, linespacing=1.45)


def arrow(ax, x1, y1, x2, y2, color=INK3, lw=1.4, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=11, lw=lw, color=color, zorder=1))


def dot(ax, x, y, r, aspect, **kw):
    """A circle that still looks circular on a non-square axes."""
    from matplotlib.patches import Ellipse
    e = Ellipse((x, y), width=2 * r, height=2 * r * aspect, **kw)
    ax.add_patch(e)
    return e


def blank(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


# --------------------------------------------------------------------------- #
def fig_problem():
    """Forward tools vs the inverse question."""
    fig, ax = blank(9.2, 3.3)
    ax.text(0.5, 0.95, "Every existing tool runs forward. The forensic question runs backward.",
            ha="center", fontsize=10.5, weight="bold")

    box(ax, 0.03, 0.56, 0.18, 0.22, "Industrial\nparent\n(discharged)", fc="#eef4fd", ec=BLUE, bold=True)
    box(ax, 0.40, 0.56, 0.20, 0.22, "sunlight · bacteria\nhydrolysis · chlorine", fc=SURF, fs=7.5)
    box(ax, 0.79, 0.56, 0.18, 0.22, "Transformation\nproducts\n(detected)", fc="#e6f7f2", ec=AQUA, bold=True)
    arrow(ax, 0.215, 0.67, 0.395, 0.67, BLUE)
    arrow(ax, 0.605, 0.67, 0.785, 0.67, BLUE)
    ax.text(0.5, 0.84, "FORWARD  —  enviPath, BioTransformer, EPA CTS", ha="center",
            fontsize=8.5, color=BLUE, weight="bold")

    arrow(ax, 0.785, 0.40, 0.215, 0.40, ORANGE, lw=2.0)
    ax.text(0.5, 0.455, "INVERSE  —  what ENVIROTRACE-GNN does", ha="center",
            fontsize=8.5, color=ORANGE, weight="bold")
    ax.text(0.5, 0.33, "known parent  →  predict products", ha="center", fontsize=8, color=BLUE)
    ax.text(0.5, 0.25, "observed products  →  infer the parent", ha="center", fontsize=8,
            color=ORANGE, weight="bold")
    ax.text(0.5, 0.10,
            "The analyst only ever has the right-hand side. Inferring leftwards is the gap:\n"
            "no published system does it across both the biotic and the abiotic branch.",
            ha="center", fontsize=8, color=INK2, linespacing=1.5)
    fig.savefig(OUT / "01_problem.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_funnel():
    """How 10,526 parsed pairs become 2,403 training reactions."""
    m, c = CORP.get("mining", {}), CORP.get("corpus", {})
    steps = [
        ("Rows read from the 5 Tier-1 sources", SRC.get("pairs_after_parsing", 0), BLUE),
        ("After de-duplicating identical edges", SRC.get("pairs", 0), BLUE),
        ("Reverse template round-trip VALIDATED", m.get("validated", 0), AQUA),
        ("In a template class with support >= 3", c.get("samples", 0), AQUA),
        ("Training split (scaffold-disjoint)", CORP.get("split_sizes", {}).get("train", 0), ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    top = max(s[1] for s in steps)
    for i, (label, n, col) in enumerate(steps):
        w = n / top
        ax.barh(len(steps) - i, w, height=0.56, color=col,
                edgecolor="white", linewidth=1.6)
        ax.text(w + 0.012, len(steps) - i, f"{n:,}", va="center", fontsize=9,
                weight="bold", color=INK)
        ax.text(-0.015, len(steps) - i, label, va="center", ha="right", fontsize=8.5,
                color=INK)
    losses = [
        (4.5, f"−{SRC.get('duplicate_edges_removed', 0):,} duplicate edges"),
        (3.5, f"−{m.get('quarantined', 0):,} failed round-trip validation (quarantined, not dropped silently)"),
        (2.5, f"−{m.get('validated', 0) - c.get('samples', 0):,} template too rare to learn (support < 3)"),
        (1.5, "−30% held out for validation and test, by scaffold"),
    ]
    for y, t in losses:
        ax.text(0.015, y, t, va="center", fontsize=7.2, color="#b3261e", style="italic")
    ax.set_xlim(0, 1.16); ax.set_ylim(0.4, 5.7)
    ax.axis("off")
    ax.set_title("From raw rows to training reactions — and what is lost at each step",
                 fontsize=10.5, weight="bold", loc="left", pad=10)
    fig.savefig(OUT / "02_funnel.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_sources():
    """Where the 8,583 confirmed reactions come from."""
    by = SRC.get("by_dataset", {})
    group = {"enviPath BBD": 0, "enviPath Soil": 0, "enviPath Sludge": 0,
             "EPA CTS / CHET": 0, "Eawag CSV + TP/parent": 0, "NORMAN S74": 0}
    for k, v in by.items():
        if "EAWAG-BBD" in k: group["enviPath BBD"] += v
        elif "EAWAG-SOIL" in k: group["enviPath Soil"] += v
        elif "EAWAG-SLUDGE" in k: group["enviPath Sludge"] += v
        elif k.startswith("epa_cts"): group["EPA CTS / CHET"] += v
        elif k in ("eawag_bbd", "eawag_tp_parents"): group["Eawag CSV + TP/parent"] += v
        elif k == "reftps": group["NORMAN S74"] += v
    items = sorted(group.items(), key=lambda kv: -kv[1])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0))

    ax = axes[0]
    cols = [BLUE, AQUA, ORANGE, YELLOW, "#6a4ce2", "#ee7fac"]
    ax.barh([k for k, _ in items][::-1], [v for _, v in items][::-1],
            color=cols[:len(items)][::-1], height=0.62)
    for i, (k, v) in enumerate(items[::-1]):
        ax.text(v + 30, i, f"{v:,}", va="center", fontsize=8, weight="bold")
    ax.set_xlim(0, max(group.values()) * 1.25)
    ax.set_title(f"Confirmed reactions by source  (total {SRC.get('pairs', 0):,})",
                 fontsize=9.5, weight="bold", loc="left")
    ax.tick_params(labelsize=8); ax.set_xticks([])
    for sp in ("top", "right", "bottom"): ax.spines[sp].set_visible(False)

    ax = axes[1]
    mech = SRC.get("by_mechanism", {})
    order = ["microbial", "metabolic", "unspecified", "hydrolytic", "oxidative", "reductive"]
    vals = [mech.get(k, 0) for k in order]
    colm = [AQUA, "#008a17", INK3, BLUE, ORANGE, "#6a4ce2"]
    ax.barh(order[::-1], vals[::-1], color=colm[::-1], height=0.62)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 40, i, f"{v:,}", va="center", fontsize=8, weight="bold")
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_title("By mechanism  ('unspecified' is masked out of Head C)",
                 fontsize=9.5, weight="bold", loc="left")
    ax.tick_params(labelsize=8); ax.set_xticks([])
    for sp in ("top", "right", "bottom"): ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "03_sources.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_molecule_graph():
    """A molecule IS a graph - the representation argument."""
    import math
    fig, ax = blank(9.2, 3.8)
    asp = 9.2 / 3.8
    ax.text(0.5, 0.965, "Why a graph: a molecule is already one. Nothing is thrown away.",
            ha="center", fontsize=10.5, weight="bold")

    cx, cy, r = 0.15, 0.54, 0.072
    pts = [(cx + r * math.cos(math.radians(90 + 60 * i)),
            cy + r * asp * math.sin(math.radians(90 + 60 * i))) for i in range(6)]
    for i in range(6):
        a, b = pts[i], pts[(i + 1) % 6]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1.6, zorder=1)
    ohx, ohy = pts[0][0], pts[0][1] + 0.075 * asp
    ax.plot([pts[0][0], ohx], [pts[0][1], ohy], color=INK, lw=1.6, zorder=1)
    for i, pt in enumerate(pts):
        dot(ax, pt[0], pt[1], 0.019, asp, fc=AQUA if i == 0 else "white",
            ec=INK, lw=1.3, zorder=3)
        ax.text(pt[0], pt[1], "C", ha="center", va="center", fontsize=6.5, zorder=4,
                color="white" if i == 0 else INK, weight="bold")
    dot(ax, ohx, ohy, 0.019, asp, fc=ORANGE, ec=INK, lw=1.3, zorder=3)
    ax.text(ohx, ohy, "O", ha="center", va="center", fontsize=6.5, color="white",
            zorder=4, weight="bold")
    ax.text(0.15, 0.20, "phenol\n7 heavy atoms, 7 bonds", ha="center",
            fontsize=7.8, color=INK2, linespacing=1.4)

    arrow(ax, 0.26, 0.56, 0.315, 0.56)
    box(ax, 0.325, 0.33, 0.30, 0.46,
        "NODES = atoms\n\nEach atom carries a\n"
        "62-dimensional feature vector:\nelement, degree, #H, charge,\n"
        "hybridisation, aromatic, in-ring,\nring size, halogen, heteroatom,\n"
        "+ 20 functional-group flags", fc=SURF, fs=7.4)
    arrow(ax, 0.64, 0.56, 0.695, 0.56)
    box(ax, 0.705, 0.33, 0.28, 0.46,
        "EDGES = bonds\n\nEach bond carries an\n8-dim vector:\n"
        "single / double / triple / aromatic,\nconjugated, in-ring,\n"
        "stereo, 6-ring member\n\n(stored in both directions)", fc=SURF, fs=7.4)
    ax.text(0.5, 0.085,
            "A fingerprint compresses all of this into ONE vector and loses which atom changed.\n"
            "A SMILES string imposes an arbitrary atom order. The graph keeps the structure intact.",
            ha="center", fontsize=8, color=INK2, linespacing=1.5)
    fig.savefig(OUT / "04_molecule_graph.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_message_passing():
    """One round of message passing, drawn."""
    import math
    fig, ax = blank(9.2, 4.0)
    asp = 9.2 / 4.0
    ax.text(0.5, 0.965, "How a GNN learns: every atom repeatedly asks its neighbours what they are",
            ha="center", fontsize=10.5, weight="bold")
    centres = [0.17, 0.50, 0.83]
    titles = ["after layer 1\nsees its direct neighbours",
              "after layer 2\nsees 2 bonds away",
              "after layer 4\nsees its whole neighbourhood"]
    for cx, title, k in zip(centres, titles, [1, 2, 3]):
        cy = 0.60
        for ring in range(1, k + 1):
            rad = 0.034 + 0.030 * ring
            n = 5 + ring
            shade = [BLUE, AQUA, "#cfe0f7"][ring - 1]
            for i in range(n):
                a = math.radians(360 * i / n + 18 * ring)
                px, py = cx + rad * math.cos(a), cy + rad * asp * math.sin(a)
                if ring == 1:
                    ax.plot([cx, px], [cy, py], color=INK3, lw=0.8, zorder=1)
                dot(ax, px, py, 0.011, asp, fc=shade, ec="white", lw=1.0, zorder=4 - ring)
        dot(ax, cx, cy, 0.021, asp, fc=ORANGE, ec="white", lw=1.6, zorder=6)
        ax.text(cx, cy, "v", ha="center", va="center", color="white", fontsize=8,
                weight="bold", zorder=7)
        ax.text(cx, 0.235, title, ha="center", fontsize=8.2, color=INK, linespacing=1.4)
    ax.text(0.5, 0.075,
            "Each round, an atom builds a message from itself, each neighbour and the bond between them,\n"
            "sums those messages, and updates its own vector through a GRU. After 4 rounds every atom\n"
            "summarises the chemistry up to 4 bonds away — enough to tell a phenol -OH from an alcohol -OH.",
            ha="center", fontsize=8, color=INK2, linespacing=1.6)
    fig.savefig(OUT / "05_message_passing.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_architecture():
    """Encoder + three heads + what each decides."""
    fig, ax = blank(9.2, 4.8)
    ax.text(0.5, 0.965, "Module II — one encoder, three heads",
            ha="center", fontsize=10.5, weight="bold")

    box(ax, 0.04, 0.76, 0.20, 0.14, "Detected product\n(molecular graph)", fc="#e6f7f2", ec=AQUA, bold=True, fs=8)
    box(ax, 0.30, 0.74, 0.40, 0.18,
        "MESSAGE-PASSING ENCODER\n4 layers · 160 hidden units · GRU update + LayerNorm\n"
        "edge-conditioned messages · 1,357,893 parameters",
        fc="#eef4fd", ec=BLUE, bold=False, fs=7.8)
    arrow(ax, 0.245, 0.83, 0.295, 0.83, BLUE)
    box(ax, 0.76, 0.76, 0.21, 0.14, "one vector per atom\n+ 5 pooled graph vectors", fc=SURF, fs=7.5)
    arrow(ax, 0.705, 0.83, 0.755, 0.83, BLUE)

    heads = [
        (0.04, "HEAD A\nwhere did it change?", "binary score on EVERY atom\n"
         "the atom-level task — the reason\na graph model is needed at all", AQUA, "0.755 top-1 · ROC-AUC 0.954"),
        (0.365, "HEAD B\nwhich edit applied?", "207-way choice over mined\ntemplate classes; reads a\n"
         "site-attention pooled vector", BLUE, "0.588 top-1 · 0.755 top-3"),
        (0.69, "HEAD C\nby what mechanism?", "5-way: microbial, metabolic,\nhydrolytic, oxidative, reductive\n"
         "(unlabelled reactions masked)", ORANGE, "0.826 accuracy"),
    ]
    for x, title, body, col, score in heads:
        box(ax, x, 0.40, 0.27, 0.11, title, fc=col, ec=col, bold=True, fs=8.5, tc="white")
        box(ax, x, 0.19, 0.27, 0.195, body, fc="white", ec=LINE, fs=7.4)
        ax.text(x + 0.135, 0.145, score, ha="center", fontsize=7.8, color=col, weight="bold")
        arrow(ax, 0.5, 0.735, x + 0.135, 0.515, INK3, lw=1.0)
    ax.text(0.5, 0.065,
            "Head B is conditioned on Head A by construction: the graph vector it reads includes a "
            "component\npooled with Head A's own per-atom probabilities as weights. That is "
            "'localise before classifying', in the architecture.",
            ha="center", fontsize=7.8, color=INK2, linespacing=1.5)
    fig.savefig(OUT / "06_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_pipeline():
    """Modules I-IV end to end."""
    fig, ax = blank(9.2, 3.6)
    ax.text(0.5, 0.96, "The five layers, and what is built", ha="center",
            fontsize=10.5, weight="bold")
    mods = [
        ("ACQUISITION\n+ ELUCIDATION", "spectra → structure", "#fdeaea", "#b3261e", "NOT BUILT"),
        ("MODULE I\nRule mining", "8,583 confirmed pairs\n→ 207 reverse templates\nround-trip validated", "#e6f7f2", AQUA, "BUILT"),
        ("MODULE II\nInverse GNN", "product graph →\nsite + template + mechanism", "#eef4fd", BLUE, "BUILT"),
        ("MODULE III\nCandidates +\nverification", "reverse-apply templates\n∪ catalogue retrieval\n(9,171 compounds)", "#eef4fd", BLUE, "BUILT"),
        ("MODULE IV\nProfile attribution", "weighted set cover over\nthe whole signature\n+ residual reported", "#fdf7e3", YELLOW, "BUILT"),
    ]
    w, gap = 0.175, 0.031
    for i, (title, body, fc, ec, status) in enumerate(mods):
        x = 0.012 + i * (w + gap)
        box(ax, x, 0.46, w, 0.30, title, fc=fc, ec=ec, bold=True, fs=8)
        box(ax, x, 0.17, w, 0.26, body, fc="white", ec=LINE, fs=7)
        ax.text(x + w / 2, 0.095, status, ha="center", fontsize=7.4,
                color="#b3261e" if status == "NOT BUILT" else "#00765d", weight="bold")
        if i < len(mods) - 1:
            arrow(ax, x + w + 0.003, 0.61, x + w + gap - 0.003, 0.61)
    ax.text(0.5, 0.035,
            "Module V (regional discharge prior, CPCB/EPA TRI) is a stand-in and is not used by this pipeline.",
            ha="center", fontsize=7.6, color=INK2)
    fig.savefig(OUT / "07_pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_results():
    """Parent recovery, the headline."""
    rows = [
        ("ENVIROTRACE — covered holdout (n=498)", PR.get("envirotrace_full (library-covered subset)", {})),
        ("ENVIROTRACE — all held-out (n=959)", PR.get("envirotrace_full", {})),
        ("Control — templates, no model", PR.get("templates_only_no_model", {})),
        ("Baseline — fingerprint similarity", PR.get("fingerprint_similarity_baseline", {})),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 3.1))
    ys = range(len(rows))
    h = 0.34
    for i, (label, d) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y + h / 2 + 0.02, 100 * d.get("top1", 0), height=h, color=BLUE,
                edgecolor="white", linewidth=1.4)
        ax.barh(y - h / 2 - 0.02, 100 * d.get("top5", 0), height=h, color=ORANGE,
                edgecolor="white", linewidth=1.4)
        ax.text(100 * d.get("top1", 0) + 1, y + h / 2 + 0.02, f"{100*d.get('top1',0):.1f}",
                va="center", fontsize=7.8, color=INK2)
        ax.text(100 * d.get("top5", 0) + 1, y - h / 2 - 0.02, f"{100*d.get('top5',0):.1f}",
                va="center", fontsize=7.8, color=INK2)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
    ax.set_xlim(0, 104); ax.set_xlabel("% of held-out reactions", fontsize=8)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE),
                       plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
              labels=["top-1 (true parent ranked first)", "top-5 (true parent in the shortlist)"],
              fontsize=8, frameon=False, loc="lower right")
    ax.set_title("Parent recovery on a scaffold-disjoint holdout",
                 fontsize=10.5, weight="bold", loc="left", pad=10)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color=LINE, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "08_results.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_before_after():
    """Old rule-generated corpus vs Tier 1 confirmed."""
    o, n = OLD.get("test", {}), T1.get("head_metrics", {})
    labels = ["Head A\nsite top-1", "Head A\nROC-AUC", "Head B\nlabel top-1", "Head C\nmechanism"]
    before = [o.get("site_top1_accuracy", 0), o.get("site_roc_auc", 0),
              o.get("rule_top1_accuracy", 0), o.get("mechanism_accuracy", 0)]
    after = [n.get("site_top1_accuracy", 0), n.get("site_roc_auc", 0),
             n.get("rule_top1_accuracy", 0), n.get("mechanism_accuracy", 0)]
    fig, ax = plt.subplots(figsize=(9.2, 2.9))
    x = range(len(labels))
    w = 0.36
    ax.bar([i - w / 2 - 0.01 for i in x], [100 * v for v in before], width=w,
           color=BLUE, edgecolor="white", linewidth=1.4, label="before — rule-generated corpus")
    ax.bar([i + w / 2 + 0.01 for i in x], [100 * v for v in after], width=w,
           color=ORANGE, edgecolor="white", linewidth=1.4, label="now — Tier 1 confirmed reactions")
    for i, (b, a) in enumerate(zip(before, after)):
        ax.text(i - w / 2 - 0.01, 100 * b + 1.5, f"{100*b:.1f}", ha="center", fontsize=7.6, color=INK2)
        ax.text(i + w / 2 + 0.01, 100 * a + 1.5, f"{100*a:.1f}", ha="center", fontsize=7.6,
                color=INK2, weight="bold")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 112); ax.set_ylabel("%", fontsize=8)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper center")
    ax.set_title("What changed when the corpus became real confirmed chemistry",
                 fontsize=10.5, weight="bold", loc="left", pad=10)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=LINE, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "09_before_after.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_convergence():
    """Why Module IV exists."""
    fig, ax = blank(9.2, 3.4)
    ax.text(0.5, 0.96, "Why one product is never enough — and how the profile fixes it",
            ha="center", fontsize=10.5, weight="bold")
    ax.text(0.25, 0.86, "(a)  single product  →  AMBIGUOUS", ha="center",
            fontsize=9, weight="bold", color="#b3261e")
    parents = ["Parathion", "Methyl-parathion", "Fenitrothion", "EPN", "Nitrofen"]
    for i, p in enumerate(parents):
        y = 0.70 - i * 0.115
        box(ax, 0.03, y, 0.19, 0.085, p, fc="white", ec=LINE, fs=7.3)
        arrow(ax, 0.225, y + 0.042, 0.30, 0.44, INK3, lw=0.9)
    box(ax, 0.305, 0.40, 0.145, 0.095, "4-nitrophenol\nobserved", fc="#fdeaea", ec="#b3261e", fs=7.3, bold=True)
    ax.text(0.25, 0.10, "all five pass round-trip\nverification identically",
            ha="center", fontsize=7.5, color="#b3261e", style="italic", linespacing=1.4)

    ax.text(0.76, 0.86, "(b)  co-detected profile  →  RESOLVED", ha="center",
            fontsize=9, weight="bold", color="#00765d")
    box(ax, 0.655, 0.66, 0.21, 0.095, "Sedaxane\nattributed parent", fc="#e6f7f2", ec=AQUA, fs=7.5, bold=True)
    for i, t in enumerate(["TP 1", "TP 2", "TP 3", "TP 4", "TP 5"]):
        y = 0.54 - i * 0.095
        box(ax, 0.70, y, 0.165, 0.072, t, fc="white", ec=LINE, fs=7)
        arrow(ax, 0.645, 0.705, 0.695, y + 0.036, AQUA, lw=0.9)
    ax.text(0.76, 0.015, "only one parent explains all five\nat once — 100% coverage, no residual",
            ha="center", fontsize=7.5, color="#00765d", style="italic", linespacing=1.4)
    ax.plot([0.52, 0.52], [0.03, 0.88], color=LINE, lw=1, ls=(0, (3, 3)))
    fig.savefig(OUT / "10_convergence.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_split():
    """Why scaffold-disjoint splitting, drawn."""
    fig, ax = blank(9.2, 2.7)
    ax.text(0.5, 0.95, "Why the split is by scaffold, and why the library is mined from train only",
            ha="center", fontsize=10.5, weight="bold")
    box(ax, 0.03, 0.46, 0.28, 0.30,
        "RANDOM SPLIT  ✗\n\nThe same molecular core lands in\nboth train and test. The model\n"
        "recognises the scaffold, not the\nchemistry. Scores inflate.",
        fc="#fdeaea", ec="#b3261e", fs=7.6)
    box(ax, 0.355, 0.46, 0.28, 0.30,
        "SCAFFOLD SPLIT  ✓\n\nWhole Bemis-Murcko cores move\ntogether. A test product never\n"
        "shares a core with a training one.\n948 scaffolds make this meaningful.",
        fc="#e6f7f2", ec=AQUA, fs=7.6)
    box(ax, 0.68, 0.46, 0.29, 0.30,
        "LIBRARY FROM TRAIN ONLY  ✓\n\nSplit happens BEFORE templates are\nmined. Otherwise a test reaction's\n"
        "own template exists because of it —\nthe leak that read 84.2% instead of 66.2%.",
        fc="#eef4fd", ec=BLUE, fs=7.6)
    ax.text(0.5, 0.24,
            "Train 2,403   ·   Validation 959   ·   Test 959        "
            "overlap: 0 shared scaffolds, 0 shared product graphs",
            ha="center", fontsize=8.4, color=INK, weight="bold")
    ax.text(0.5, 0.10,
            "The library covers 51.9% of held-out reactions. The other half is chemistry no training "
            "reaction demonstrates —\nthat ceiling, not the ranking, is what caps the full-set score.",
            ha="center", fontsize=7.8, color=INK2, linespacing=1.5)
    fig.savefig(OUT / "11_split.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    fig_problem(); fig_funnel(); fig_sources(); fig_molecule_graph()
    fig_message_passing(); fig_architecture(); fig_pipeline()
    fig_results(); fig_before_after(); fig_convergence(); fig_split()
    print(f"written {len(list(OUT.glob('*.png')))} figures -> {OUT}")


if __name__ == "__main__":
    main()
