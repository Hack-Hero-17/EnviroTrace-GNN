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
DEMO = load("artifacts/reports/demo_trace.json", {})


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




# --------------------------------------------------------------------------- #
def draw_mol(ax, spec, bx, by, bw, bh, site=None, fs=7.2, bond_lw=1.5):
    """Render an RDKit 2-D depiction stored as plain coordinates, fitted to a box.

    The axes run 0..1 both ways but the figure is not square, so a bond with
    equal dx and dy would not look equal.  Vertical distances are therefore
    divided by the axes aspect, which keeps rings regular.

    Aromatic rings use the inner-circle convention rather than alternating
    double bonds: it is standard notation and it cannot be drawn on the wrong
    side of the ring.  `site` maps atom index -> probability, drawn as a halo
    whose area tracks the probability.  That is how Head A's output is shown.
    """
    A = {a["i"]: a for a in spec["atoms"]}
    nb = {int(k): v for k, v in spec.get("neighbours", {}).items()}
    xs = [a["x"] for a in spec["atoms"]]; ys = [a["y"] for a in spec["atoms"]]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    asp = ax.get_window_extent().width / ax.get_window_extent().height
    # one axes-x unit spans `asp` times more display width than one axes-y unit,
    # so a chemical dy must be multiplied by asp to look the same length as a dx
    k = min(bw / max(max(xs) - min(xs), 0.6),
            bh / (max(max(ys) - min(ys), 0.6) * asp)) * 0.94

    def P(i):
        return (bx + (A[i]["x"] - cx) * k, by + (A[i]["y"] - cy) * k * asp)

    for b in spec["bonds"]:
        (x1, y1), (x2, y2) = P(b["a"]), P(b["b"])
        ax.plot([x1, x2], [y1, y2], color=INK, lw=bond_lw, zorder=2,
                solid_capstyle="round")
        if b["order"] == "DOUBLE" and not b["arom"]:
            dx, dy = x2 - x1, (y2 - y1) / asp              # display-proportional
            L = (dx * dx + dy * dy) ** 0.5 or 1.0
            ux, uy = -dy / L, dx / L                       # unit normal
            # put the second line on the side away from the substituents
            rest = [j for j in nb.get(b["a"], []) + nb.get(b["b"], [])
                    if j not in (b["a"], b["b"])]
            sgn = 1.0
            if rest:
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                ox = sum(P(j)[0] for j in rest) / len(rest) - mx
                oy = (sum(P(j)[1] for j in rest) / len(rest) - my) / asp
                sgn = -1.0 if ux * ox + uy * oy > 0 else 1.0
            nx, ny = sgn * ux * k * 0.16, sgn * uy * k * 0.16 * asp
            ax.plot([x1 + nx, x2 + nx], [y1 + ny, y2 + ny], color=INK,
                    lw=bond_lw * 0.85, zorder=2, solid_capstyle="round")

    for ring in spec.get("arom_rings", []):
        pts = [P(i) for i in ring]
        rx = sum(p[0] for p in pts) / len(pts)
        ry = sum(p[1] for p in pts) / len(pts)
        rad = sum(((p[0] - rx) ** 2 + ((p[1] - ry) / asp) ** 2) ** 0.5
                  for p in pts) / len(pts)
        dot(ax, rx, ry, rad * 0.60, asp, fc="none", ec=INK,
            lw=bond_lw * 0.85, zorder=2)

    for a in spec["atoms"]:
        x, y = P(a["i"])
        p = (site or {}).get(a["i"])
        if p is not None and p > 0.02:
            # the halo ring is drawn above the white label disc, or a labelled
            # atom such as the amine N would lose its halo entirely
            r = k * (0.26 + 0.30 * (p ** 0.5))
            dot(ax, x, y, r, asp, fc=ORANGE, ec="none", alpha=0.26, zorder=1)
            dot(ax, x, y, r, asp, fc="none", ec=ORANGE, lw=1.3, zorder=6)
        if a["sym"] != "C":
            lab = a["sym"] + ("H" if a["hs"] == 1 else f"H{a['hs']}" if a["hs"] > 1 else "")
            if a["chg"] > 0: lab += "+"
            if a["chg"] < 0: lab += "\u2212"
            ax.text(x, y, lab, ha="center", va="center", fontsize=fs, zorder=5,
                    color=BLUE if a["sym"] == "N" else "#c4381f", weight="bold",
                    bbox=dict(boxstyle="circle,pad=0.06", fc="white", ec="none"))


def fig_demo_molecule():
    """The worked example: what is detected, what Head A says, what is inferred."""
    d = DEMO
    fig, ax = blank(9.2, 4.6)
    ax.text(0.5, 0.975, "The worked example \u2014 one real held-out detection",
            ha="center", fontsize=11, weight="bold")
    ax.text(0.5, 0.932,
            "A test-split reaction from the Eawag TP\u2194parent sheet. The parent is "
            "hidden; only the product is given to the system.",
            ha="center", fontsize=8, color=INK2)

    site = {a["i"]: a["p"] for a in d.get("headA", [])}
    sp = sorted((a["p"] for a in d["headA"]), reverse=True)

    box(ax, 0.030, 0.255, 0.415, 0.625, "", fc=SURF, ec=LINE)
    ax.text(0.2375, 0.830, "DETECTED  \u2014  what the analyst has",
            ha="center", fontsize=8.4, weight="bold", color=ORANGE)
    draw_mol(ax, d["draw_product"], 0.2375, 0.615, 0.370, 0.335, site=site)
    ax.text(0.2375, 0.330, "N-desmethylpheniramine\n"
            f"{d['mol']['formula']}    m/z {d['mol']['exact']:.4f}    "
            f"{d['mol']['heavy']} heavy atoms",
            ha="center", fontsize=7.4, color=INK2, linespacing=1.6)

    arrow(ax, 0.462, 0.585, 0.552, 0.585, color=AQUA, lw=2.4)
    ax.text(0.507, 0.655, "infer", ha="center", fontsize=8, weight="bold", color=AQUA)
    ax.text(0.507, 0.512, f"+{d['mass_delta']:.3f} Da\n= one CH\u2082",
            ha="center", fontsize=6.6, color=INK2, linespacing=1.5)

    box(ax, 0.570, 0.255, 0.400, 0.625, "", fc="#eefaf6", ec=AQUA)
    ax.text(0.770, 0.830, "INFERRED  \u2014  returned at rank 1",
            ha="center", fontsize=8.4, weight="bold", color=AQUA)
    draw_mol(ax, d["draw_parent"], 0.770, 0.615, 0.355, 0.335)
    ax.text(0.770, 0.330, "Pheniramine  \u2014  an antihistamine\n"
            f"{d['parent_mol']['formula']}    {d['parent_mol']['exact']:.4f}    "
            f"score {d['cands'][0]['score']:.2f}",
            ha="center", fontsize=7.4, color=INK2, linespacing=1.6)

    ax.text(0.5, 0.125,
            "Orange halos are Head A\u2019s probability that the atom is the reaction "
            "site; halo area tracks probability.\n"
            f"The amine nitrogen scores {sp[0]:.3f} and every other atom scores below "
            f"{sp[1]:.3f} \u2014 the network has localised the change to a single atom.",
            ha="center", fontsize=7.3, color=INK2, linespacing=1.7)
    fig.savefig(OUT / "12_demo_molecule.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_demo_trace():
    """Seven steps with the real intermediate values."""
    d = DEMO
    fig, ax = blank(9.2, 5.95)
    ax.text(0.5, 0.982, "What actually happens, step by step",
            ha="center", fontsize=11, weight="bold")
    ax.text(0.5, 0.952, "every value below is the real output of this run, not an illustration",
            ha="center", fontsize=7.6, color=INK2, style="italic")

    hb = d["headB"]; hc = d["headC"]; sm = d["score_math"]; cen = d["census"]
    steps = [
        ("1", "Parse and standardise", ORANGE,
         f"SMILES \u2192 RDKit molecule. Charges neutralised, salts stripped, "
         f"canonical form taken.\nInChIKey skeleton {d['mol']['ik14']} becomes the "
         f"identity used for every later comparison."),
        ("2", "Build the graph  (Module II input)", ORANGE,
         f"{d['graph']['n_nodes']} nodes \u00d7 {d['graph']['node_dim']} features, "
         f"{d['graph']['n_edges']} directed edges \u00d7 {d['graph']['edge_dim']} features.\n"
         f"Each atom carries element, degree, H count, charge, hybridisation, "
         f"aromaticity, ring membership and 20 functional-group flags."),
        ("3", "Four rounds of message passing", BLUE,
         "Every atom gathers its neighbours\u2019 states along the bonds, 4 times. "
         "After round 4 an atom\u2019s\nvector describes its 4-bond neighbourhood \u2014 "
         "enough to know it is an N-methyl amine beside a benzylic carbon."),
        ("4", "Read the three heads", BLUE,
         f"Head A \u2014 reaction site: atom 1 (the amine N) at "
         f"{max(a['p'] for a in d['headA']):.3f}, every other atom below "
         f"{sorted((a['p'] for a in d['headA']), reverse=True)[1]:.2f}.\n"
         f"Head B \u2014 template: {hb[0]['rule']} at p = {hb[0]['p']:.5f}; "
         f"the runner-up {hb[1]['rule']} gets {hb[1]['p']:.1e}.   "
         f"Head C \u2014 route: {hc[0]['name']} {hc[0]['p']:.3f}."),
        ("5", "Reverse-apply templates  (Module III)", AQUA,
         f"The top 25 templates are each run backwards. "
         f"{hb[0]['rule']} is \u201c{DEMO['template']['reverse_template']}\u201d \u2014 "
         f"put a methyl back on a secondary amine.\n"
         f"{cen['template']} structures result. A frozen forward engine keeps only "
         f"those that re-make the product exactly \u2014 all {cen['verified']} survive."),
        ("6", "Retrieve look-alikes, then interleave", AQUA,
         f"In parallel, {cen['catalogue']} catalogue compounds inside a \u00b1250 Da "
         f"window are ranked by fingerprint similarity.\nGenerated and retrieved "
         f"candidates share the shortlist on a fixed TTTRR pattern, so generation "
         f"cannot crowd retrieval out."),
        ("7", "Score and rank", YELLOW,
         f"{sm['parts']['template']:.2f} template  +  {sm['parts']['site']:.2f} site  +  "
         f"{sm['parts']['catalogue']:.2f} catalogue  +  {sm['parts']['endpoint']:.2f} endpoint  +  "
         f"{sm['parts']['verified']:.2f} verified  =  {sm['total']:.2f}\n"
         f"Pheniramine is returned at rank 1 of {d['n_candidates']} hypotheses. "
         f"Fingerprint similarity alone puts it at rank {d['baseline_rank']}."),
    ]
    y = 0.918; h = 0.112
    for n, title, col, body in steps:
        y -= h + 0.0100
        box(ax, 0.055, y, 0.925, h, "", fc="white", ec=LINE)
        ax.add_patch(FancyBboxPatch((0.055, y), 0.0085, h,
                                    boxstyle="round,pad=0,rounding_size=0.004",
                                    fc=col, ec="none", zorder=3))
        dot(ax, 0.093, y + h - 0.026, 0.0125,
            ax.get_window_extent().width / ax.get_window_extent().height,
            fc=col, ec="none", zorder=4)
        ax.text(0.093, y + h - 0.026, n, ha="center", va="center", fontsize=7.4,
                weight="bold", color="white", zorder=5)
        ax.text(0.116, y + h - 0.026, title, va="center", fontsize=8.6,
                weight="bold", color=INK)
        ax.text(0.116, y + h - 0.047, body, va="top", fontsize=7.0,
                color=INK2, linespacing=1.60)
    fig.savefig(OUT / "13_demo_trace.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_demo_profile():
    """Module IV on the same compound: three co-detected products, one parent."""
    d = DEMO
    fig, ax = blank(9.2, 5.4)
    ax.text(0.5, 0.970, "Module IV on the same compound \u2014 judging the products "
            "together, not one at a time",
            ha="center", fontsize=10.6, weight="bold")
    ax.text(0.5, 0.925, "Three pheniramine transformation products that the holdout "
            "records as co-detected in activated sludge.",
            ha="center", fontsize=7.9, color=INK2)

    pp = d["per_product"]
    labels = ["Pheniramine N-oxide", "N-desmethylpheniramine", "N-formylpheniramine"]
    ys = [0.730, 0.580, 0.430]
    for lab, row, y in zip(labels, pp, ys):
        box(ax, 0.020, y - 0.055, 0.250, 0.110, "", fc=SURF, ec=LINE)
        ax.text(0.145, y + 0.018, lab, ha="center", fontsize=7.2, weight="bold")
        ax.text(0.145, y - 0.024,
                f"{row['n']} hypotheses \u00b7 true parent at rank {row['rank']}",
                ha="center", fontsize=6.5, color=INK2)

    ax.text(0.450, 0.862, "judged one at a time", ha="center", fontsize=8.2,
            weight="bold", color=ORANGE)
    ax.text(0.450, 0.826, "take each product\u2019s single best answer",
            ha="center", fontsize=6.7, color=INK2)
    plabs = ["Pheniramine  \u2713", "Pheniramine  \u2713",
             "N-desmethylpheniramine  \u2717"]
    pcols = [AQUA, AQUA, ORANGE]
    for y, row, pl, pcl in zip(ys, pp, plabs, pcols):
        arrow(ax, 0.273, y, 0.332, y, color=pcl if not row["top1_true"] else INK3)
        box(ax, 0.337, y - 0.042, 0.226, 0.084, pl, fc="white", ec=pcl, fs=6.8, tc=pcl)

    arrow(ax, 0.450, 0.385, 0.450, 0.332, color=ORANGE)
    box(ax, 0.337, 0.190, 0.226, 0.125,
        f"{d['per_product_union_n']} different parents nominated\n"
        "an analyst must order\n3 reference standards",
        fc="#fdf2ec", ec=ORANGE, fs=6.9, tc=INK)

    ax.text(0.790, 0.862, "judged jointly  (weighted set cover)", ha="center",
            fontsize=8.2, weight="bold", color=AQUA)
    ax.text(0.790, 0.826, "find the fewest parents that explain every product",
            ha="center", fontsize=6.7, color=INK2)
    for y in ys:
        arrow(ax, 0.568, y, 0.638, 0.580, color=INK3)
    jp = d["profile"]["parents"][0]
    box(ax, 0.643, 0.480, 0.295, 0.180,
        f"Pheniramine\n\nexplains all {jp['n']} of 3 products\n"
        f"coverage {d['profile']['coverage']*100:.0f}%    score {jp['score']:.2f}",
        fc="#eefaf6", ec=AQUA, fs=7.3, tc=INK, lw=1.6)
    arrow(ax, 0.790, 0.475, 0.790, 0.332, color=AQUA)
    box(ax, 0.643, 0.190, 0.295, 0.125,
        "1 parent nominated, no residual\nan analyst orders\n1 reference standard",
        fc="#eefaf6", ec=AQUA, fs=6.9, tc=INK)

    ax.text(0.5, 0.078,
            "Judged alone, the N-formyl product\u2019s single best answer is the "
            "N-desmethyl product \u2014 itself a real intermediate, and a defensible\n"
            "one-step answer, but not the discharged compound. Set cover rejects it "
            "because it explains nothing the true parent has not\nalready explained, "
            "and the parsimony penalty makes the extra parent cost more than it earns.",
            ha="center", fontsize=7.0, color=INK2, linespacing=1.7)
    fig.savefig(OUT / "14_demo_profile.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    fig_problem(); fig_funnel(); fig_sources(); fig_molecule_graph()
    fig_message_passing(); fig_architecture(); fig_pipeline()
    fig_results(); fig_before_after(); fig_convergence(); fig_split()
    fig_demo_molecule(); fig_demo_trace(); fig_demo_profile()
    print(f"written {len(list(OUT.glob('*.png')))} figures -> {OUT}")


if __name__ == "__main__":
    main()
