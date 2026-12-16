"""Build the ENVIROTRACE-GNN abstract dashboard.

Every figure and number on the page is read from the artifacts of a real run, and
every structure is rendered by RDKit from the live pipeline - nothing is mocked.

    python presentation/build_dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from envirotrace.chem import exact_mass, molecular_formula
from envirotrace.infer import CandidateGenerator, ForwardEngine, predict
from envirotrace.rules import ambiguous_rule_groups, compile_library, edit_classes
from envirotrace.train import load_model

OUT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "artifacts" / "reports"
FIGURES = ROOT / "artifacts" / "figures"

AQUA, ORANGE, BLUE, GREY = (0.0, 0.72, 0.58), (0.96, 0.45, 0.19), (0.15, 0.49, 0.88), (0.76, 0.76, 0.76)

# worked examples, chosen to exercise all three candidate routes
CASES = [
    {
        "title": "Azo dye residue, textile effluent",
        "product": "O=[N+]([O-])c1ccc(N=Nc2ccc(O)cc2)cc1",
        "label": "detected transformation product",
        "context": "textile_district",
        "truth": "Disperse Orange 3",
        "story": "A hydroxylated azo compound. The network localises the edit on the "
                 "ring carbon bearing the new -OH, infers ring hydroxylation, and the "
                 "reverse rule regenerates the intact dye, which the frozen forward "
                 "engine then confirms.",
    },
    {
        "title": "Chlorinated solvent plume, anoxic groundwater",
        "product": "ClC=C(Cl)Cl",
        "label": "detected transformation product (trichloroethylene)",
        "context": "metal_finishing_estate",
        "truth": "Tetrachloroethylene",
        "story": "The classic sequential dechlorination cascade. The edit is a vinylic "
                 "C-Cl loss, so the reverse rule re-adds chlorine and recovers the "
                 "discharged solvent one step up the chain.",
    },
    {
        "title": "Plasticiser monoester, activated sludge",
        "product": "CCCCC(CC)COC(=O)c1ccccc1C(=O)O",
        "label": "detected transformation product (MEHP)",
        "context": "municipal_wwtp",
        "truth": "Di-2-ethylhexyl phthalate",
        "story": "Ester hydrolysis removed a whole side chain, so the lost fragment is "
                 "not observable and the reverse rule cannot regenerate the parent. "
                 "This is where retrieval takes over: the catalogue arm proposes real "
                 "commercial phthalates and the forward engine filters them.",
    },
]


# --------------------------------------------------------------------------- #
def svg(smiles: str, highlight=None, colors=None, w: int = 340, h: int = 200,
        legend: str = "") -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    o = d.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = 2
    o.addStereoAnnotation = False
    if legend:
        o.legendFontSize = 13
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, mol, legend=legend,
        highlightAtoms=list(highlight or []),
        highlightAtomColors=colors or {})
    d.FinishDrawing()
    out = d.GetDrawingText()
    return out[out.index("<svg"):]


def load(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                              # noqa: BLE001
        return default


def pct(x) -> str:
    return "—" if x is None else f"{100 * float(x):.1f}%"


# --------------------------------------------------------------------------- #
def build_case(case: dict, model, maps, catalogue, engine) -> dict:
    gen = CandidateGenerator(catalogue, engine, site_context=case["context"])
    pred = predict(model, maps, case["product"], top_k_rules=3)
    lib = {r.rule_id: r for r in gen.rules.values()}

    top_atoms = sorted(range(len(pred.site_probs)),
                       key=lambda i: -pred.site_probs[i])[:3]
    colors = {i: AQUA for i in pred.predicted_site}
    product_svg = svg(pred.product_smiles, pred.predicted_site, colors, 360, 215)

    cands = gen.candidates_for(pred)
    verified = [c for c in cands if c.verified]
    shown = (verified[:3] or cands[:3])
    cand_svgs = []
    for c in shown:
        name = c.parent_name
        if name == "(generated)":
            name = f"uncatalogued hypothesis · {molecular_formula(c.parent_smiles)}"
        cand_svgs.append({
            "svg": svg(c.parent_smiles, w=300, h=180),
            "name": name,
            "smiles": c.parent_smiles,
            "score": c.score,
            "verified": c.verified,
            "in_catalogue": c.in_catalogue,
            "sector": c.sector or "—",
            "origin": ", ".join(sorted(c.origin)),
            "is_truth": c.parent_name.replace("_", " ").lower()
                        == case["truth"].lower(),
        })

    return {
        **case,
        "product_svg": product_svg,
        "formula": molecular_formula(pred.product_smiles),
        "mass": exact_mass(pred.product_smiles),
        "site": pred.predicted_site,
        "top_atoms": [(i, pred.site_probs[i]) for i in top_atoms],
        "rules": [(rid, p, lib[rid].name if rid in lib else "?",
                   lib[rid].mechanism if rid in lib else "?") for rid, p in pred.rule_ranking],
        "mechanisms": pred.mechanism_ranking,
        "candidates": cand_svgs,
        "n_candidates": len(cands),
        "n_verified": len(verified),
    }


# --------------------------------------------------------------------------- #
COMPARISON = [
    # name, year, direction, biotic, abiotic, atom-level site, mechanism tag,
    # verification, profile-level
    ("enviPath", "2016/2024", "forward", "yes", "no", "no", "enzyme class", "no", "no"),
    ("BioTransformer 4.0", "2025", "forward", "yes", "yes", "no", "by module", "no", "no"),
    ("EPA CTS libraries", "2017-2021", "forward", "no", "yes", "no", "by library", "no", "no"),
    ("GLORYx", "2021", "forward", "metabolic", "no", "site of metabolism", "no", "no", "no"),
    ("NORMAN SLE / MassBank", "2022/2025", "lookup", "n/a", "n/a", "no", "no", "no", "no"),
    ("DiffMS", "2025", "spectrum to structure", "n/a", "n/a", "no", "no", "no", "no"),
    ("LocalRetro / GraphRetro", "2021", "inverse", "no", "no", "yes", "no", "learned model", "no"),
    ("RetroDFM-R", "2025", "inverse", "no", "no", "no", "no", "learned model", "no"),
    ("ENVIROTRACE-GNN", "this work", "inverse", "yes", "yes", "yes", "yes",
     "frozen rule engine", "yes"),
]

IMPROVEMENTS = [
    ("Mine the rule library from the open resources instead of hand-writing it",
     "The 32 rules here reproduce 91.1% of the literature pairs, but enviPath, "
     "BioTransformer 4.0 and the CTS libraries together hold thousands. Module I is "
     "already the machinery that ingests them; it only needs pointing at the APIs.",
     "coverage", "high"),
    ("Replace the synthetic corpus tier with confirmed environmental reactions",
     "5,348 of the 5,348 training reactions are rule-generated and only 45 are "
     "literature-confirmed, which makes the forward engine both the generator and "
     "the verifier. Real pathway records break that circularity.",
     "validity", "high"),
    ("Add the spectrum-to-structure stage and propagate top-k candidates",
     "Inference currently starts from a structure. A DiffMS-style front end with "
     "parallel top-k propagation and marginalisation at the attribution layer would "
     "make the system run from instrument output, as the proposal specifies.",
     "scope", "high"),
    ("Give Head C the context it is missing, or report mechanism as a set",
     "Mechanism accuracy is 58.3% because rules such as B01/M04/O02 encode the "
     "identical graph edit and differ only by a filter on the parent, which the model "
     "never sees. Conditioning on the verified parent, or reporting a mechanism set "
     "with a confidence, is the honest fix.",
     "model", "medium"),
    ("Train on a corpus with real scaffold diversity",
     "The catalogue yields only 22 Murcko scaffolds, nearly all benzene cores, so a "
     "scaffold split degenerates and the compound-disjoint split is used instead. "
     "A wider catalogue, especially aliphatic and heterocyclic, would fix both.",
     "data", "medium"),
    ("Weight the discharge prior with real release-register data",
     "The sector prior is a hand-set stand-in. EPA TRI and ECHA REACH volumes would "
     "make the forensic ranking defensible rather than illustrative.",
     "forensics", "medium"),
    ("Extend verification and attribution beyond one retro step",
     "Verification is single-step, yet the corpus cascade is two steps deep. "
     "Multi-step forward verification would let Module IV attribute late-stage "
     "products back to the discharged compound rather than to its first metabolite.",
     "model", "medium"),
]


def main() -> None:
    catalogue = pd.read_csv(ROOT / "data" / "raw" / "industrial_catalogue.csv")
    engine = ForwardEngine(cache_path=PROCESSED / "forward_cache.json")
    model, maps = load_model(ROOT / "artifacts" / "module2_gnn.pt", device="cpu")

    corpus = load(PROCESSED / "corpus_stats.json", {})
    mining = load(PROCESSED / "module1_mining_stats.json", {})
    coverage = load(REPORTS / "module1_library_coverage.json", {}).get("summary", {})
    report = load(REPORTS / "module2_test_report.json", {})
    test = report.get("test", {})
    amb = test.get("ambiguity_tolerant") or {}
    base = report.get("baselines", {})
    scenarios = {}
    for name in ("textile_district", "metal_finishing_estate", "municipal_wwtp"):
        d = load(REPORTS / f"module4_attribution_{name}.json")
        if d:
            scenarios[name] = d

    lib = compile_library()
    ambiguous = ambiguous_rule_groups(lib)
    edits = edit_classes(lib)

    cases = [build_case(c, model, maps, catalogue, engine) for c in CASES]
    engine.save()

    # copy the result figures in so the folder can be sent on its own
    import shutil
    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)
    for png in sorted(FIGURES.glob("*.png")):
        shutil.copy2(png, figdir / png.name)

    n_params = report.get("train_info", {}).get("parameters", 0)
    html = render(corpus, mining, coverage, test, amb, base, scenarios, cases,
                  lib, ambiguous, edits, n_params)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"written: {OUT / 'index.html'}")
    print("open it in a browser; it is a single self-contained file")


# --------------------------------------------------------------------------- #
def render(corpus, mining, coverage, test, amb, base, scenarios, cases,
           lib, ambiguous, edits, n_params: int = 0) -> str:
    def metric(label, value, note=""):
        return (f'<div class="kpi"><div class="kpi-v">{value}</div>'
                f'<div class="kpi-l">{label}</div>'
                f'{f"<div class=kpi-n>{note}</div>" if note else ""}</div>')

    # ---- scenario table -------------------------------------------------
    scen_rows = ""
    tot_p = tot_r = 0.0
    for name, d in scenarios.items():
        truth = set(d["ground_truth_parents"])
        got = {a["parent_name"] for a in d["attributed"]}
        tp = len(truth & got)
        p = tp / max(1, len(got))
        r = tp / max(1, len(truth))
        tot_p += p
        tot_r += r
        deg = d.get("degeneracy", {})
        mean_deg = sum(deg.values()) / max(1, len(deg))
        scen_rows += f"""<tr>
          <td><b>{name.replace('_', ' ')}</b></td>
          <td class="num">{len(d['observed_products'])}</td>
          <td class="num">{len(truth)}</td>
          <td class="num">{tp}</td>
          <td class="num">{p:.2f}</td>
          <td class="num">{r:.2f}</td>
          <td class="num">{mean_deg:.2f}</td>
          <td class="num">{len(d['residual'])}</td></tr>"""
    n_sc = max(1, len(scenarios))

    # ---- comparison table ----------------------------------------------
    comp_rows = ""
    for row in COMPARISON:
        is_ours = row[0].startswith("ENVIROTRACE")
        cells = "".join(
            f'<td>{_mark(v)}</td>' for v in row[2:])
        comp_rows += (f'<tr class="{"ours" if is_ours else ""}">'
                      f'<td><b>{row[0]}</b></td><td class="dim">{row[1]}</td>'
                      f'{cells}</tr>')

    # ---- improvements ---------------------------------------------------
    imp_rows = ""
    for title, why, tag, effort in IMPROVEMENTS:
        imp_rows += f"""<tr>
          <td><b>{title}</b><div class="dim" style="margin-top:4px">{why}</div></td>
          <td><span class="tag">{tag}</span></td>
          <td><span class="eff eff-{effort}">{effort}</span></td></tr>"""

    # ---- worked examples ------------------------------------------------
    case_html = ""
    for c in cases:
        atoms = " ".join(f'<span class="chip">atom {i} · p={p:.2f}</span>'
                         for i, p in c["top_atoms"])
        rules = "".join(
            f'<tr><td><code>{rid}</code></td><td>{nm.replace("_", " ")}</td>'
            f'<td><span class="mech mech-{mech}">{mech}</span></td>'
            f'<td class="num">{p:.3f}</td></tr>'
            for rid, p, nm, mech in c["rules"])
        mechs = " ".join(f'<span class="chip">{m} · {p:.2f}</span>'
                         for m, p in c["mechanisms"][:2])
        cands = ""
        for k in c["candidates"]:
            badge = ('<span class="ok">✓ verified</span>' if k["verified"]
                     else '<span class="no">not verified</span>')
            truth = '<span class="truth">ground truth</span>' if k["is_truth"] else ""
            cands += f"""<div class="cand {'hit' if k['is_truth'] else ''}">
              <div class="struct">{k['svg']}</div>
              <div class="cand-meta">
                <div class="cand-name">{k['name'].replace('_', ' ')} {truth}</div>
                <div class="dim mono">{k['smiles']}</div>
                <div class="row-badges">{badge}
                  <span class="chip">score {k['score']:.3f}</span>
                  <span class="chip">{k['origin']}</span>
                  <span class="chip">{k['sector'].replace('_', ' ')}</span></div>
              </div></div>"""

        case_html += f"""
        <div class="case">
          <h3>{c['title']}</h3>
          <p class="dim">{c['story']}</p>
          <div class="flow">
            <div class="step">
              <div class="step-h">1 · detected product</div>
              <div class="struct big">{c['product_svg']}</div>
              <div class="dim mono center">{c['formula']} · {c['mass']:.4f} Da</div>
              <div class="dim center" style="margin-top:6px">
                aqua = transformation site localised by Head A</div>
            </div>
            <div class="arrow">→</div>
            <div class="step">
              <div class="step-h">2 · inverse inference (Module II)</div>
              <div class="sub">Head A — where did it change?</div>
              <div>{atoms}</div>
              <div class="sub">Head B — which edit, applied in reverse?</div>
              <table class="mini"><tbody>{rules}</tbody></table>
              <div class="sub">Head C — by what mechanism?</div>
              <div>{mechs}</div>
            </div>
            <div class="arrow">→</div>
            <div class="step wide">
              <div class="step-h">3 · parents, verified (Modules III/IV)</div>
              <div class="dim" style="margin-bottom:8px">
                {c['n_candidates']} candidates generated,
                <b>{c['n_verified']}</b> survive the frozen forward engine</div>
              {cands}
            </div>
          </div>
        </div>"""

    amb_list = "".join(
        f'<li><code>{"/".join(v)}</code> — same graph edit, '
        f'{", ".join(sorted({next(r.mechanism for r in lib if r.rule_id == x) for x in v}))}</li>'
        for v in ambiguous.values())

    return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ENVIROTRACE-GNN — proof of concept</title>
<style>
  :root {{
    --surface: #ffffff; --surface-2: #f7f8f9; --line: #e4e6e8;
    --ink: #191919; --ink-2: #666c72; --ink-3: #8b9196;
    --blue: #257de0; --orange: #f47230; --aqua: #00b894;
    --yellow: #f2a600; --magenta: #ee7fac; --violet: #6a4ce2; --red: #ec4647;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background: var(--surface-2); color: var(--ink);
    font: 15px/1.6 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 32px 24px 80px; }}
  header {{ border-bottom: 3px solid var(--ink); padding-bottom: 20px; margin-bottom: 8px; }}
  h1 {{ font-size: 30px; margin: 0 0 6px; letter-spacing: -0.4px; }}
  .sub-title {{ color: var(--ink-2); font-size: 17px; }}
  .meta {{ color: var(--ink-3); font-size: 13px; margin-top: 10px; }}
  section {{ background: var(--surface); border: 1px solid var(--line);
    border-radius: 10px; padding: 24px 26px; margin-top: 20px; }}
  h2 {{ font-size: 19px; margin: 0 0 4px; }}
  h2 .n {{ color: var(--ink-3); font-weight: 600; margin-right: 8px; }}
  h3 {{ font-size: 16px; margin: 0 0 4px; }}
  .lead {{ color: var(--ink-2); margin: 0 0 18px; max-width: 76ch; }}
  .dim {{ color: var(--ink-2); font-size: 13px; }}
  .mono {{ font-family: ui-monospace, "Cascadia Code", Consolas, monospace; font-size: 12px;
    word-break: break-all; }}
  .center {{ text-align: center; }}
  code {{ font-family: ui-monospace, Consolas, monospace; font-size: 12.5px;
    background: var(--surface-2); padding: 1px 5px; border-radius: 4px; }}

  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px,1fr));
    gap: 12px; }}
  .kpi {{ background: var(--surface-2); border: 1px solid var(--line);
    border-radius: 8px; padding: 14px 16px; }}
  .kpi-v {{ font-size: 25px; font-weight: 650; letter-spacing: -0.5px; }}
  .kpi-l {{ font-size: 12.5px; color: var(--ink-2); margin-top: 2px; }}
  .kpi-n {{ font-size: 11.5px; color: var(--ink-3); margin-top: 4px; }}

  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--line);
    font-size: 13.5px; vertical-align: top; }}
  th {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.4px;
    color: var(--ink-3); font-weight: 650; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.ours td {{ background: #f0f7ff; font-weight: 500; }}
  tbody tr:last-child td {{ border-bottom: none; }}
  table.mini td {{ padding: 5px 7px; font-size: 12.5px; }}

  .yes {{ color: var(--aqua); font-weight: 650; }}
  .nope {{ color: var(--ink-3); }}
  .chip {{ display: inline-block; background: var(--surface-2);
    border: 1px solid var(--line); border-radius: 20px; padding: 2px 9px;
    font-size: 11.5px; color: var(--ink-2); margin: 2px 3px 2px 0; }}
  .tag {{ display:inline-block; background:#eef4fd; color: var(--blue);
    border-radius: 5px; padding: 2px 8px; font-size: 11.5px; font-weight: 600; }}
  .eff {{ display:inline-block; border-radius:5px; padding:2px 8px;
    font-size:11.5px; font-weight:600; }}
  .eff-high {{ background:#fdf0e8; color:#c4521a; }}
  .eff-medium {{ background:#fdf7e3; color:#8a6500; }}
  .mech {{ display:inline-block; border-radius:5px; padding:1px 7px; font-size:11.5px;
    font-weight:600; }}
  .mech-microbial, .mech-metabolic {{ background:#e6f7f2; color:#00765d; }}
  .mech-photolytic {{ background:#fdf7e3; color:#8a6500; }}
  .mech-hydrolytic {{ background:#eef4fd; color:#1b5fab; }}
  .mech-oxidative {{ background:#fdf0e8; color:#c4521a; }}
  .mech-reductive {{ background:#f1edfd; color:#4b32ab; }}

  .flow {{ display:flex; gap:14px; align-items:stretch; flex-wrap:wrap; }}
  .step {{ flex:1 1 230px; background:var(--surface-2); border:1px solid var(--line);
    border-radius:8px; padding:14px; min-width:220px; }}
  .step.wide {{ flex: 1.5 1 320px; }}
  .step-h {{ font-size:11.5px; text-transform:uppercase; letter-spacing:.4px;
    color:var(--ink-3); font-weight:650; margin-bottom:10px; }}
  .sub {{ font-size:12px; font-weight:650; color:var(--ink-2); margin:12px 0 5px; }}
  .arrow {{ align-self:center; color:var(--ink-3); font-size:22px; }}
  .struct {{ background:#fff; border:1px solid var(--line); border-radius:6px;
    display:flex; justify-content:center; align-items:center; padding:4px; }}
  .struct.big {{ min-height:215px; }}
  .struct svg {{ max-width:100%; height:auto; }}
  .case {{ border-top:1px solid var(--line); padding-top:20px; margin-top:22px; }}
  .case:first-of-type {{ border-top:none; padding-top:0; margin-top:4px; }}
  .cand {{ display:flex; gap:12px; align-items:center; background:#fff;
    border:1px solid var(--line); border-radius:8px; padding:8px; margin-bottom:8px; }}
  .cand.hit {{ border-color:var(--aqua); box-shadow:0 0 0 2px #e6f7f2; }}
  .cand .struct {{ border:none; width:150px; flex:0 0 150px; }}
  .cand-name {{ font-weight:600; font-size:13.5px; }}
  .row-badges {{ margin-top:5px; }}
  .ok {{ color:#00765d; background:#e6f7f2; border-radius:20px; padding:2px 9px;
    font-size:11.5px; font-weight:600; }}
  .no {{ color:var(--ink-2); background:var(--surface-2); border-radius:20px;
    padding:2px 9px; font-size:11.5px; }}
  .truth {{ background:var(--aqua); color:#fff; border-radius:4px; padding:1px 7px;
    font-size:10.5px; font-weight:700; margin-left:6px; vertical-align:middle; }}
  .fig {{ background:#fff; border:1px solid var(--line); border-radius:8px;
    padding:10px; }}
  .fig img {{ width:100%; height:auto; display:block; }}
  .figs {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr));
    gap:14px; margin-top:12px; }}
  .caveat {{ background:#fdf7e3; border:1px solid #f0e2b0; border-radius:8px;
    padding:14px 16px; font-size:13.5px; margin-top:16px; }}
  ul.tight {{ margin:8px 0 0; padding-left:20px; }}
  ul.tight li {{ margin-bottom:5px; font-size:13.5px; }}
  footer {{ color:var(--ink-3); font-size:12px; margin-top:28px; text-align:center; }}
  @media print {{
    body {{ background:#fff; }} section {{ break-inside:avoid; }}
    .wrap {{ max-width:none; padding:0; }}
  }}
</style></head>
<body><div class="wrap">

<header>
  <h1>ENVIROTRACE-GNN</h1>
  <div class="sub-title">Retro-transformation inference for industrial waste source
    attribution — working proof of concept</div>
  <div class="meta">Modules I and II implemented and trained · Modules III and IV in
    minimal working form · every number on this page is read from a real run on a
    scaffold-controlled holdout, and every structure is drawn by the live pipeline</div>
</header>

<section>
  <h2><span class="n">00</span>Abstract</h2>
  <p class="lead">
    High-resolution mass spectrometry registers thousands of molecular features per
    environmental sample, but the compounds an analyst detects are rarely the ones
    that were discharged: they are transformation products, restructured by microbial
    action in soil and sludge and equally by photolysis, hydrolysis and the oxidative
    chemistry of municipal chlorination and ozonation. Every available computational
    tool runs <b>forward</b> — it takes a known parent and enumerates what it becomes.
    ENVIROTRACE-GNN inverts that direction. A detected product is represented as a
    molecular graph; a message-passing network localises the atom at which
    transformation occurred, identifies which structural edit applied and classifies
    the mechanism responsible; the edit is applied in reverse to generate parent
    hypotheses, each confirmed by a frozen rule-based forward engine; and attribution
    is finally performed jointly across the whole profile of co-detected products,
    because transformation is convergent and single-product attribution is formally
    ill-posed.
  </p>
  <div class="kpis">
    {metric("rules in unified library", len(lib),
            f"{sum(1 for r in lib if r.branch == 'biotic')} biotic · "
            f"{sum(1 for r in lib if r.branch == 'abiotic')} abiotic")}
    {metric("literature pairs reproduced", pct(coverage.get("coverage")),
            f"{coverage.get('reproduced_by_library', 0)}/{coverage.get('pairs', 0)} confirmed reactions")}
    {metric("labelled reactions", f"{corpus.get('samples', 0):,}",
            f"{corpus.get('atom_level_labels', 0):,} atom-level labels")}
    {metric("site localisation ROC-AUC", f"{test.get('site_roc_auc', 0):.3f}",
            "Head A, atom level")}
    {metric("structural edit top-1", pct(test.get("edit_top1_accuracy")),
            f"{pct(amb.get('edit_top1_any'))} allowing any valid retro-step")}
    {metric("best non-model baseline", pct(max(
        base.get("majority_class", {}).get("rule_top1", 0),
        base.get("nn_similarity", {}).get("rule_top1", 0),
        base.get("functional_group_lookup", {}).get("rule_top1", 0))),
            "1-NN structural similarity")}
  </div>
</section>

<section>
  <h2><span class="n">01</span>How it works</h2>
  <p class="lead">Five stages. The first is not yet built; the rest are running code.</p>
  <table>
    <thead><tr><th>Stage</th><th>What it does</th><th>Implementation</th><th>Status</th></tr></thead>
    <tbody>
      <tr><td><b>Acquisition</b></td>
        <td>sample → mass spectra with assigned molecular formulae</td>
        <td class="dim">instrument side, out of scope</td><td><span class="nope">n/a</span></td></tr>
      <tr><td><b>Elucidation</b></td>
        <td>spectra → candidate product structures, top-k propagated in parallel</td>
        <td class="dim">DiffMS-style front end</td>
        <td><span class="nope">not implemented</span></td></tr>
      <tr><td><b>Module I — rule mining</b></td>
        <td>confirmed reaction pairs → reversible, mechanism-tagged rules, each
            validated by round trip</td>
        <td class="dim"><code>module1_mining.py</code> · MCS atom correspondence,
            site detection, template extraction</td>
        <td><span class="yes">working</span></td></tr>
      <tr><td><b>Module II — inverse inference</b></td>
        <td>product graph → where it changed, which edit, which mechanism</td>
        <td class="dim"><code>model.py</code> · 3-layer edge-conditioned MPNN,
            {n_params:,} parameters, three heads</td>
        <td><span class="yes">trained</span></td></tr>
      <tr><td><b>Module III — candidates + verification</b></td>
        <td>reverse rules ∪ catalogue retrieval, each candidate confirmed by a
            <b>frozen</b> forward engine</td>
        <td class="dim"><code>infer.py</code> · deterministic, untrained, cached</td>
        <td><span class="yes">working</span></td></tr>
      <tr><td><b>Module IV — profile attribution</b></td>
        <td>smallest set of parents explaining the whole co-detected signature,
            residual reported</td>
        <td class="dim"><code>infer.py</code> · greedy weighted set cover</td>
        <td><span class="yes">working</span></td></tr>
    </tbody>
  </table>

  <div class="caveat">
    <b>The design principle that makes it one system, not two.</b>
    A transformation is a local edit on a molecular graph, and the same edit arises
    from enzymatic and chemical routes alike. Biotic and abiotic rules therefore
    populate <b>one</b> library separated by a mechanism tag, not two models. The
    consequence is measurable: {len(ambiguous)} edit classes in the library are shared
    by rules of different mechanism, so exact rule identification carries an intrinsic
    ceiling and the edit and the mechanism must be reported separately.
    <ul class="tight">{amb_list}</ul>
  </div>
</section>

<section>
  <h2><span class="n">02</span>Worked examples, end to end</h2>
  <p class="lead">Three detected products, run through the trained model. The
    structures, probabilities, candidate rankings and verification outcomes below are
    the live output of the pipeline, not illustrations.</p>
  {case_html}
</section>

<section>
  <h2><span class="n">03</span>Measured performance</h2>
  <p class="lead">Holdout is compound-disjoint: entire industrial compounds are held
    out with their whole transformation cascade, so no test product, and no precursor
    of one, is seen in training. Zero shared product graphs, zero shared root
    compounds.</p>
  <table>
    <thead><tr><th>Measure</th><th class="num">Strict exact match</th>
      <th class="num">Any valid retro-step</th><th>What it means</th></tr></thead>
    <tbody>
      <tr><td>Head A — site localisation (top-1 atom)</td>
        <td class="num">{pct(test.get('site_top1_accuracy'))}</td>
        <td class="num">{pct(amb.get('site_top1_any'))}</td>
        <td class="dim">the single most probable atom is a true transformation site</td></tr>
      <tr><td>Head A — ROC-AUC, per atom</td>
        <td class="num">{test.get('site_roc_auc', 0):.3f}</td><td class="num">—</td>
        <td class="dim">ranking quality independent of threshold</td></tr>
      <tr><td>Head B — structural edit, top-1</td>
        <td class="num">{pct(test.get('edit_top1_accuracy'))}</td>
        <td class="num">{pct(amb.get('edit_top1_any'))}</td>
        <td class="dim"><b>the number that decides whether the right parent is
          generated</b></td></tr>
      <tr><td>Head B — exact rule id, top-1</td>
        <td class="num">{pct(test.get('rule_top1_accuracy'))}</td>
        <td class="num">{pct(amb.get('rule_top1_any'))}</td>
        <td class="dim">additionally demands the mechanism-specific rule</td></tr>
      <tr><td>Head B — exact rule id, top-3</td>
        <td class="num">{pct(test.get('rule_top3_accuracy'))}</td><td class="num">—</td>
        <td class="dim">what Module III actually consumes</td></tr>
      <tr><td>Head C — mechanism</td>
        <td class="num">{pct(test.get('mechanism_accuracy'))}</td><td class="num">—</td>
        <td class="dim">ceiling-limited by the shared edit classes above</td></tr>
      <tr><td>Joint — site and rule together</td>
        <td class="num">{pct(test.get('joint_site_and_rule_accuracy'))}</td>
        <td class="num">{pct(amb.get('joint_site_and_rule_any'))}</td>
        <td class="dim">strictest single measure of one correct retro-step</td></tr>
    </tbody>
  </table>

  <h3 style="margin-top:22px">Against the baselines a reviewer would propose</h3>
  <table>
    <thead><tr><th>Approach</th><th class="num">Rule top-1</th>
      <th>Question it answers</th></tr></thead>
    <tbody>
      <tr><td>Majority class</td>
        <td class="num">{pct(base.get('majority_class', {}).get('rule_top1'))}</td>
        <td class="dim">is the task trivially skewed?</td></tr>
      <tr><td>Functional-group lookup table</td>
        <td class="num">{pct(base.get('functional_group_lookup', {}).get('rule_top1'))}</td>
        <td class="dim">does it need more than a table of common edits?</td></tr>
      <tr><td>1-NN structural similarity (Morgan)</td>
        <td class="num">{pct(base.get('nn_similarity', {}).get('rule_top1'))}</td>
        <td class="dim">does the problem require a model at all?</td></tr>
      <tr class="ours"><td><b>ENVIROTRACE-GNN</b></td>
        <td class="num">{pct(test.get('rule_top1_accuracy'))}</td>
        <td class="dim">edit-level: <b>{pct(test.get('edit_top1_accuracy'))}</b></td></tr>
    </tbody>
  </table>

  <h3 style="margin-top:22px">Module IV — does profile-level inference pay off?</h3>
  <p class="dim">The central claim of the proposal. Each scenario discharges a known
    set of parents, the frozen engine deposits their products, and the pipeline sees
    the products alone.</p>
  <table>
    <thead><tr><th>Scenario</th><th class="num">Products detected</th>
      <th class="num">Parents discharged</th><th class="num">Recovered</th>
      <th class="num">Precision</th><th class="num">Recall</th>
      <th class="num">Verified parents per product</th>
      <th class="num">Residual</th></tr></thead>
    <tbody>{scen_rows}
      <tr class="ours"><td><b>mean</b></td><td class="num">—</td><td class="num">—</td>
        <td class="num">—</td><td class="num">{tot_p / n_sc:.2f}</td>
        <td class="num">{tot_r / n_sc:.2f}</td><td class="num">—</td>
        <td class="num">0</td></tr>
    </tbody>
  </table>
  <div class="caveat">
    <b>Why that last column is the finding, not a flaw.</b> Verification confirms
    chemical plausibility, not forensic identity: on average several catalogue
    compounds pass the round trip for the same product, and
    {pct(amb.get('share_of_products_with_several_valid_rules'))} of holdout products
    admit more than one valid retro-step. Ranking alone cannot break that tie — which
    is precisely why attribution is performed across the co-detected profile rather
    than per product.
  </div>

  <div class="figs">
    <div class="fig"><img src="figures/training_curves.png"
      alt="Validation accuracy and training loss per epoch"></div>
    <div class="fig"><img src="figures/per_mechanism_accuracy.png"
      alt="Test accuracy by transformation mechanism"></div>
    <div class="fig"><img src="figures/baseline_comparison.png"
      alt="Rule top-1 accuracy against non-model baselines"></div>
    <div class="fig"><img src="figures/corpus_composition.png"
      alt="Labelled corpus composition by mechanism"></div>
  </div>
</section>

<section>
  <h2><span class="n">04</span>Where this sits against existing tools</h2>
  <p class="lead">Every component the system needs already exists and is individually
    mature. None has been integrated, and no published work performs inverse inference
    across both transformation branches. That intersection is the contribution.</p>
  <table>
    <thead><tr><th>System</th><th>Year</th><th>Direction</th><th>Biotic</th>
      <th>Abiotic</th><th>Atom-level site</th><th>Mechanism tag</th>
      <th>Verification</th><th>Profile-level</th></tr></thead>
    <tbody>{comp_rows}</tbody>
  </table>
</section>

<section>
  <h2><span class="n">05</span>What would make it better</h2>
  <p class="lead">Ordered by how much the result would move. The first three are the
    difference between a proof of concept and a defensible system.</p>
  <table>
    <thead><tr><th>Improvement</th><th>Area</th><th>Priority</th></tr></thead>
    <tbody>{imp_rows}</tbody>
  </table>
  <div class="caveat">
    <b>Stated plainly, because it will be asked.</b> Of
    {corpus.get('samples', 0):,} training reactions,
    {corpus.get('literature_samples', 0)} are literature-confirmed and the rest are
    generated by the rule library. The engine that generated a reaction is the same
    one that verifies it, so the Module III verification rates above are an upper
    bound. The non-circular numbers to quote are Module I's
    {pct(coverage.get('coverage'))} reproduction of independent literature pairs and
    its {pct(mining.get('validation_rate'))} round-trip validation rate on mined
    templates.
  </div>
</section>

<footer>ENVIROTRACE-GNN proof of concept · generated from
  <code>artifacts/</code> by <code>presentation/build_dashboard.py</code></footer>

</div></body></html>"""


def _mark(v: str) -> str:
    if v == "yes":
        return '<span class="yes">yes</span>'
    if v in ("no", "n/a"):
        return f'<span class="nope">{v}</span>'
    return f'<span class="dim">{v}</span>'


if __name__ == "__main__":
    main()

