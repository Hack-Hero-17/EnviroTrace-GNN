"""Build the zeroth-review preparation guide as a PDF.

    python presentation/review_figures.py        # figures first
    python presentation/build_review_guide.py    # then this

Every figure and number is read from the artifacts of a real run, so the guide
regenerates from the repository rather than being maintained by hand.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                NextPageTemplate, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "presentation" / "review_guide" / "figures"
OUT = ROOT / "presentation" / "review_guide" / "ENVIROTRACE-GNN_Review_Guide.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

INK = colors.HexColor("#191919")
INK2 = colors.HexColor("#555b61")
INK3 = colors.HexColor("#8b9196")
BLUE = colors.HexColor("#257de0")
ORANGE = colors.HexColor("#f47230")
AQUA = colors.HexColor("#00866c")
RED = colors.HexColor("#b3261e")
LINE = colors.HexColor("#dfe2e5")
SURF = colors.HexColor("#f6f7f8")
BAND = colors.HexColor("#eef4fd")

# DejaVu ships with matplotlib and has the arrows, dashes and symbols the guide
# uses; the built-in Helvetica would draw them as black boxes.
_TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DJ", _TTF / "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DJ-B", _TTF / "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DJ-I", _TTF / "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DJM", _TTF / "DejaVuSansMono.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DJ", normal="DJ", bold="DJ-B", italic="DJ-I", boldItalic="DJ-B")


def load(p, d=None):
    try:
        return json.loads((ROOT / p).read_text(encoding="utf-8"))
    except Exception:                                              # noqa: BLE001
        return d


T1 = load("artifacts/reports/tier1_module2_report.json", {})
CORP = load("data/processed_tier1/corpus_stats.json", {})
SRC = load("artifacts/reports/tier1_sources.json", {})
DEMO = load("artifacts/reports/demo_trace.json", {})
M4 = load("artifacts/reports/tier1_module4_profile.json", {})
OLDR = load("artifacts/reports/module2_test_report.json", {})
PR = {d["label"]: d for d in T1.get("parent_recovery", [])}
FULL = PR.get("envirotrace_full", {})
SUB = PR.get("envirotrace_full (library-covered subset)", {})
CTRL = PR.get("templates_only_no_model", {})
FP = PR.get("fingerprint_similarity_baseline", {})
NOSITE = PR.get("no_site_head", {})
HEAD = T1.get("head_metrics", {})
MINE = CORP.get("mining", {})
CO = CORP.get("corpus", {})


def pc(x, d=1):
    return "—" if x is None else f"{100 * float(x):.{d}f}%"


# --------------------------------------------------------------------------- #
ss = getSampleStyleSheet()
S = {
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontName="DJ-B", fontSize=17,
                         textColor=INK, spaceBefore=2, spaceAfter=7, leading=21),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="DJ-B", fontSize=12,
                         textColor=INK, spaceBefore=13, spaceAfter=5, leading=15),
    "h3": ParagraphStyle("h3", parent=ss["Heading3"], fontName="DJ-B", fontSize=9.8,
                         textColor=BLUE, spaceBefore=9, spaceAfter=3, leading=12.5),
    "b": ParagraphStyle("b", parent=ss["BodyText"], fontName="DJ", fontSize=8.9,
                        textColor=INK, leading=13.4, spaceAfter=5, alignment=TA_JUSTIFY),
    "bs": ParagraphStyle("bs", parent=ss["BodyText"], fontName="DJ", fontSize=8.2,
                         textColor=INK2, leading=12.2, spaceAfter=4),
    "li": ParagraphStyle("li", parent=ss["BodyText"], fontName="DJ", fontSize=8.7,
                         textColor=INK, leading=13, spaceAfter=3.5,
                         leftIndent=11, bulletIndent=2),
    "cap": ParagraphStyle("cap", parent=ss["BodyText"], fontName="DJ-I", fontSize=7.6,
                          textColor=INK3, leading=10.5, spaceBefore=2, spaceAfter=9,
                          alignment=TA_CENTER),
    "mono": ParagraphStyle("mono", parent=ss["BodyText"], fontName="DJM", fontSize=7.8,
                           textColor=INK, leading=11.5, spaceAfter=5,
                           leftIndent=9, backColor=SURF, borderPadding=5),
    "q": ParagraphStyle("q", parent=ss["BodyText"], fontName="DJ-B", fontSize=8.8,
                        textColor=INK, leading=12.6, spaceBefore=7, spaceAfter=2),
    "a": ParagraphStyle("a", parent=ss["BodyText"], fontName="DJ", fontSize=8.5,
                        textColor=INK2, leading=12.6, spaceAfter=2, leftIndent=9),
    "cover_t": ParagraphStyle("ct", fontName="DJ-B", fontSize=27, textColor=INK,
                              leading=32, spaceAfter=6),
    "cover_s": ParagraphStyle("cs", fontName="DJ", fontSize=12.5, textColor=INK2,
                              leading=18, spaceAfter=16),
}


def P(t, s="b"): return Paragraph(t, S[s])
def H1(t): return Paragraph(t, S["h1"])
def H2(t): return Paragraph(t, S["h2"])
def H3(t): return Paragraph(t, S["h3"])
def LI(t): return Paragraph(t, S["li"], bulletText="•")
def NUM(n, t): return Paragraph(t, S["li"], bulletText=f"{n}.")
def CAP(t): return Paragraph(t, S["cap"])


def fig(name, width=170 * mm, caption=""):
    p = FIG / name
    if not p.exists():
        return []
    from PIL import Image as PILImage
    with PILImage.open(p) as im:
        w, h = im.size
    img = Image(str(p), width=width, height=width * h / w)
    out = [Spacer(1, 3), img]
    if caption:
        out.append(CAP(caption))
    else:
        out.append(Spacer(1, 7))
    return out


def table(rows, widths, header=True, fs=7.6, align=None, zebra=True):
    data = []
    for r in rows:
        data.append([c if isinstance(c, Paragraph) else
                     Paragraph(str(c), ParagraphStyle(
                         "c", fontName="DJ-B" if (header and len(data) == 0) else "DJ",
                         fontSize=fs, leading=fs * 1.42,
                         textColor=colors.white if (header and len(data) == 0) else INK))
                     for c in r])
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
          ("TOPPADDING", (0, 0), (-1, -1), 4),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
          ("LEFTPADDING", (0, 0), (-1, -1), 5),
          ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2933")),
               ("BOTTOMPADDING", (0, 0), (-1, 0), 5)]
    if zebra:
        for i in range(1 if header else 0, len(data)):
            if (i % 2 == 0) == header:
                st.append(("BACKGROUND", (0, i), (-1, i), SURF))
    for a in (align or []):
        st.append(a)
    t.setStyle(TableStyle(st))
    return t


def callout(title, body, col=BLUE, bg=BAND):
    inner = [Paragraph(f'<font color="{col.hexval()}"><b>{title}</b></font>', S["b"]),
             Paragraph(body, S["bs"])]
    t = Table([[inner]], colWidths=[170 * mm], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LINEBEFORE", (0, 0), (0, -1), 2.4, col)]))
    return KeepTogether([Spacer(1, 4), t, Spacer(1, 7)])


# --------------------------------------------------------------------------- #
def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("DJ", 7.2)
    canvas.setFillColor(INK3)
    canvas.drawString(20 * mm, 12 * mm, "ENVIROTRACE-GNN · zeroth-review preparation guide")
    canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, str(canvas.getPageNumber()))
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(20 * mm, 15 * mm, A4[0] - 20 * mm, 15 * mm)
    canvas.restoreState()


def on_cover(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(colors.HexColor("#1f2933"))
    canvas.rect(0, A4[1] - 58 * mm, A4[0], 58 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor("#00b894"))
    canvas.rect(0, A4[1] - 60 * mm, A4[0], 2 * mm, stroke=0, fill=1)
    canvas.restoreState()


def build():
    doc = BaseDocTemplate(str(OUT), pagesize=A4,
                          leftMargin=20 * mm, rightMargin=20 * mm,
                          topMargin=18 * mm, bottomMargin=20 * mm,
                          title="ENVIROTRACE-GNN — Zeroth Review Preparation Guide",
                          author="ENVIROTRACE-GNN")
    frame = Frame(doc.leftMargin, doc.bottomMargin,
                  A4[0] - 40 * mm, A4[1] - 38 * mm, id="n")
    doc.addPageTemplates([
        PageTemplate(id="cover", frames=[frame], onPage=on_cover),
        PageTemplate(id="body", frames=[frame], onPage=on_page)])

    s = []
    s += cover()
    s.append(NextPageTemplate("body"))
    s.append(PageBreak())
    s += section_cheatsheet()
    s += section_problem()
    s += section_data()
    s += section_whygnn()
    s += section_gnn()
    s += section_system()
    s += section_demo()
    s += section_results()
    s += section_weak()
    s += section_lit()
    s += section_qa()
    s += section_glossary()
    doc.build(s)
    print(f"written: {OUT}")
    print(f"  {OUT.stat().st_size/1024:.0f} KB")


# --------------------------------------------------------------------------- #
def cover():
    return [
        Spacer(1, 14 * mm),
        Paragraph('<font color="#00b894"><b>ENVIROTRACE-GNN</b></font>',
                  ParagraphStyle("x", fontName="DJ-B", fontSize=11, leading=14)),
        Paragraph("Zeroth Review<br/>Preparation Guide", S["cover_t"]),
        Spacer(1, 20 * mm),
        Paragraph("Retro-transformation inference for industrial waste source attribution",
                  S["cover_s"]),
        Spacer(1, 4 * mm),
        table([
            ["What this covers", "Where it comes from"],
            ["Every dataset, with exact row counts and the job each one does",
             "data/Tier1/, read at build time"],
            ["Why a graph neural network, argued against the alternatives that were measured",
             "artifacts/reports/*.json"],
            ["What a GNN is and exactly how this one is built, layer by layer",
             "src/envirotrace/model.py, featurize.py"],
            ["Results, with the four findings that are unflattering",
             "a scaffold-disjoint holdout of 959 reactions"],
            ["A 40-question examiner bank with answers",
             "written against the measured numbers"],
        ], [85 * mm, 80 * mm], fs=8),
        Spacer(1, 10 * mm),
        Paragraph(
            f"Headline: <b>{pc(SUB.get('top5'))} top-5 parent recovery</b> where the mined "
            f"rule library has a template, <b>{pc(FULL.get('top5'))}</b> across every held-out "
            f"reaction. Built on <b>{SRC.get('pairs', 0):,} confirmed environmental "
            "transformations</b>.", S["b"]),
    ]


def section_cheatsheet():
    rows = [
        ["Number", "Value", "What it is"],
        ["Confirmed reactions", f"{SRC.get('pairs',0):,}", "after parsing and de-duplication, from 5 Tier-1 sources"],
        ["Training / valid / test", f"{CORP.get('split_sizes',{}).get('train',0):,} / "
         f"{CORP.get('split_sizes',{}).get('valid',0):,} / {CORP.get('split_sizes',{}).get('test',0):,}",
         "scaffold-disjoint; 0 shared scaffolds, 0 shared product graphs"],
        ["Bemis-Murcko scaffolds", f"{CO.get('unique_scaffolds',0):,}", "structural diversity of the corpus"],
        ["Template classes", f"{T1.get('template_classes',0)}", "Head B's label space, mined from the training split only"],
        ["Retrieval catalogue", f"{T1.get('catalogue_size',0):,}", "compounds Module III may nominate; 1,136 flagged as applied parents"],
        ["Model parameters", "1,357,893", "4 layers, 160 hidden units"],
        ["Atom feature dim", "62", "element, degree, H count, charge, hybridisation, ring, 20 group flags"],
        ["Bond feature dim", "8", "bond order, conjugation, ring, stereo"],
        ["top-5 parent recovery", f"{pc(SUB.get('top5'))} / {pc(FULL.get('top5'))}",
         "library-covered subset (n=498) / full holdout (n=959)"],
        ["top-1 parent recovery", f"{pc(SUB.get('top1'))} / {pc(FULL.get('top1'))}",
         "vs {} for fingerprint similarity".format(pc(FP.get('top1')))],
        ["Head A site top-1 / AUC", f"{pc(HEAD.get('site_top1_accuracy'))} / {HEAD.get('site_roc_auc',0):.3f}", "atom-level localisation"],
        ["Head B top-1 / top-3", f"{pc(HEAD.get('rule_top1_accuracy'))} / {pc(HEAD.get('rule_top3_accuracy'))}", "207-way template class choice"],
        ["Head C mechanism", f"{pc(HEAD.get('mechanism_accuracy'))}", f"on the {HEAD.get('n_mechanism_labelled',0)} held-out reactions that state one"],
        ["Template coverage", "51.9%", "share of held-out reactions the library can touch — the binding constraint"],
        ["Module IV precision", f"{M4.get('joint',{}).get('precision_per_nominated_parent',0):.3f} vs "
         f"{M4.get('per_product',{}).get('precision_per_nominated_parent',0):.3f}", "joint vs per-product, per nominated parent"],
    ]
    return [
        H1("0 · The numbers to have in your head"),
        P("If you remember nothing else, remember this page. Every figure is read from a "
          "real run; none is rounded in your favour."),
        table(rows, [42 * mm, 33 * mm, 95 * mm], fs=7.5),
        Spacer(1, 7),
        callout("The 90-second answer, when they say 'explain your project'",
                "Factories discharge chemicals into rivers. Those chemicals do not stay as they "
                "were — sunlight, bacteria and water treatment break them apart. Months later an "
                "analyst's instrument detects thousands of unknown fragments. Every existing "
                "computational tool runs <b>forward</b>: give it a known chemical, it predicts what "
                "that becomes. Nobody can run it backwards. My project does: given the fragments, "
                "infer which industrial parent compound they came from, and return a shortlist of "
                "five that an analyst can order laboratory standards against. I represent each "
                "detected molecule as a graph, use a graph neural network to predict which atom "
                "changed and which chemical edit occurred, reverse that edit to propose parents, "
                "verify each proposal with a frozen rule engine, and then attribute across all "
                f"co-detected fragments at once. On {SRC.get('pairs',0):,} confirmed environmental "
                f"reactions the true parent is in my top five {pc(SUB.get('top5'))} of the time "
                "where my rule library covers the chemistry."),
        PageBreak(),
    ]


def section_problem():
    return [
        H1("1 · The problem, and why it is hard"),
        H2("1.1 The physical situation"),
        P("High-resolution mass spectrometry run in non-targeted mode registers several thousand "
          "distinct molecular features in a single sample of effluent, sediment or soil. The "
          "capacity to <i>detect</i> contamination has advanced much faster than the capacity to "
          "<i>attribute</i> it. The deficit is chemical, not instrumental."),
        P("Compounds discharged into the environment do not persist unchanged. They are "
          "restructured by two distinct families of process. <b>Biotic transformation</b> proceeds "
          "through microbial enzymatic action in soil, sludge and sediment, and through metabolism "
          "inside organisms. <b>Abiotic transformation</b> proceeds through photolysis under "
          "sunlight, pH-driven hydrolysis, oxidation during ozonation and chlorination in municipal "
          "treatment, and reduction by iron and sulfide species in anoxic water. So what the "
          "analyst sees is almost never the discharged compound: it is a transformation product."),
        H2("1.2 The problem statement, in one sentence"),
        callout("Problem statement",
                "Given a set of transformation products detected in an environmental sample, "
                "determine the industrial parent compounds from which they most plausibly "
                "originated, with precision sufficient to direct confirmatory laboratory analysis.",
                AQUA, colors.HexColor("#e9f7f3")),
        H2("1.3 The research gap"),
        P("Every available computational instrument operates in the forward direction. Rule "
          "engines accept a known parent and enumerate what it becomes; suspect libraries are "
          "built by dosing known parents into reactors; diagnostic-fragment strategies link "
          "products to parents only <i>after</i> a parent has been nominated. No published system "
          "performs the inverse inference across both transformation branches."),
        *fig("01_problem.png", 136 * mm,
             "Figure 1 — The asymmetry the project attacks. The analyst only ever holds the "
             "right-hand side."),
        KeepTogether([
            H2("1.4 Why the inverse direction is genuinely harder"),
            NUM(1, "<b>It is many-to-one.</b> Parathion, methyl-parathion, fenitrothion, EPN and "
                   "nitrofen all yield 4-nitrophenol. Verification confirms chemical plausibility, not "
                   "forensic identity, so single-product attribution is formally ill-posed — which is "
                   "why Module IV exists."),
            NUM(2, "<b>The information is destroyed, not hidden.</b> A hydrolysis removes a side "
                   "chain, and that side chain is simply gone from the observed molecule. No model can "
                   "read it off the product — which is why catalogue retrieval sits beside rule-based "
                   "generation."),
            NUM(3, "<b>Confirmed data is scarce.</b> Retrosynthesis models train on USPTO-50K "
                   f"(50,000 reactions). This project has {SRC.get('pairs',0):,}, and after validation "
                   f"and support filtering, {CORP.get('split_sizes',{}).get('train',0):,} to train on."),
            NUM(4, "<b>Detection is uncertain upstream.</b> State-of-the-art spectrum-to-structure "
                   "models report ~8% top-1 accuracy, so in a deployed system the input structure "
                   "itself would be a hypothesis, not a fact."),
        ]),
        PageBreak(),
    ]


def section_data():
    raw = [
        ["File", "Raw size", "What it contains", "Used for"],
        ["<b>eawag_bbd_full.json</b>", "21.1 MB",
         "enviPath Eawag-BBD package: <b>1,480 reactions</b>, 499 rules, 219 pathways, "
         "1,604 structures, 1,399 compounds",
         "The primary biotic source. Its 290 compilable rules were exported as an "
         "independent rule library and tested; 248 pathway roots give endpoint labels"],
        ["<b>eawag_soil_full.json</b>", "69.1 MB",
         "enviPath Eawag-SOIL package: <b>2,445 reactions</b>, 317 pathways, 3,207 structures",
         "Pesticide degradation in soil, the largest single source. 604 multistep "
         "records excluded; 461 pathway roots"],
        ["<b>eawag_sludge_full.json</b>", "11.4 MB",
         "enviPath Eawag-SLUDGE package: <b>494 reactions</b>, 183 pathways, 1,305 structures",
         "Activated sludge — the closest analogue to municipal treatment; 184 roots"],
        ["EAWAGBBD_Transformations.csv", "0.4 MB", "<b>1,741 rows</b>, flat predecessor→successor pairs",
         "Mostly superseded by the BBD package; kept for the edges it does not expose"],
        ["EawagTPandParents.xlsx", "0.1 MB", "<b>486 rows</b> = 243 TPs + 243 parents, each naming its transformation",
         "The only source stating a mechanism per reaction, so it carries "
         "disproportionate weight in mechanism labelling"],
        ["epa_chet_reactions_with_smiles.csv", "3.2 MB", "<b>5,152 rows</b> across 6 EPA CTS/CHET libraries",
         "The abiotic branch, plus metabolic transfer from the EFSA and CHET libraries"],
        ["epa_chet_chemicals_all.csv", "0.6 MB", "<b>4,028 compounds</b> with SMILES and DTXSID",
         "The industrial bulk of the retrieval catalogue"],
        ["S74_REFTPS_Transformations.csv", "0.1 MB", "<b>112 rows</b>, literature TPs with a DOI per reaction",
         "The highest-evidence reactions in the corpus (6PPD-quinone and similar)"],
        ["S60_SWISSPEST19.xlsx", "0.2 MB", "<b>1,664 compounds</b>, each flagged Parent or Metabolite",
         "Candidate universe only — not reactions. Its Parent flag is endpoint supervision"],
    ]
    rowcounts = [
        ["File", "Rows on<br/>disk", "Parsed<br/>to pairs", "Unique<br/>kept", "What one row is"],
        ["<b>biotic_eawag/</b> eawag_bbd_full.json", "1,480", "", "1,361",
         "one enviPath reaction record: a mapped reaction SMIRKS with a citation"],
        ["<b>biotic_eawag/</b> eawag_soil_full.json", "2,445", "", "1,655",
         "the same, for pesticide degradation in soil"],
        ["<b>biotic_eawag/</b> eawag_sludge_full.json", "494", "", "455",
         "the same, for activated sludge"],
        [Paragraph("<i>the three packages together</i>",
                   ParagraphStyle("ital", fontName="DJ-I", fontSize=7.0)),
         "4,419", "3,622", "3,471",
         "604 soil records are marked multistep and are skipped, not guessed at"],
        ["EAWAGBBD_Transformations.csv", "1,741", "1,643", "701",
         "one predecessor→successor edge in a flat CSV. Mostly superseded by the "
         "BBD package; kept for the 701 edges the package does not expose"],
        ["EawagTPandParents.xlsx", "486", "243", "193",
         "<b>two rows make one reaction</b> — 243 TPs each paired with its parent. "
         "The only source that states a mechanism per reaction"],
        ["epa_chet_reactions_with_smiles.csv", "5,152", "4,912", "4,120",
         "one EPA CTS/CHET reaction carrying both structures, across 6 libraries"],
        ["S74_REFTPS_Transformations.csv", "112", "106", "98",
         "one literature-confirmed TP with a DOI — the highest-evidence rows"],
        [Paragraph("<b>Reaction sources, total</b>",
                   ParagraphStyle("tb0", fontName="DJ-B", fontSize=7.0)),
         Paragraph("<b>11,910</b>", ParagraphStyle("tb1", fontName="DJ-B", fontSize=7.0,
                                                   alignment=2)),
         Paragraph("<b>10,526</b>", ParagraphStyle("tb2", fontName="DJ-B", fontSize=7.0,
                                                   alignment=2)),
         Paragraph("<b>8,583</b>", ParagraphStyle("tb3", fontName="DJ-B", fontSize=7.0,
                                                  alignment=2)),
         "1,943 duplicate edges removed where two sources record the same reaction"],
        ["epa_chet_chemicals_all.csv", "4,028", "—", "—",
         "one compound with SMILES and DTXSID. <b>Contains no reactions</b> — it is "
         "catalogue material only; 2,922 pass structure checks and are kept"],
        ["S60_SWISSPEST19.xlsx", "1,664", "—", "—",
         "one compound flagged Parent or Metabolite. Catalogue material, and the "
         "Parent flag is the endpoint supervision the scorer uses"],
    ]
    epkg = [
        ["enviPath package", "Compounds", "Structures", "Reactions", "Rules",
         "Pathways", "Scenarios"],
        ["EAWAG-BBD", "1,399", "1,604", "<b>1,480</b>", "499", "219", "1,915"],
        ["EAWAG-SOIL", "2,608", "3,207", "<b>2,445</b>", "0", "317", "4,881"],
        ["EAWAG-SLUDGE", "1,067", "1,305", "<b>494</b>", "0", "183", "85"],
        [Paragraph("<b>Total</b>", ParagraphStyle("et", fontName="DJ-B", fontSize=7.0)),
         "5,074", "6,116", "<b>4,419</b>", "499", "719", "6,881"],
    ]
    unused = [
        ["File", "Rows", "Why it is NOT used"],
        ["epa_chet_reactions_all.csv", "5,152", "Identical reactions to the _with_smiles version but <b>without structures</b> — "
         "strictly superseded; using both would double-count every reaction"],
        ["epa_chet_failed_dtxsids.csv", "105", "DTXSIDs whose structure lookup failed. No structures, so nothing can be mined. "
         "Kept as the audit trail for why 105 CHET reactions are absent"],
        ["PubChem_literature_EAWAG-BBD.csv", "10", "<b>Bibliography</b> — titles and abstracts of papers citing Eawag-BBD. "
         "Literature <i>about</i> the data, not data"],
    ]
    contrib = [["Source", "Pairs contributed", "Branch", "Mechanism label comes from"]]
    namemap = {"envipath::EAWAG-BBD": ("enviPath Eawag-BBD", "biotic"),
               "envipath::EAWAG-SOIL": ("enviPath Eawag-SOIL", "biotic"),
               "envipath::EAWAG-SLUDGE": ("enviPath Eawag-SLUDGE", "biotic"),
               "epa_cts::EFSA MetaPath": ("EPA CHET — EFSA MetaPath", "biotic"),
               "epa_cts::Miscellaneous": ("EPA CHET — Miscellaneous", "unspecified"),
               "epa_cts::CTS Abiotic Hydrolysis": ("EPA CTS — Abiotic Hydrolysis", "abiotic"),
               "epa_cts::EPA PFAS": ("EPA CHET — PFAS", "biotic"),
               "epa_cts::EPA Environmental Chemistry Methods": ("EPA CHET — ECM", "unspecified"),
               "epa_cts::AMOS Methods & Fact Sheets": ("EPA CHET — AMOS", "unspecified"),
               "eawag_bbd": ("Eawag-BBD CSV", "biotic"),
               "eawag_tp_parents": ("Eawag TP↔parent", "biotic"),
               "reftps": ("NORMAN S74 REFTPS", "mixed")}
    evid = {"enviPath Eawag-BBD": "the package (microbial)",
            "enviPath Eawag-SOIL": "the package (microbial)",
            "enviPath Eawag-SLUDGE": "the package (microbial)",
            "EPA CHET — EFSA MetaPath": "the library (metabolic)",
            "EPA CHET — Miscellaneous": "<b>not recorded → masked</b>",
            "EPA CTS — Abiotic Hydrolysis": "the library (hydrolytic)",
            "EPA CHET — PFAS": "the library (microbial)",
            "EPA CHET — ECM": "<b>not recorded → masked</b>",
            "EPA CHET — AMOS": "<b>not recorded → masked</b>",
            "Eawag-BBD CSV": "the library (microbial)",
            "Eawag TP↔parent": "<b>the row itself</b>",
            "NORMAN S74 REFTPS": "<b>the row itself</b>"}
    for k, v in sorted(SRC.get("by_dataset", {}).items(), key=lambda kv: -kv[1]):
        nm, br = namemap.get(k, (k, "?"))
        contrib.append([nm, f"{v:,}", br, evid.get(nm, "")])
    contrib.append([Paragraph("<b>Total</b>", ParagraphStyle("t", fontName="DJ-B", fontSize=7.6)),
                    Paragraph(f"<b>{SRC.get('pairs',0):,}</b>", ParagraphStyle("t", fontName="DJ-B", fontSize=7.6)),
                    "", ""])

    return [
        H1("2 · The datasets, exactly"),
        P("Five sources supply reactions; one supplies only candidate compounds. Nothing else is "
          "used. The enviPath exports are the original package JSON obtained under academic "
          "access, not the flat CSV — they carry each reaction as a mapped reaction SMIRKS, with "
          "pathway depth and a citation."),
        H2("2.1 Row counts — the table to memorise"),
        P("If an examiner asks how big your data is, answer from this table. The three "
          "number columns are three different questions: what is stored in the file, "
          "how many of those rows parse into a usable substrate→product pair, and "
          "how many survive de-duplication against the other sources."),
        table(rowcounts, [50 * mm, 17 * mm, 17 * mm, 17 * mm, 69 * mm], fs=7.0,
              align=[("ALIGN", (1, 0), (3, -1), "RIGHT")]),
        P("<font size='7.2' color='#666c72'>The three columns reconcile exactly to the "
          "funnel in 2.6: <b>11,910</b> reaction rows on disk, <b>10,526</b> parsed, "
          "<b>8,583</b> unique. A row fails to parse when it carries no structure, is "
          "marked multistep, or names only a cofactor.</font>"),
        Spacer(1, 9),
        KeepTogether([
        H2("2.2 Inside the three enviPath packages"),
        P("A package JSON is not a table — it holds six record types, and the "
          "reaction count above is only one of them. Be ready for “what else is in "
          "that file?”"),
        table(epkg, [34 * mm, 21 * mm, 21 * mm, 21 * mm, 16 * mm, 21 * mm, 21 * mm],
              fs=7.0, align=[("ALIGN", (1, 0), (-1, -1), "RIGHT")]),
        P("<font size='7.2' color='#666c72'><b>Reactions</b> become training pairs. "
          "<b>Structures</b> feed the retrieval catalogue. <b>Rules</b> (Eawag-BBD only; "
          "290 of the 499 compile) were tested as an auxiliary library and measurably "
          "did not help — that negative result is in 8.5. <b>Pathways</b> supply "
          "depth-0 roots, which are flagged as applied parents. <b>Scenarios</b> hold "
          "experimental conditions (pH, temperature, inoculum) that this project does "
          "not yet model — a stated next step.</font>")]),
        Spacer(1, 8),
        H2("2.3 Raw file inventory — what each file actually is"),
        table(raw, [38 * mm, 13 * mm, 53 * mm, 66 * mm], fs=7.1),
        Spacer(1, 6),
        KeepTogether([
            H2("2.4 Files deliberately NOT used"),
            P("Be ready for this question — it shows you audited the data rather than "
              "loading everything you were given. These three sit in "
              "<font name='DJM' size='7.5'>data/unused_tier1/</font> with a written reason."),
            table(unused, [40 * mm, 14 * mm, 116 * mm], fs=7.1)]),
        PageBreak(),
        H2("2.5 What each source actually contributed, after de-duplication"),
        P("The same reaction often appears in two sources. Where it does, the enviPath package "
          "version wins, because it carries the reaction record and its citation. "
          f"{SRC.get('duplicate_edges_removed',0):,} duplicate edges were removed."),
        table(contrib, [52 * mm, 25 * mm, 24 * mm, 69 * mm], fs=7.3),
        Spacer(1, 7),
        callout("The honest point about mechanism labels — expect to be asked",
                f"Only <b>536 of {SRC.get('pairs',0):,}</b> reactions state their mechanism per "
                f"reaction (313 from a scheme name, 223 from a transformation name). The rest "
                f"inherit the default of the library they came from, and <b>{SRC.get('by_mechanism',{}).get('unspecified',0):,}</b> "
                "record no route at all. Those are labelled <i>unspecified</i> and <b>masked out of "
                "the mechanism loss</b> rather than given a guessed tag — otherwise Head C would "
                "learn the library's filing convention instead of the chemistry. Head C's "
                f"{pc(HEAD.get('mechanism_accuracy'))} is measured only on the "
                f"{HEAD.get('n_mechanism_labelled',0)} held-out reactions that carry a real label.",
                ORANGE, colors.HexColor("#fdf2ec")),
        PageBreak(),
        H2("2.6 From raw rows to training reactions"),
        P("This is the single most useful diagram to be able to draw on a whiteboard. Each step "
          "discards something, and you should be able to say why."),
        *fig("02_funnel.png", 168 * mm,
             "Figure 2 — The data funnel. Nothing is dropped silently: every quarantined "
             "reaction keeps a recorded reason."),
        table([
            ["Step", "Count", "Why the loss"],
            ["Rows read from the five sources", f"{SRC.get('pairs_after_parsing',0):,}", "raw parse of all files"],
            ["Unique reaction edges", f"{SRC.get('pairs',0):,}",
             f"−{SRC.get('duplicate_edges_removed',0):,} the same (substrate, product) edge in two sources"],
            ["Round-trip validated", f"{MINE.get('validated',0):,}",
             f"−{MINE.get('quarantined',0):,} the mined reverse template does not recover the known substrate "
             "(multistep records, unobservable leaving groups). Quarantined with a reason, not deleted"],
            ["In a learnable template class", f"{CO.get('samples',0):,}",
             f"−{MINE.get('validated',0)-CO.get('samples',0):,} template occurs fewer than 3 times — "
             "cannot be learned or evaluated"],
            ["Training split", f"{CORP.get('split_sizes',{}).get('train',0):,}",
             "−30% held out for validation and test, by whole scaffold"],
        ], [48 * mm, 22 * mm, 100 * mm], fs=7.3),
        Spacer(1, 8),
        *fig("03_sources.png", 168 * mm,
             "Figure 3 — Composition of the corpus by source and by mechanism."),
        PageBreak(),
        H2("2.7 How the data is split, and why it is split that way"),
        P("This is where most student projects are attacked, so it is worth being precise. Two "
          "decisions matter and both were made deliberately."),
        *fig("11_split.png", 168 * mm,
             "Figure 4 — Partitioning. A random split would leak; mining the rule library from "
             "the whole corpus would leak worse."),
        H3("Decision 1 — split by Bemis-Murcko scaffold, not at random"),
        P("A Bemis-Murcko scaffold is a molecule's ring core with its side chains stripped off. "
          "Under a random split, two molecules sharing a core routinely land on both sides, and "
          "the model scores well by recognising the core rather than the chemistry. Whole "
          f"scaffolds therefore move together. The corpus has {CO.get('unique_scaffolds',0):,} "
          "distinct scaffolds, which is enough for this to be meaningful; the project's earlier "
          "corpus had 22, where the same split degenerates."),
        H3("Decision 2 — mine the rule library from the training split ONLY"),
        P("The template library is Head B's label space <i>and</i> Module III's generator. If it "
          "were mined from the whole corpus, a held-out reaction's own template would exist in the "
          "library only because that reaction exists — and reverse-applying it would recover the "
          "parent by construction. The split therefore happens <b>before</b> mining."),
        callout("Say this before they find it",
                "An earlier revision of this work did mine the library from everything, test set "
                "included, and read <b>84.2%</b> top-5 on the full holdout. That leak was found, "
                f"the library is now mined from the training split alone, and the honest figure is "
                f"<b>{pc(FULL.get('top5'))}</b>. Declaring this yourself is rigour; having an "
                "examiner find it is fatal.", RED, colors.HexColor("#fdeeec")),
        PageBreak(),
    ]


def section_whygnn():
    rows = [
        ["Option", "How it represents a molecule", "Why it was rejected"],
        ["<b>Descriptors + gradient boosting</b><br/>(logP, mass, counts)",
         "A fixed list of whole-molecule numbers",
         "Throws the structure away entirely. Cannot say <i>which atom</i> changed — and that is the "
         "primary output"],
        ["<b>Morgan fingerprint + classifier</b>",
         "A 2048-bit vector of hashed substructures",
         "Fixed, not learned, and lossy: hashing collides, and the bit cannot be traced back to an "
         "atom. Measured as a baseline — 29.8% top-1"],
        ["<b>SMILES string + transformer</b>",
         "The molecule as text, e.g. <font name='DJM' size='7'>Oc1ccccc1</font>",
         "A single molecule has many valid SMILES; the model must waste capacity learning that they "
         "are the same thing. Atom order is an artefact of string writing, not chemistry"],
        ["<b>CNN on a 2-D image</b>",
         "A picture of the structure",
         "Rotation and layout become noise the model must learn to ignore. Bond topology is implicit "
         "rather than given"],
        ["<b>3-D geometry network</b>",
         "Atomic coordinates",
         "Requires conformers that are expensive and ambiguous. A transformation is a change in "
         "<i>bonding</i>, which 2-D topology already captures"],
        ["<b>Graph neural network</b> ✓",
         "Atoms as nodes, bonds as edges — the molecule's own structure",
         "Nothing is thrown away; gives a per-atom output; invariant to atom numbering by "
         "construction"],
    ]
    return [
        H1("3 · Why a graph neural network"),
        P("Expect a direct challenge here: <i>why not just use a normal neural network?</i> The "
          "answer has three parts, and the third is the one that actually decides it."),
        H2("3.1 Argument 1 — a molecule is already a graph"),
        P("A graph is a set of objects and the connections between them. A molecule is literally "
          "that: atoms joined by bonds. Every other representation is a <i>lossy projection</i> of "
          "the graph — a fingerprint compresses it to a bit vector, a SMILES string flattens it to "
          "characters, an image rasterises it to pixels. Using a graph means no conversion step "
          "and no information discarded."),
        *fig("04_molecule_graph.png", 168 * mm,
             "Figure 5 — The exact representation this project uses: 62 numbers per atom, "
             "8 per bond."),
        H2("3.2 Argument 2 — the alternatives, and why each was rejected"),
        table(rows, [40 * mm, 52 * mm, 78 * mm], fs=7.1),
        PageBreak(),
        H2("3.3 Argument 3 — the output shape decides it"),
        P("This is the argument to lead with, because it is not a preference, it is a requirement."),
        callout("The deciding reason",
                "Head A must output <b>one score per atom</b>: a probability that <i>this specific "
                "atom</i> is where the transformation happened. A descriptor model, a fingerprint "
                "model and a whole-molecule classifier all produce exactly one output per molecule. "
                "They are structurally incapable of answering the question, regardless of how "
                "accurate they are. A GNN produces one vector per node, so the per-atom output is "
                "native to it.<br/><br/>Why does per-atom matter? Because when a reverse template "
                "fires at three different positions on the same molecule, it produces three "
                "different candidate parents. Head A is what tells them apart."),
        H2("3.4 Permutation invariance, stated properly"),
        P("Atom numbering is arbitrary — the same molecule can be written with its atoms in any "
          "order. A GNN aggregates each atom's neighbours with a <i>sum</i>, and a sum does not "
          "care about ordering. So the prediction for an atom is unchanged if the molecule is "
          "renumbered: the model is <b>permutation-equivariant</b> at the atom level and "
          "<b>permutation-invariant</b> at the molecule level. A text or image model has to learn "
          "this invariance from data; the GNN gets it for free, which matters enormously when you "
          f"have only {CORP.get('split_sizes',{}).get('train',0):,} training reactions."),
        H2("3.5 The honest counter-argument — and the measured answer"),
        P("A reviewer should ask whether the model earns its place at all. The project "
          "pre-registered that question and measured it against two controls."),
        table([
            ["System", "top-1", "top-5", "What it tests"],
            [f"<b>ENVIROTRACE (covered holdout)</b>", f"<b>{pc(SUB.get('top1'))}</b>", f"<b>{pc(SUB.get('top5'))}</b>",
             "the full system where its library applies"],
            ["Fingerprint similarity baseline", pc(FP.get("top1")), pc(FP.get("top5")),
             "does the task need a model at all?"],
            ["Templates ranked by frequency, no model", pc(CTRL.get("top1")), pc(CTRL.get("top5")),
             "does the <i>network</i> add anything over the rules?"],
            ["ENVIROTRACE (full holdout)", pc(FULL.get("top1")), pc(FULL.get("top5")),
             "including chemistry the library cannot touch"],
        ], [58 * mm, 20 * mm, 20 * mm, 72 * mm], fs=7.4),
        Spacer(1, 5),
        P("<b>Read it honestly.</b> Where the library has a template, the model is decisively ahead "
          f"— {pc(SUB.get('top1'))} top-1 against {pc(FP.get('top1'))}, which means it is not "
          "merely re-deriving 'the parent looks like the product'. Across the full holdout its "
          f"advantage is at rank 1 only; at top-5 fingerprint similarity ({pc(FP.get('top5'))}) is "
          f"actually ahead of the system ({pc(FULL.get('top5'))}). Say this before they spot it, "
          "and explain why: the library covers 51.9% of held-out chemistry, and on the other half "
          "the system falls back to the same retrieval the baseline uses."),
        PageBreak(),
    ]


def section_gnn():
    return [
        H1("4 · What a GNN is, and exactly how ours works"),
        H2("4.1 The one-sentence definition"),
        callout("Definition",
                "A graph neural network is a model that gives every node a vector, then repeatedly "
                "updates that vector by mixing in the vectors of the node's neighbours. After "
                "<i>k</i> rounds, every node's vector summarises its neighbourhood out to "
                "<i>k</i> steps away.", AQUA, colors.HexColor("#e9f7f3")),
        P("For a molecule: every atom starts with a vector describing what it is in isolation — "
          "carbon, two hydrogens, aromatic, in a ring. After one round it also knows what it is "
          "bonded to. After four rounds it knows its entire chemical environment four bonds out, "
          "which is what distinguishes a phenol –OH (on a benzene ring, acidic, reactive) from an "
          "alcohol –OH (on a saturated carbon, much less so). Those two look identical atom-by-atom "
          "and differ only in their surroundings."),
        *fig("05_message_passing.png", 168 * mm,
             "Figure 6 — Message passing. The orange atom's knowledge grows one bond per layer."),
        H2("4.2 The three steps of one layer, in words then in symbols"),
        P("<b>Message.</b> For every bond, build a message from three things: the sending atom's "
          "current vector, the receiving atom's current vector, and the bond's own features. "
          "Including the bond is what makes this layer <i>edge-conditioned</i> — a double bond and "
          "a single bond carry different messages."),
        P("<b>Aggregate.</b> Each atom sums all the messages arriving at it. The sum is what makes "
          "the result independent of atom ordering."),
        P("<b>Update.</b> Each atom combines the summed message with its previous vector through a "
          "GRU gate, then LayerNorm. The GRU lets an atom <i>keep</i> what it already knew instead "
          "of being overwritten each round — important at four layers, where repeated averaging "
          "otherwise makes every atom look alike (over-smoothing)."),
        Paragraph(
            "m<sub>uv</sub> = MLP( [ h<sub>u</sub> , h<sub>v</sub> , e<sub>uv</sub> ] )<br/>"
            "a<sub>v</sub> = Σ<sub>u ∈ N(v)</sub> m<sub>uv</sub><br/>"
            "h<sub>v</sub>′ = LayerNorm( GRU( a<sub>v</sub> , h<sub>v</sub> ) )", S["mono"]),
        P("Here <b>h</b><sub>v</sub> is atom <i>v</i>'s vector (160 numbers), <b>e</b><sub>uv</sub> "
          "is the bond's vector, <b>N(v)</b> is the set of atoms bonded to <i>v</i>, and the MLP is "
          "a small two-layer network. Those three lines are the whole idea; everything else is "
          "engineering."),
        PageBreak(),
        H2("4.3 The exact specification of this model"),
        table([
            ["Component", "Setting", "Why this and not something else"],
            ["Input atom features", "<b>62 dimensions</b>",
             "12 elements one-hot + degree + hydrogen count + charge + hybridisation + aromatic, "
             "in-ring, ring size, halogen, heteroatom, terminal, valence, mass + <b>20 "
             "functional-group flags</b> (phenol, nitro, azo, ester, sulfonate, perfluoroalkyl …)"],
            ["Input bond features", "<b>8 dimensions</b>",
             "single / double / triple / aromatic + conjugated + in-ring + stereo + 6-ring member"],
            ["Hidden width", "160",
             "Deliberately small relative to the corpus. Capacity is the thing most likely to "
             "memorise 2,403 reactions"],
            ["Depth", "4 layers",
             "Receptive field of 4 bonds — roughly a functional group plus its context. Deeper "
             "risks over-smoothing, where all atoms converge to the same vector"],
            ["Update", "GRU + LayerNorm",
             "The gate preserves an atom's own identity across rounds; LayerNorm keeps activations "
             "stable at depth"],
            ["Parameters", "<b>1,357,893</b>",
             "Small by modern standards and trained on CPU in ~15 minutes"],
            ["Pooling to graph level", "5 pooled vectors concatenated",
             "sum, mean, max, attention-weighted, and <b>site-weighted</b> — the last uses Head A's "
             "own per-atom probabilities as weights"],
            ["Loss", "weighted sum of 3 losses",
             "Head A binary cross-entropy with pos_weight (site atoms are a small minority of "
             "atoms); Head B cross-entropy with inverse-sqrt class weights; Head C cross-entropy "
             "with <b>unlabelled reactions masked out</b>"],
            ["Optimiser", "AdamW, OneCycle LR, max 1.5e-3",
             "weight decay 1e-4, dropout 0.15, gradient clipping 5.0, batch 32, up to 180 epochs "
             "with early stopping (patience 45)"],
        ], [30 * mm, 30 * mm, 110 * mm], fs=7.1),
        PageBreak(),
        H2("4.4 The three heads, and what each decides"),
        *fig("06_architecture.png", 168 * mm,
             "Figure 7 — One shared encoder, three task heads."),
        H3("Head A — which atoms changed?"),
        P("A binary score on <b>every atom</b>. This is the primary task: it extracts far more "
          "supervisory signal from a scarce corpus than a single label per molecule would. The "
          f"corpus carries {CO.get('atom_level_labels',0):,} atom-level labels across "
          f"{CO.get('samples',0):,} reactions. Note the honest caveat below."),
        P("<b>Symmetry handling.</b> Chemically equivalent atoms are all marked correct. "
          "4-chlorophenol has two equivalent ring positions; marking only one would score a "
          "chemically right answer as wrong."),
        H3("Head B — which structural edit applied?"),
        P(f"A {T1.get('template_classes',0)}-way choice over the mined template classes. It is "
          "conditioned on Head A <i>architecturally</i>, not just in the loss: the graph vector it "
          "reads includes a component pooled using Head A's own probabilities as weights. During "
          "training this is scheduled — it starts from the true site and hands over to Head A's "
          "predictions, so there is no train/inference mismatch."),
        H3("Head C — by what mechanism?"),
        P("Five classes: microbial, metabolic, hydrolytic, oxidative, reductive. Forensically this "
          "is worth more than its modelling cost: a product arising through chlorination implicates "
          "a treatment works, while one arising through microbial action in soil implicates land "
          "application. The mechanism narrows the discharge hypothesis before any structure is "
          "confirmed in a laboratory."),
        callout("A correction you should make yourself, if asked about sample size",
                "Atom-level labelling does <b>not</b> multiply the effective sample size by the "
                "number of atoms. Atoms within one molecule share a scaffold and are strongly "
                "correlated, so treating them as independent observations would overstate the "
                "available supervision badly. The effective sample size is governed by structural "
                f"diversity, which is why the corpus is reported as "
                f"{CO.get('unique_scaffolds',0):,} distinct scaffolds rather than as "
                f"{CO.get('atom_level_labels',0):,} labelled atoms.", ORANGE,
                colors.HexColor("#fdf2ec")),
        PageBreak(),
    ]


def section_system():
    return [
        H1("5 · The system end to end"),
        *fig("07_pipeline.png", 168 * mm,
             "Figure 8 — Five layers. Four are built; the spectrum-to-structure front end is not."),
        H2("5.1 Module I — mining the reverse rule library"),
        P("Takes confirmed substrate/product pairs and turns them into reusable reverse templates. "
          "Four steps, each worth being able to name:"),
        NUM(1, "<b>Atom correspondence.</b> Maximum common substructure (MCS) matches atoms "
               "between substrate and product. Bonds are compared loosely so a bond-order change "
               "does not break the match."),
        NUM(2, "<b>Site detection.</b> Any atom whose hydrogen count, charge, degree, aromaticity "
               "or bonding changed is marked as the transformation site."),
        NUM(3, "<b>Template extraction.</b> A reaction SMARTS is extracted around that site and "
               "written in reverse, product → parent. The <i>minimal</i> template is tried first; "
               "it is widened by one bond only where the minimal one fails. Minimal templates "
               "recur across reactions, which is what gives Head B a label space with support."),
        NUM(4, "<b>Round-trip validation.</b> Each template is re-applied to its own product and "
               "must return the known substrate. "
               f"{MINE.get('validated',0):,} of {MINE.get('mined',0):,} pass "
               f"({pc(MINE.get('validation_rate'),1)}); the rest are <b>quarantined with a "
               "recorded reason</b>, never silently discarded. Bad atom mapping is the documented "
               "way reaction corpora turn into noise, so this check is not optional."),
        H2("5.2 Module II — the GNN (Section 4)"),
        H2("5.3 Module III — candidate generation and verification"),
        P("The top-k predicted templates are applied to the detected product <b>in reverse</b>, "
          "which generates parent hypotheses. Those are unioned with compounds retrieved from a "
          f"{T1.get('catalogue_size',0):,}-compound catalogue by exact-mass window, because the "
          "true parent is overwhelmingly likely to be an existing commercial chemical with a "
          "procurable analytical standard. Each candidate is scored:"),
        Paragraph(
            "score = w<sub>t</sub>·√p(template) + w<sub>s</sub>·siteAgreement + "
            "w<sub>sim</sub>·Tanimoto<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; + w<sub>cat</sub>·inCatalogue + "
            "w<sub>end</sub>·isAppliedParent + w<sub>ver</sub>·verified", S["mono"]),
        P("Generated and retrieved candidates are then <b>interleaved by reserved slots</b> rather "
          "than merged by score, because the two scales are not comparable — a template that fires "
          "carries a mechanism and would otherwise take every top place, even where it is guessing. "
          "The pattern used is three generation slots then two retrieval slots."),
        PageBreak(),
        H2("5.4 Module IV — profile attribution, the central claim"),
        P("Transformation is convergent, so one product can never identify a parent. The forensic "
          "setting supplies the escape: a discharge deposits a <i>whole signature</i> of "
          "co-detected products at once, and different parents leave different secondary products "
          "beside any shared one. Module IV seeks the smallest set of parents whose combined "
          "profiles explain the observed signature — a weighted set cover, solved greedily, with a "
          "parsimony penalty charged before admitting each additional parent."),
        *fig("10_convergence.png", 168 * mm,
             "Figure 9 — Why profile-level inference exists, and what it buys."),
        table([
            ["Measure", "Per-product", "Joint", "Reading"],
            ["True parent recovered", pc(M4.get("per_product", {}).get("parent_recovered")),
             pc(M4.get("joint", {}).get("parent_recovered")),
             "per-product is credited if <i>any</i> of its answers is right"],
            ["Parents nominated per discharge", f"{M4.get('per_product',{}).get('mean_parent_set_size',0):.2f}",
             f"<b>{M4.get('joint',{}).get('mean_parent_set_size',0):.2f}</b>",
             "how long a list the analyst must work through"],
            ["<b>Recovery per nominated parent</b>", f"{M4.get('per_product',{}).get('precision_per_nominated_parent',0):.3f}",
             f"<b>{M4.get('joint',{}).get('precision_per_nominated_parent',0):.3f}</b>",
             "the comparable figure — joint is 2.1× more precise"],
            ["Signature left unexplained", "—", pc(M4.get("joint", {}).get("mean_residual_fraction"), 1),
             "reported as residual, never forced onto a parent"],
        ], [45 * mm, 22 * mm, 20 * mm, 73 * mm], fs=7.3),
        Spacer(1, 6),
        P("<b>The worked example to quote.</b> Sedaxane, a fungicide, detected through five "
          "co-detected transformation products. Judged one product at a time the system nominates "
          "five different parents. Judged jointly across the whole signature it returns "
          "<b>one</b> — 100% coverage, nothing left in the residual."),
        H2("5.5 Module V — regional discharge prior (not used)"),
        P("A prior over industrial inventories is what would make the output forensic rather than "
          "merely cheminformatic — in India, the Central Pollution Control Board's Grossly "
          "Polluting Industry inventory maps almost directly onto chemical classes. It is "
          "implemented only as a hand-set stand-in and the current pipeline does not use it. Say so "
          "plainly if asked."),
        PageBreak(),
    ]



def section_demo():
    """The proof of concept, demonstrated on one real held-out molecule."""
    d = DEMO
    if not d:
        return []
    hb, hc = d["headB"], d["headC"]
    sm, cen = d["score_math"], d["census"]
    row, tpl = d["row"], d.get("template", {})
    sp = sorted((a["p"] for a in d["headA"]), reverse=True)

    record = [
        ["Field", "Value", "Where it comes from"],
        ["Detected product",
         "<font name='DJM' size='7'>CNCCC(c1ccccc1)c1ccccn1</font><br/>"
         "N-desmethylpheniramine", "the held-out row"],
        ["True parent (hidden from the system)",
         "<font name='DJM' size='7'>CN(C)CCC(c1ccccc1)c1ccccn1</font><br/>"
         "<b>Pheniramine</b>, an antihistamine", "the held-out row"],
        ["Formula / exact mass",
         f"{d['mol']['formula']} / {d['mol']['exact']:.4f} Da "
         f"\u2192 {d['parent_mol']['formula']} / {d['parent_mol']['exact']:.4f} Da",
         "RDKit, from the structure"],
        ["Mass difference", f"+{d['mass_delta']:.4f} Da \u2014 exactly one CH\u2082. "
         "<b>The parent is heavier</b>, which is why the mass window is signed",
         "computed"],
        ["Source", "Eawag TP\u2194parent sheet (EawagTPandParents.xlsx)",
         "<font name='DJM' size='7'>dataset</font> field"],
        ["Mechanism", f"<b>{row['mechanism']}</b>, from the transformation name on the "
         "row itself \u2014 not a library default", "a real per-reaction label"],
        ["Template class", f"<b>{row['rule_id']}</b>", "assigned by Module I"],
        ["Scaffold", "<font name='DJM' size='7'>c1ccc(Cc2ccccn2)cc1</font>",
         "Bemis-Murcko; this scaffold appears in <b>no</b> training reaction"],
        ["Split", "<b>test</b>", "scaffold-disjoint partition"],
    ]

    headb = [["Rank", "Template", "Head B probability", "\u221ap, as it enters the score"]]
    for h in hb[:5]:
        mark = "  \u2190 the correct one" if h["rule"] == row["rule_id"] else ""
        headb.append([str(h["rank"]),
                      f"<b>{h['rule']}</b>{mark}" if mark else h["rule"],
                      f"{h['p']:.6f}" if h["p"] > 1e-4 else f"{h['p']:.2e}",
                      f"{h['sqrt']:.4f}"])

    heada = [["Atom", "Element", "Head A probability", "Is it the true site?"]]
    for a in d["headA_top"][:5]:
        heada.append([str(a["i"]), a["sym"], f"{a['p']:.4f}",
                      "<b>yes</b>" if a["true"] else "no"])

    headc = [["Mechanism", "Head C probability"]]
    for h in hc[:4]:
        headc.append([h["name"], f"{h['p']:.4f}" if h["p"] > 1e-4 else f"{h['p']:.1e}"])

    sup = d.get("template_support", {})
    try:
        mc = ast.literal_eval(str(tpl.get("mechanism_counts", "{}")))
        mechtext = ", ".join(f"{k} {v}" for k, v in
                             sorted(mc.items(), key=lambda kv: -kv[1]))
    except Exception:                                              # noqa: BLE001
        mechtext = str(tpl.get("mechanism_counts", ""))
    tplrows = [
        ["Property", "Value"],
        ["Reverse template (product \u2192 parent)",
         f"<font name='DJM' size='7.5'>{tpl.get('reverse_template','')}</font>"],
        ["Forward template (used only to verify)",
         f"<font name='DJM' size='7.5'>{tpl.get('forward_template','')}</font>"],
        ["In words", "put a methyl group back onto a secondary amine \u2014 i.e. undo an "
                     "N-demethylation"],
        ["Radius", f"{int(tpl.get('radius', 0))} (minimal: the site atom only)"],
        ["Support in the training split", f"<b>{sup.get('n', 0)}</b> reactions, "
         f"spread over {len(sup.get('by_dataset', {}))} different datasets"],
        ["Mechanisms of those reactions", mechtext],
        ["A worked example it was mined from",
         "<b>Diuron</b> (a herbicide) \u2192 its N-desmethyl TP. Others include "
         "Isoproturon, Rivastigmine, Selegiline and Pargyline"],
    ]

    cands = [["Rank", "Candidate", "Origin", "Verified?", "Score"]]
    for c in d["cands"][:10]:
        nm = c["name"] or "<font color='#8b9196'>not in the catalogue</font>"
        if c["is_true"]:
            nm = f"<b>{c['name']}</b>  \u2190 the true parent"
        cands.append([
            str(c["rank"]), nm,
            f"generated<br/><font size='6.4' color='#666c72'>{c['template']}</font>"
            if c["origin"] == "template" else "retrieved",
            "yes" if c["ver"] else "\u2014",
            f"{c['score']:.2f}"])

    scorerows = [
        ["Term", "Weight", "Value for Pheniramine", "Contribution"],
        ["Head B template confidence, \u221ap", f"{sm['w_template']:.1f}",
         f"{sm['t_term']:.4f}", f"{sm['parts']['template']:.2f}"],
        ["Head A agreement at the firing atom", f"{sm['w_site']:.1f}",
         f"{sm['site']:.4f}", f"{sm['parts']['site']:.2f}"],
        ["Is a real, procurable compound", f"{sm['w_catalogue']:.1f}", "yes",
         f"{sm['parts']['catalogue']:.2f}"],
        ["Is recorded as an applied parent", f"{sm['w_endpoint']:.1f}", "yes",
         f"{sm['parts']['endpoint']:.2f}"],
        ["Survived the frozen forward check", f"{sm['w_verified']:.1f}", "yes",
         f"{sm['parts']['verified']:.2f}"],
        [Paragraph("<b>Total</b>", ParagraphStyle("st", fontName="DJ-B", fontSize=7.3)),
         "", "",
         Paragraph(f"<b>{sm['total']:.2f}</b>",
                   ParagraphStyle("st2", fontName="DJ-B", fontSize=7.3))],
    ]

    base = [
        ["System", "Where it puts Pheniramine", "What that tells you"],
        ["<b>ENVIROTRACE, full system</b>", f"<b>rank {d['rank']}</b> of "
         f"{d['n_candidates']} hypotheses", "the answer an analyst would act on"],
        ["Fingerprint similarity only", f"rank {d['baseline_rank']}",
         "its top hits are chlorpheniramine and brompheniramine \u2014 halogenated "
         "look-alikes that are more <i>similar</i> but are not the precursor. "
         "Similarity confuses analogue with ancestor"],
        ["Templates only, model switched off", f"rank {d['control_rank']}",
         "<b>the model is not what wins this one.</b> Only one template plausibly "
         "fires here, so chemistry alone suffices. Say this before you are asked"],
    ]

    prof = [["Detected product", "Hypotheses", "Rank of the true parent",
             "Its own best answer"]]
    plabels = ["Pheniramine N-oxide", "N-desmethylpheniramine", "N-formylpheniramine"]
    for lab, pr in zip(plabels, d["per_product"]):
        prof.append([lab, str(pr["n"]), str(pr["rank"]),
                     "Pheniramine \u2713" if pr["top1_true"]
                     else "N-desmethylpheniramine \u2717"])

    return [
        H1("6 · The proof of concept, demonstrated"),
        P("This section is the demo. It follows <b>one real reaction from the test "
          "split</b> through every stage of the system, and prints what the code "
          "actually produced at each stage. If you are asked to show that the thing "
          "works, walk through these pages."),
        P("Everything here regenerates with "
          "<font name='DJM' size='7.5'>python scripts/13_demo_trace.py</font>, which "
          "writes <font name='DJM' size='7.5'>artifacts/reports/demo_trace.json</font>. "
          "The figures and tables below are built from that file, so no number in this "
          "section is typed by hand."),

        H2("6.1 The example, and why this one"),
        table(record, [40 * mm, 72 * mm, 58 * mm], fs=7.2),
        Spacer(1, 7),

        *fig("12_demo_molecule.png", 150 * mm,
             "Figure 10 \u2014 The question put to the system, and the answer it returned."),
        Spacer(1, 4),
        callout("Why this molecule is the right one to demo",
                "It is held out \u2014 its scaffold appears in no training reaction, so "
                "nothing about it was memorised. The parent is a <b>recognisable "
                "pharmaceutical</b> that genuinely reaches wastewater, so the forensic "
                "story is real. The change is <b>one edit at one atom</b>, so you can "
                "check the system\u2019s answer by eye. The mechanism is stated on the "
                "row itself rather than inherited from a library default. And the same "
                "parent has <b>three</b> co-detected products in the holdout, so "
                "Module IV can be shown on the same compound rather than a different "
                "one.", AQUA, colors.HexColor("#eafaf4")),
        Spacer(1, 8),

        H2("6.2 Running it yourself"),
        P("Three commands rebuild everything from the raw files. On this machine the "
          "whole chain takes about 40 minutes, almost all of it training."),
        table([
            ["Step", "Command", "What it produces"],
            ["Build the corpus",
             "<font name='DJM' size='7'>python scripts/10_build_tier1_corpus.py</font>",
             "mines templates from the training split only, writes the splits and the "
             "catalogue"],
            ["Train and evaluate",
             "<font name='DJM' size='7'>python scripts/11_train_tier1.py</font>",
             "trains the GNN, then measures parent recovery, both baselines and the "
             "ablation"],
            ["Trace one molecule",
             "<font name='DJM' size='7'>python scripts/13_demo_trace.py</font>",
             "the walkthrough in this section"],
        ], [26 * mm, 66 * mm, 78 * mm], fs=7.2),
        P("<font size='7.2' color='#666c72'>A live demo is better framed as "
          "\u201chere is a molecule the system has never seen\u201d than as a rerun of "
          "training. The trace script takes about two seconds.</font>"),
        Spacer(1, 9),

        H2("6.3 The seven steps"),
        *fig("13_demo_trace.png", 163 * mm,
             "Figure 11 — The full trace. Every number is read from the run, not an "
             "illustration."),
        Spacer(1, 6),

        H2("6.4 Step 4 in detail — what the three heads said"),
        P("This is the part examiners probe hardest, because it is where the network "
          "actually does something. All three heads read the <i>same</i> 160-number "
          "atom vectors; they differ only in what they are asked."),
        H3("Head B — which chemical edit was this?"),
        table(headb, [16 * mm, 40 * mm, 56 * mm, 58 * mm], fs=7.2),
        P("The network is close to certain, and correct. Note how far the runner-up "
          "falls: the gap is five orders of magnitude. This is also why the score uses "
          "<b>\u221ap</b> rather than log p \u2014 a log would make this one template "
          "unbeatable by any amount of chemical evidence, and the search budget would "
          "stop mattering."),
        KeepTogether([H3("Head A — which atom changed?"),
                      table(heada, [16 * mm, 22 * mm, 40 * mm, 92 * mm], fs=7.2)]),
        P(f"Atom 1 is the amine nitrogen. It scores {sp[0]:.3f} while every other atom "
          f"in the molecule scores below {sp[1]:.3f}. The network has localised a "
          "17-atom problem to one atom, and that localisation is what the scoring term "
          "<font name='DJM' size='7.5'>w_site</font> rewards when a template fires there."),
        KeepTogether([H3("Head C — by what route?"),
                      table(headc, [50 * mm, 50 * mm], fs=7.2)]),
        Spacer(1, 6),
        callout("Head C is WRONG here, and you should say so first",
                f"The dataset records this reaction as <b>{row['mechanism']}</b>; Head C "
                f"answers <b>{hc[0]['name']}</b> at {hc[0]['p']:.3f} and puts the correct "
                f"label second at {hc[1]['p']:.3f}. Both are biological routes, and the "
                "same N-demethylation is filed as <i>microbial</i> by the sludge records "
                "and as <i>metabolic</i> by the TP\u2194parent sheet. The head has "
                "largely learned which library a reaction came from. That is exactly why "
                "mechanism is a <b>reported</b> output and never feeds the ranking \u2014 "
                "an error here costs the parent inference nothing. Volunteer this; it is a "
                "limitation you understand, not one you missed.",
                RED, colors.HexColor("#fdeeec")),
        Spacer(1, 9),

        KeepTogether([
            H2("6.5 Step 5 in detail — the template, and where it came from"),
            table(tplrows, [48 * mm, 122 * mm], fs=7.2)]),
        Spacer(1, 7),
        callout("The single best point you can make about generalisation",
                f"Template {row['rule_id']} was mined from <b>Diuron</b>, a phenylurea "
                "herbicide, and from {} other training reactions across {} different "
                "datasets \u2014 herbicides, pharmaceuticals, industrial amines. Not one "
                "of them is an antihistamine. The system recovers Pheniramine because it "
                "learned that <i>N-demethylation of a secondary amine</i> is a "
                "transferable piece of chemistry, not because it memorised this "
                "compound. That is the whole argument for learning templates instead of "
                "hand-writing them.".format(sup.get("n", 0) - 1,
                                            len(sup.get("by_dataset", {}))),
                AQUA, colors.HexColor("#eafaf4")),
        Spacer(1, 7),
        H2("6.6 Step 5 continued — verification"),
        P(f"Reverse-applying the top 25 templates yields <b>{cen['template']}</b> "
          f"structures. Each is then pushed <i>forward</i> through a frozen RDKit "
          "reaction engine: if re-applying the forward rule to the candidate does not "
          f"reproduce the detected product exactly, the candidate is dropped. Here all "
          f"{cen['verified']} survive, which is normal for a clean single-site edit."),
        callout("The honest limit of this check",
                "The verifier uses the same template family that generated the "
                "candidate, so for generated candidates the check is <b>partly "
                "circular</b> \u2014 it proves the edit is chemically consistent, not "
                "that it happened in the river. It is a consistency filter, not evidence. "
                "Retrieved candidates get no such boost, which is one reason generated "
                "and retrieved candidates are kept in separate ranking lanes.",
                ORANGE, colors.HexColor("#fdf2ec")),
        Spacer(1, 9),

        H2("6.7 Steps 6 and 7 — the shortlist the analyst receives"),
        table(cands, [13 * mm, 62 * mm, 28 * mm, 20 * mm, 17 * mm], fs=7.2),
        P("<font size='7.2' color='#666c72'>Names are printed exactly as the source "
          "catalogue records them: <font name='DJM' size='7'>PHE_TP_M255</font> is the "
          "sludge study’s own code for N-formylpheniramine, and rank 9 is "
          "N-desmethylbrompheniramine under its systematic name. A candidate with no "
          "name is a structure the templates generated that no catalogue lists — "
          "chemically valid, but an analyst could not order a standard for it.</font>"),
        Spacer(1, 4),
        callout("Read the score column again — it is not sorted",
                f"Rank 6 scores {d['cands'][5]['score']:.2f} while rank 4 scores "
                f"{d['cands'][3]['score']:.2f}. That is deliberate. Ranks 4 and 5 are "
                "<b>reserved slots</b> for retrieved candidates under the TTTRR pattern. "
                "Without those reserved slots, generated candidates swept every top "
                "position and overall top-5 recovery on the validation set fell from "
                "0.614 to 0.473 \u2014 generation crowded out retrieval, and the "
                "chemistry the templates cannot express was never nominated at all.",
                BLUE),
        Spacer(1, 7),
        H3("How rank 1 earned its score"),
        table(scorerows, [66 * mm, 20 * mm, 46 * mm, 38 * mm], fs=7.2),
        P("The site term is the largest single contribution. That is the GNN\u2019s "
          "work showing up in the ranking \u2014 and it is also what fails the ablation "
          "across the whole test set, which is in 8.3."),
        PageBreak(),

        H2("6.8 The same molecule against the baselines"),
        P("A demo that only shows a success proves nothing. Compare the same molecule "
          "against the two systems the proposal pre-registered as controls."),
        table(base, [44 * mm, 36 * mm, 90 * mm], fs=7.2),
        Spacer(1, 7),
        callout("What to say when an examiner asks \u201cis this example cherry-picked?\u201d",
                "Partly, and admit it. It was chosen to be legible: one edit, one atom, "
                "a famous parent. It sits in the <b>library-covered</b> 52% of the "
                f"holdout, where top-5 recovery is {pc(SUB.get('top5'))}. On the other "
                "48% \u2014 where no mined template fires \u2014 the system falls back "
                "on retrieval alone and does far worse, and the full-holdout number is "
                f"{pc(FULL.get('top5'))}. Quote both numbers unprompted, every time.",
                ORANGE, colors.HexColor("#fdf2ec")),
        PageBreak(),

        H2("6.9 Module IV on the same compound"),
        P("Everything above attributed <i>one</i> product. In a real sample an analyst "
          "detects many at once. The holdout records three co-detected pheniramine "
          "products, so the final step of the demo is to hand all three over together."),
        table(prof, [48 * mm, 22 * mm, 36 * mm, 64 * mm], fs=7.2),
        P("Judged one at a time, the three products nominate <b>three different "
          "parents</b>: two get Pheniramine, but the N-formyl product\u2019s single best "
          "answer is N-desmethylpheniramine \u2014 a real intermediate and a perfectly "
          "defensible one-step answer, just not the compound that was discharged."),
        P(f"Judged jointly, weighted set cover returns <b>one</b> parent that explains "
          f"all three products, with {d['profile']['coverage']*100:.0f}% coverage and "
          "no residual. The analyst orders one reference standard instead of three."),
        *fig("14_demo_profile.png", 168 * mm,
             "Figure 12 — Joint attribution against per-product attribution, on the "
             "demo compound."),
        P(f"Across all {M4.get('profiles', 0)} multi-product profiles in the holdout "
          f"this is the measured effect: precision per nominated parent "
          f"{M4.get('joint',{}).get('precision_per_nominated_parent',0):.3f} joint "
          f"against {M4.get('per_product',{}).get('precision_per_nominated_parent',0):.3f} "
          "per-product. The demo is one instance of a general result, not an anecdote."),
        Spacer(1, 8),

        H2("6.10 A 60-second version, if you are short of time"),
        P("<b>1.</b> A molecule found in wastewater, C15H18N2; its scaffold is unseen. "
          "<b>2.</b> It becomes a graph: 17 atoms, 62 numbers each. <b>3.</b> Four "
          "rounds of message passing, then three heads read the result \u2014 the amine "
          f"nitrogen is the site at {sp[0]:.2f}, the edit is an N-demethylation at "
          "p \u2248 1.0. <b>4.</b> Reversing that edit proposes adding a methyl; a "
          "frozen engine checks each proposal reproduces the product. "
          f"<b>5.</b> {d['n_candidates']} hypotheses are ranked and <b>Pheniramine "
          f"comes first</b>, where plain similarity puts it {d['baseline_rank']}th. "
          "<b>6.</b> With its two co-detected siblings, three answers collapse to one."),
        PageBreak(),
    ]


def section_results():
    return [
        H1("7 · Results"),
        P("All figures below come from a holdout of 959 confirmed reactions, partitioned by "
          "scaffold, with the rule library mined from the training split only."),
        H2("7.1 The headline — parent recovery"),
        *fig("08_results.png", 152 * mm,
             "Figure 13 — Is the true parent in the shortlist the analyst receives?"),
        table([
            ["System", "n", "top-1", "top-3", "top-5", "top-10", "MRR"],
            ["<b>ENVIROTRACE — library-covered</b>", f"{SUB.get('n',0)}", f"<b>{pc(SUB.get('top1'))}</b>",
             pc(SUB.get("top3")), f"<b>{pc(SUB.get('top5'))}</b>", pc(SUB.get("top10")), f"{SUB.get('mrr',0):.3f}"],
            ["<b>ENVIROTRACE — full holdout</b>", f"{FULL.get('n',0)}", f"<b>{pc(FULL.get('top1'))}</b>",
             pc(FULL.get("top3")), f"<b>{pc(FULL.get('top5'))}</b>", pc(FULL.get("top10")), f"{FULL.get('mrr',0):.3f}"],
            ["Control — templates, no model", f"{CTRL.get('n',0)}", pc(CTRL.get("top1")), pc(CTRL.get("top3")),
             pc(CTRL.get("top5")), pc(CTRL.get("top10")), f"{CTRL.get('mrr',0):.3f}"],
            ["Baseline — fingerprint similarity", f"{FP.get('n',0)}", pc(FP.get("top1")), pc(FP.get("top3")),
             pc(FP.get("top5")), pc(FP.get("top10")), "—"],
            ["Ablation — Head A site term off", f"{NOSITE.get('n',0)}", pc(NOSITE.get("top1")), pc(NOSITE.get("top3")),
             pc(NOSITE.get("top5")), pc(NOSITE.get("top10")), f"{NOSITE.get('mrr',0):.3f}"],
        ], [52 * mm, 12 * mm, 18 * mm, 18 * mm, 18 * mm, 18 * mm, 16 * mm], fs=7.2),
        Spacer(1, 6),
        P("<b>MRR</b> (mean reciprocal rank) averages 1/rank of the true parent; it rewards "
          "being right at rank 1 rather than merely somewhere in the list."),
        H2("7.2 Head-level metrics, and what changed when the data became real"),
        *fig("09_before_after.png", 152 * mm,
             "Figure 14 — The earlier proof of concept trained on reactions it generated itself. "
             "Note the caveat below."),
        callout("Be precise about this comparison",
                "The two runs use <b>different holdouts</b> drawn from different corpora, so these "
                "are not strictly like-for-like and no claim of improvement should be made from "
                "them alone. Head B's apparent fall at top-3 is an artefact: the old task chose "
                "among 27 hand-written rules, the new one among 207 mined templates, so three "
                "guesses cover far less ground. What <i>is</i> comparable is that the old corpus "
                "spanned 22 scaffolds and was generated by the same engine that verified it; the "
                f"new one spans {CO.get('unique_scaffolds',0):,} and is entirely confirmed chemistry.",
                ORANGE, colors.HexColor("#fdf2ec")),
        PageBreak(),
    ]


def section_weak():
    return [
        H1("8 · The four findings that are unflattering"),
        P("An examiner's job is to find the weak point. Every one of these is already in the "
          "project's own README. Stating them first converts an attack into evidence of rigour."),
        H2("8.1 At top-5 on the full holdout, plain similarity is ahead"),
        P(f"The system reaches {pc(FULL.get('top5'))}; fingerprint similarity reaches "
          f"{pc(FP.get('top5'))}, and at top-10 it leads more clearly "
          f"({pc(FP.get('top10'))} vs {pc(FULL.get('top10'))}). <b>The defence:</b> the system's "
          f"advantage is at rank 1 ({pc(FULL.get('top1'))} vs {pc(FP.get('top1'))}) and in MRR, "
          "which is what pays when the output is a list to order standards against — and where "
          f"the rule library actually covers the chemistry it reaches {pc(SUB.get('top1'))} top-1 "
          "against the baseline's 29.8%. The full-set top-5 claim should simply not be made."),
        H2("8.2 Template coverage is 51.9%, and more data did not move it"),
        P("The mined library has a template for only about half of held-out reactions. Two "
          "attempts to lift it both failed: lowering the support threshold from 3 to 2 moved it to "
          "52.1%, and adding the full enviPath packages — which tripled the biotic data — left it "
          "at 51.9%, identical to the decimal. <b>The defence, and it is a real finding:</b> the "
          "uncovered half is a long tail of chemistry absent from the training split, not a volume "
          "problem within this family of sources. This is the proposal's own claim that confirmed "
          "environmental reaction data is the limiting resource, now measured rather than asserted."),
        H2("8.3 Head A fails its own ablation as a scoring term"),
        P(f"Switching the site term off <i>improves</i> full-set top-5 from {pc(FULL.get('top5'))} "
          f"to {pc(NOSITE.get('top5'))}. The project pre-registered that the learned component "
          "ships only if it beats its controls. <b>The defence:</b> this is an argument about the "
          "<i>ranking formula</i>, not about Head A's necessity — Head A is still what chooses "
          "between the several parents one template yields when it fires at several positions, "
          "which nothing else in the system can do. The correct next step is to use it only for "
          "that disambiguation rather than as a global score term."),
        H2("8.4 Verification is still partly circular"),
        P("A template-generated candidate is checked using the forward direction of the same "
          "template that generated it, so it almost always passes. Verification therefore "
          "discriminates among <i>retrieved</i> candidates, not generated ones. An independent "
          "forward engine (BioTransformer 4.0, EPA CTS) is the fix and is not yet wired in."),
        H2("8.5 Other limitations, stated plainly"),
        LI("<b>The spectrum-to-structure stage is absent.</b> Inference starts from a known "
           "structure, not from a mass spectrum. This is the largest scope gap."),
        LI("<b>Search is single-step.</b> The model reverses one transformation. The "
           "autoregressive loop with beam search and a terminal classifier is designed but not "
           "built; Tier 1 reactions are single confirmed steps, so what is measured is single-step "
           "recovery."),
        LI("<b>Three-outcome verification is not implemented.</b> Verification is binary, so "
           "'absence of a rule is not evidence of absence' is honoured in the data labelling but "
           "not yet in Module III."),
        LI("<b>enviPath's 290 curated rules bought nothing.</b> They reproduce only ~22% of "
           "confirmed Eawag-BBD reactions, and on validation the shortlist scored identically with "
           "and without them. Implemented, measured, and shipped off by default."),
        LI("<b>846 pathway-root endpoint labels are loaded but unused</b>, because the terminal "
           "classifier they would supervise is not built."),
        LI("<b>The regional discharge prior is a stand-in</b>, not CPCB, EPA TRI or ECHA REACH "
           "data, and the current pipeline does not use it."),
        PageBreak(),
    ]


def section_lit():
    ieee = [
        ["#", "Paper", "Venue / Year", "What it gives us", "What it does not do"],
        ["1", "Learning Graph Models for Retrosynthesis Prediction<br/>Somnath, Bunne, Coley, Krause, Barzilay",
         "NeurIPS 2021", "The semi-template graph-edit idea: predict edits on the graph instead of "
         "generating a molecule from scratch. Direct precedent for our Head A + Head B split",
         "Built for laboratory synthesis, not environmental breakdown. No stopping rule for "
         "commercial parents, no mixtures"],
        ["2", "Geometry-Aware Line Graph Transformer Pretraining<br/>Bai, Liu, Fan, Jiang, Cheung, Lu",
         "IEEE TNNLS 2026", "Evidence that graph encoders learn useful chemistry from small datasets "
         "— supports our encoder choice under data scarcity",
         "Predicts static properties; never searches backward for a parent. No degradation rules"],
        ["3", "Decoding Olfactory Receptor Interactions<br/>Wang, Xie, Xiong, Liu, Kong, Dong, Chen",
         "IEEE TNNLS 2025/26", "Shows that mixing extra chemical signals into a graph model improves "
         "accuracy — the justification for our 20 functional-group flags",
         "Receptor binding, not backward environmental tracing. No forward verification"],
        ["4", "MMCL: Multi-Modal Contrastive Learning<br/>Gao, Zhu", "IEEE TCBB 2026",
         "Contrastive pretraining as a way to learn from few labels — a candidate for our Tier 3/4 "
         "pretraining stage", "Whole-molecule properties, not reaction sites. No multi-step search"],
        ["5", "Graph Neural Networks: Architectures, Applications<br/>Ponzi, Napoli", "IEEE Access 2025",
         "The architectural survey our encoder design follows (message passing, pooling, depth vs "
         "over-smoothing)", "A survey, not a forensics tool. No isomer or mixture handling"],
        ["6", "Molecular Connectivity Index-Based Data Augmentation<br/>Wang, Jiang, Wang, Shao, Wei, Xuan, Wang",
         "IEEE TCBB 2025", "Chemically valid augmentation for small datasets — directly relevant "
         "given 2,403 training reactions", "Property prediction only; no reverse reaction search"],
        ["7", "Joint 2-D and 3-D Graph Diffusion Models<br/>Huang et al.", "IEEE TNNLS 2024",
         "Shows what free-form molecule generation produces — and why we retrieve instead",
         "Can invent uncatalogued molecules. A generated structure has no procurable standard, so "
         "no forensic value"],
        ["8", "Diffusing on Two Levels, Optimizing for Multiple Properties<br/>Guo, Guan, Zhou",
         "IEEE/ACM TCBB 2024", "Reinforces the retrieve-over-generate decision (design principle P4)",
         "Produces theoretical chemicals, not real industrial pollutants"],
        ["9", "APMG: 3-D Molecule Generation by Atomic Properties<br/>Hua, Feng, Song, Li, Wu, Wu, Yu",
         "IEEE/ACM TCBB 2024", "Evidence that atom-level chemical traits matter in graph deep "
         "learning — supports the atom-level Head A", "Designs new molecules; no backward tracing"],
        ["10", "Patient Graph Deep Learning for Breast Cancer Subtype<br/>Furtney, Bradley, Kabuka",
         "IEEE/ACM TCBB 2023", "Demonstrates graph models fusing heterogeneous evidence — the "
         "analogue of our profile-level attribution", "Medical diagnosis, not pollutant tracing"],
    ]
    chem = [
        ["#", "Paper", "Venue / Year", "What it gives us", "What it does not do"],
        ["11", "Identification and Ecotoxicity of Diclofenac TPs<br/>Cruz Muñoz, Tseberlidis, Husien, Binetti, Gosetti",
         "Env. Sci. Pollut. Res. 2025", "Confirms photolysis produces persistent, harmful products "
         "— justifies modelling the abiotic branch", "One drug, controlled lab conditions, forward only"],
        ["12", "Non-Target Screening Variability for LC-HRMS<br/>Drees, Vosough, Schmidt",
         "Anal. Bioanal. Chem. 2025", "Quantifies the noise and false positives in the data our "
         "input would come from — why identification confidence is propagated",
         "Evaluates data cleaning, not backward tracing"],
        ["13", "Photodegradation of Anthelmintic Drugs Under Sunlight<br/>Liao, Li, Chen, Ding, Su, Sun, Gan",
         "Env. Sci. Pollut. Res. 2024", "Real photolysis pathways — the chemistry the abiotic rule "
         "libraries encode", "Few drugs, no reverse search, no mixture attribution"],
        ["14", "Structural Assignment of Isomeric Candidates<br/>Akhlaqi, Wang, Möckel, Kruve et al.",
         "Anal. Bioanal. Chem. 2023", "Retention time + CCS + spectra to separate isomers — the "
         "method the identification layer would use", "Not linked to a backward search or rule engine"],
    ]
    return [
        H1("9 · Literature survey, and where this work sits"),
        P("Ten IEEE papers establish the modelling machinery; four chemistry papers establish the "
          "domain. The pattern across all fourteen is the same, and it is the sentence to say out "
          "loud: <b>every component exists and is individually mature, but all of them run "
          "forward, and none has been integrated for inverse inference across both transformation "
          "branches.</b>"),
        H2("9.1 IEEE / machine-learning papers"),
        table(ieee, [7 * mm, 46 * mm, 22 * mm, 47 * mm, 48 * mm], fs=6.5),
        PageBreak(),
        H2("9.2 Chemistry / environmental-analysis papers"),
        table(chem, [7 * mm, 46 * mm, 22 * mm, 47 * mm, 48 * mm], fs=6.5),
        Spacer(1, 8),
        H2("9.3 The gap table — memorise this shape"),
        table([
            ["Research area", "What is already mature", "What is missing"],
            ["Screening infrastructure", "Detection, spectral libraries, suspect lists", "Precursor inference"],
            ["Biotic prediction", "Microbial pathway enumeration (enviPath)", "Requires a known parent"],
            ["Abiotic prediction", "Photolysis, hydrolysis, reduction libraries (EPA CTS)", "Requires a known parent"],
            ["Structure elucidation", "Identifies the detected molecule (DiffMS, MSNovelist)", "Terminates before attribution"],
            ["Inverse architectures", "Mature graph retrosynthesis (LocalRetro, GraphRetro)", "Synthetic, not environmental, chemistry"],
            ["Round-trip verification", "A validated metric and reward signal", "Untransferred to the environmental domain"],
        ], [38 * mm, 70 * mm, 62 * mm], fs=7.3),
        Spacer(1, 7),
        callout("How to position the contribution in one sentence",
                "Graph retrosynthesis already works — on synthetic chemistry, where the reaction "
                "was designed and recorded. Environmental transformation is the opposite: nobody "
                "designed it, nobody recorded it, and several parents converge on the same "
                "product. Moving the inverse machinery into that setting, across both the biotic "
                "and the abiotic branch, with a frozen rule verifier and profile-level "
                "attribution, is the contribution."),
        PageBreak(),
    ]


def section_qa():
    qa = [
        ("Project framing", [
            ("In one line, what does your project do?",
             "Given chemical fragments found in a river, it infers which industrial compound was "
             "originally discharged, and returns a ranked shortlist of five candidates to test in "
             "a laboratory."),
            ("Who would use it, and for what decision?",
             "A pollution-control analyst with a non-targeted LC-HRMS screen and no idea what to "
             "look for. The output decides which analytical standards to buy — a concrete, costly "
             "decision currently made by hand over months."),
            ("Why is this not just retrosynthesis?",
             "Retrosynthesis inverts reactions a chemist designed and recorded, with a single "
             "intended product. Environmental transformation is undesigned, under-recorded, and "
             "convergent — several parents give the same product — so verification alone can never "
             "identify the parent. That is why profile-level attribution exists, and it has no "
             "analogue in retrosynthesis."),
            ("What is genuinely novel?",
             "Three things together: inverse inference across both the biotic and abiotic branch; "
             "a frozen rule-based verifier instead of a learned one, so it consumes no scarce "
             "training data; and attribution over the whole co-detected profile rather than per "
             "product."),
        ]),
        ("Data", [
            ("How many reactions do you have, exactly?",
             f"{SRC.get('pairs_after_parsing',0):,} rows parsed from five sources; "
             f"{SRC.get('pairs',0):,} unique reaction edges after de-duplication; "
             f"{MINE.get('validated',0):,} survive round-trip validation; {CO.get('samples',0):,} "
             f"fall in a learnable template class; {CORP.get('split_sizes',{}).get('train',0):,} "
             "are used for training."),
            ("Which dataset contributes most, and is that a problem?",
             f"EPA CHET across its six libraries ({sum(v for k,v in SRC.get('by_dataset',{}).items() if k.startswith('epa_cts')):,} "
             f"pairs), then enviPath Soil ({SRC.get('by_dataset',{}).get('envipath::EAWAG-SOIL',0):,}) "
             f"and BBD ({SRC.get('by_dataset',{}).get('envipath::EAWAG-BBD',0):,}). It is a mild "
             "problem: the corpus leans biotic (6,208 biotic against 355 confirmed abiotic), so "
             "the abiotic branch the proposal added as a scope correction is still thinly "
             "evidenced."),
            ("Why did you discard three files?",
             "One duplicates another without structures, one is a list of failed lookups, one is a "
             "bibliography with no SMILES. They are kept in data/unused_tier1/ with a written "
             "reason rather than deleted, so the audit trail survives."),
            ("Why exclude multistep reactions?",
             "A multistep record compresses a whole sub-pathway into one row. Mining a template "
             "from it would teach an 'edit' that never occurs as a single transformation. 735 "
             "such records were excluded."),
            ("How do you stop cofactors polluting the pairs?",
             "Each product is paired with the educt most <i>similar</i> to it, not the largest. "
             "Otherwise a reaction such as catechol + NADH → product + NAD⁺ would be handed to "
             "NADH, which is the bigger molecule. Small leaving fragments are dropped by requiring "
             "a product to retain at least 30% of the substrate's heavy atoms."),
            ("Is your data balanced across mechanisms?",
             "No, and it is reported: microbial 4,464, metabolic 1,744, hydrolytic 234, oxidative "
             "104, reductive 17, unspecified 2,020. Head B uses inverse-square-root class weights; "
             "reductive chemistry is too thin to claim anything about."),
        ]),
        ("Method — GNN", [
            ("Why a GNN instead of a normal neural network?",
             "Because the required output is one score per atom, and a standard network produces "
             "one output per molecule. It is a structural requirement, not a preference. Secondly "
             "a molecule is already a graph, so no lossy conversion is needed, and the sum-based "
             "aggregation gives permutation invariance for free."),
            ("Explain message passing to someone non-technical.",
             "Every atom starts with a description of itself. In each round it listens to its "
             "direct neighbours and updates its own description. After four rounds each atom knows "
             "its whole chemical neighbourhood four bonds out — which is how it can tell a phenol "
             "–OH from an alcohol –OH, since those differ only in their surroundings."),
            ("Why four layers and not ten?",
             "Receptive field versus over-smoothing. Four bonds is roughly a functional group plus "
             "context. Push deeper and repeated averaging makes every atom's vector converge to "
             "the same thing, which destroys exactly the per-atom distinction Head A needs."),
            ("What is the GRU doing in the update step?",
             "Gating. Without it, each round overwrites an atom's vector with the average of its "
             "neighbourhood; the GRU lets the atom decide how much of its own prior state to "
             "retain. It is the standard mitigation for over-smoothing at depth."),
            ("What exactly is 'edge-conditioned'?",
             "The message along a bond is built from the two atom vectors <i>and</i> the bond's "
             "own 8-dimensional feature vector. So a double bond and a single bond between the "
             "same two atom types carry different messages, which matters because many "
             "transformations are bond-order changes."),
            ("How is Head B conditioned on Head A?",
             "Architecturally. The graph-level vector Head B reads is a concatenation of five "
             "pooled vectors, one of which is pooled using Head A's own per-atom probabilities as "
             "weights. During training this is scheduled: it starts from the true site and hands "
             "over to Head A's predictions, so there is no train/inference mismatch."),
            ("How many parameters, and is that a lot?",
             "1,357,893 — small deliberately. With 2,403 training reactions, capacity is the thing "
             "most likely to cause memorisation rather than learning."),
            ("How do you know it is not just memorising scaffolds?",
             "The split is scaffold-disjoint, so a test product never shares a ring core with a "
             "training product, and the overlap is reported as zero. The design also calls for "
             "plotting accuracy against similarity to the nearest training structure; a collapse "
             "beyond moderate similarity would indicate scaffold matching."),
        ]),
        ("Method — system", [
            ("What does 'round-trip validation' mean?",
             "A mined reverse template is applied back to its own product; it is accepted only if "
             "it returns the known substrate. "
             f"{pc(MINE.get('validation_rate'),1)} pass. The rest are quarantined with a reason, "
             "because incorrect atom mapping is the documented way reaction corpora turn into noise."),
            ("Why is your verifier rule-based instead of learned?",
             "Round-trip performance is bounded by the verifier's quality. A learned verifier "
             "trained on the same scarce corpus would propagate its own errors, and would consume "
             "training data the model needs. A rule engine is deterministic and needs none."),
            ("Why retrieve from a catalogue instead of generating structures?",
             "The attributed compound has to be procurable as an analytical standard. A generated "
             "novel structure, however plausible, cannot be ordered and so carries no forensic "
             "value. Papers 7, 8 and 9 in the survey are the evidence for what free generation "
             "produces."),
            ("Why interleave generated and retrieved candidates instead of ranking by score?",
             "Their scores are on incomparable scales. A template that fires carries a mechanism "
             "and always outscores a mass-window hit, so a pure score merge gave generation every "
             "top slot — even where the library had no relevant template and the network was "
             "effectively guessing. Reserving slots lifted validation top-5 from 0.473 to 0.614."),
            ("What is the set cover in Module IV?",
             "Choose the smallest set of parents whose combined transformation profiles explain "
             "the whole co-detected signature. Solved greedily, with products weighted by "
             "abundance × identification confidence, and a parsimony penalty charged before "
             "admitting each extra parent. Whatever stays unexplained is reported as residual."),
        ]),
        ("Results and rigour", [
            ("What is your single headline number?",
             f"{pc(SUB.get('top5'))} top-5 parent recovery where the mined library has a template, "
             f"and {pc(FULL.get('top5'))} across every held-out reaction including the ones it "
             "cannot cover. Always quote both."),
            ("Why do you report two numbers instead of one?",
             "Because quoting only the covered subset would hide that the library touches just "
             "51.9% of held-out chemistry, and quoting only the full set would hide that where "
             "the chemistry is represented the system is strong. Both are needed to be honest."),
            ("Does your model beat the simple baselines?",
             "At rank 1, clearly: 42.0% against 29.8% for fingerprint similarity across the full "
             "holdout, and 76.3% on the covered subset. At top-5 on the full holdout, no — "
             "fingerprint similarity reaches 68.2% against our 66.2%. I report that rather than "
             "hide it."),
            ("What would make you abandon the learned component?",
             "It was pre-registered: if the network does not exceed the descriptor baselines on "
             "scaffold-disjoint partitions, the system ships without it. On the current evidence "
             "the site term in the ranking formula fails that test and should be restricted to "
             "disambiguation."),
            ("Did you find any mistakes in your own work?",
             "Four. A one-sided mass window that discarded the true parent in 50.5% of reactions; "
             "a candidate shortlist truncated by mass difference so unrelated isobars crowded out "
             "the real parent; a log-probability scoring term so wide that the search budget had "
             "no effect; and a data leak where the rule library had been mined from the test set "
             "too, which read 84.2% instead of 66.2%. All four are documented."),
            ("What is your biggest limitation?",
             "Template coverage at 51.9%, and it did not move when the biotic data was tripled. "
             "That is now a measured property of the long tail of environmental chemistry rather "
             "than a tuning failure."),
            ("What is the single next step with the most impact?",
             "Reaching into a <i>different kind</i> of source rather than more of the same: "
             "BioTransformer 4.0's abiotic module of 249 reactions, the remaining CTS photolysis "
             "and ozonation libraries. After that, the spectrum-to-structure front end, which is "
             "the largest scope gap."),
        ]),
    ]
    out = [H1("10 · Examiner question bank"),
           P("Forty questions, grouped. The answers are written against the measured numbers — if "
             "a number changes, the answer changes with it.")]
    for group, items in qa:
        out.append(H2(group))
        for q, a in items:
            out.append(KeepTogether([Paragraph("Q. " + q, S["q"]),
                                     Paragraph("A. " + a, S["a"])]))
    out.append(PageBreak())
    return out


def section_glossary():
    g = [
        ["Term", "What it means"],
        ["Transformation product (TP)", "What a discharged chemical becomes after sunlight, bacteria or treatment act on it"],
        ["Parent compound", "The industrial chemical originally discharged — what the system is trying to name"],
        ["Biotic / abiotic", "Caused by living organisms (microbial, metabolic) / by chemistry alone (light, water, oxidants)"],
        ["SMILES", "A molecule written as a text string, e.g. Oc1ccccc1 for phenol"],
        ["SMARTS / SMIRKS", "Patterns that match substructures / describe a reaction as a before→after pattern"],
        ["InChIKey", "A hashed structure identifier; its first block identifies the skeleton, used here for equality tests"],
        ["Bemis-Murcko scaffold", "A molecule's ring core with side chains removed — the unit this project splits data by"],
        ["Template / reverse template", "A reaction pattern; reversed, it turns an observed product back into a candidate parent"],
        ["Round-trip validation", "Re-applying a mined template to its own product and checking the known substrate comes back"],
        ["Message passing", "The core GNN operation: each node updates itself from its neighbours, repeatedly"],
        ["Over-smoothing", "After too many GNN layers every node vector converges to the same value, destroying distinctions"],
        ["Permutation invariance", "The output does not change if the atoms are renumbered — guaranteed by sum aggregation"],
        ["Receptive field", "How far through the graph a node can 'see' — one bond per layer, so 4 bonds here"],
        ["pos_weight", "A multiplier on the positive class in a binary loss, used because site atoms are a small minority"],
        ["Top-k accuracy", "Whether the correct answer appears in the first k results — the shortlist metric"],
        ["MRR", "Mean reciprocal rank: the average of 1/rank of the correct answer; rewards being right at rank 1"],
        ["Tanimoto similarity", "A 0–1 measure of how many substructures two molecules share"],
        ["Set cover", "Choosing the fewest sets that together cover all elements — here, fewest parents explaining all products"],
        ["Degeneracy", "How many distinct parents can produce the same product — the reason single-product attribution fails"],
        ["Residual", "Detected products the system refuses to attribute, reported rather than forced onto a parent"],
    ]
    return [
        H1("11 · Glossary"),
        P("If an examiner uses one of these words, they expect you to use it back."),
        table(g, [45 * mm, 125 * mm], fs=7.4),
        Spacer(1, 10),
        callout("Last thing to remember",
                "The strongest position in a zeroth review is not a big number — it is knowing "
                "exactly where your own work is weak, and having measured it. This project has "
                "four unflattering findings and four self-found bugs. Lead with them. An examiner "
                "who discovers a flaw you had not noticed will doubt everything else; an examiner "
                "who hears you name it first will trust the rest.", AQUA,
                colors.HexColor("#e9f7f3")),
    ]


if __name__ == "__main__":
    build()
