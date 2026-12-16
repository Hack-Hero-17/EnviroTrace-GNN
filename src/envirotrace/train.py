"""Training and evaluation for the Module II inverse inference engine."""

from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from .dataset import Sample
from .featurize import Batch, Graph, collate, mol_to_graph
from .model import InverseInferenceGNN, ModelConfig, MultiTaskLoss, count_parameters


# --------------------------------------------------------------------------- #
# label encoding
# --------------------------------------------------------------------------- #
@dataclass
class LabelMaps:
    rules: List[str]
    mechanisms: List[str]

    @property
    def rule_to_i(self) -> Dict[str, int]:
        return {r: i for i, r in enumerate(self.rules)}

    @property
    def mech_to_i(self) -> Dict[str, int]:
        return {m: i for i, m in enumerate(self.mechanisms)}

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "LabelMaps":
        return LabelMaps(**json.loads(path.read_text(encoding="utf-8")))


#: mechanism label used when a source does not record the transformation route.
#: It is masked out of the mechanism loss and of mechanism accuracy, never
#: trained on as if it were a seventh mechanism.
UNSPECIFIED = "unspecified"
MASK = -100


def build_label_maps(samples: Sequence[Sample]) -> LabelMaps:
    return LabelMaps(
        rules=sorted({s.rule_id for s in samples if s.rule_id}),
        mechanisms=sorted({s.mechanism for s in samples} - {UNSPECIFIED}),
    )


def to_graphs(samples: Sequence[Sample], maps: LabelMaps) -> List[Graph]:
    r2i, m2i = maps.rule_to_i, maps.mech_to_i
    out = []
    for s in samples:
        if s.rule_id not in r2i:
            continue
        mech = m2i.get(s.mechanism, MASK)
        g = mol_to_graph(
            s.product_smiles, s.site_indices, r2i[s.rule_id], mech,
            meta={"parent_smiles": s.parent_smiles, "parent_name": s.parent_name,
                  "source": s.source, "rule_id": s.rule_id, "mechanism": s.mechanism,
                  "sector": getattr(s, "sector", getattr(s, "dataset", "")),
                  "scaffold": s.scaffold},
        )
        if g is not None:
            out.append(g)
    return out


def batches(graphs: Sequence[Graph], batch_size: int,
            shuffle: bool, seed: int = 0) -> List[Batch]:
    idx = list(range(len(graphs)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    return [collate([graphs[i] for i in idx[k:k + batch_size]])
            for k in range(0, len(idx), batch_size)]


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model: InverseInferenceGNN, graphs: Sequence[Graph],
             maps: LabelMaps, device: str = "cpu",
             batch_size: int = 64,
             edit_of: Optional[Dict[str, str]] = None,
             alt_labels: Optional[Dict[str, List[Tuple[set, str]]]] = None) -> Dict:
    """``edit_of`` maps rule_id -> structural-edit class.  When supplied, edit-level
    accuracy is reported alongside exact rule match: rules that encode the same
    graph edit under different mechanisms cannot be told apart from the product
    alone, and the edit is what determines the generated parent.

    ``alt_labels`` maps a product graph to EVERY (site, rule) label the corpus holds
    for it.  Transformation is convergent, so one product can legitimately be the
    last step of several different reactions; scoring against a single arbitrary
    label understates a chemically valid answer.  The ``*_any`` metrics accept any
    of them and are reported alongside - never instead of - strict exact match.
    """
    model.eval()
    edit_top1 = 0
    site_any = rule_any = edit_any = joint_any = 0
    n_ambiguous = 0
    site_hit = site_tp = site_fp = site_fn = 0
    site_scores, site_truth = [], []
    rule_top1 = rule_top3 = mech_ok = joint_ok = 0
    n = 0
    n_mech = 0
    per_mech = defaultdict(lambda: {"n": 0, "rule": 0, "site": 0, "mech": 0})
    per_rule = defaultdict(lambda: {"n": 0, "correct": 0})
    per_source = defaultdict(lambda: {"n": 0, "rule": 0, "site": 0, "mech": 0})
    per_mech_edit = defaultdict(int)
    confusion = defaultdict(int)

    for batch in batches(graphs, batch_size, shuffle=False):
        b = batch.to(device)
        out = model(b)
        site_prob = torch.sigmoid(out["site_logit"]).cpu()
        rule_logit = out["rule_logit"].cpu()
        mech_pred = out["mech_logit"].argmax(-1).cpu()
        bi = b.batch_idx.cpu()
        truth = b.site.cpu()

        top3 = rule_logit.topk(min(3, rule_logit.shape[-1]), dim=-1).indices
        for gi, g in enumerate(batch.graphs):
            mask = bi == gi
            probs, tru = site_prob[mask], truth[mask]
            hit = bool(tru[int(probs.argmax())] > 0.5)
            pred_bin = (probs > 0.5).float()
            site_tp += int(((pred_bin == 1) & (tru == 1)).sum())
            site_fp += int(((pred_bin == 1) & (tru == 0)).sum())
            site_fn += int(((pred_bin == 0) & (tru == 1)).sum())
            site_scores.extend(probs.tolist())
            site_truth.extend(tru.tolist())
            site_hit += int(hit)

            r_true = int(b.rule[gi])
            r_pred = int(top3[gi, 0])
            r1 = r_pred == r_true
            r3 = r_true in top3[gi].tolist()
            mech_labelled = int(b.mech[gi]) >= 0
            m_ok = mech_labelled and int(mech_pred[gi]) == int(b.mech[gi])
            rule_top1 += int(r1)
            rule_top3 += int(r3)
            n_mech += int(mech_labelled)
            mech_ok += int(m_ok)
            joint_ok += int(r1 and hit)
            n += 1

            if alt_labels is not None:
                alts = alt_labels.get(g.smiles) or [(set(
                    i for i, v in enumerate(tru.tolist()) if v > 0.5),
                    maps.rules[r_true])]
                arg = int(probs.argmax())
                pred_name = maps.rules[r_pred]
                n_ambiguous += int(len({a[1] for a in alts}) > 1)
                site_any += int(any(arg in a[0] for a in alts))
                rule_any += int(any(pred_name == a[1] for a in alts))
                if edit_of is not None:
                    edit_any += int(any(edit_of.get(pred_name) == edit_of.get(a[1])
                                        for a in alts))
                joint_any += int(any(arg in a[0] and pred_name == a[1] for a in alts))

            mech_name = g.meta.get("mechanism", "?")
            if edit_of is not None:
                e_ok = (edit_of.get(maps.rules[r_pred], f"?{r_pred}")
                        == edit_of.get(maps.rules[r_true], f"!{r_true}"))
                edit_top1 += int(e_ok)
                per_mech_edit[mech_name] += int(e_ok)
            per_mech[mech_name]["n"] += 1
            per_mech[mech_name]["rule"] += int(r1)
            per_mech[mech_name]["site"] += int(hit)
            per_mech[mech_name]["mech"] += int(m_ok)
            rid = g.meta.get("rule_id", "?")
            per_rule[rid]["n"] += 1
            per_rule[rid]["correct"] += int(r1)
            src = g.meta.get("source", "?")
            per_source[src]["n"] += 1
            per_source[src]["rule"] += int(r1)
            per_source[src]["site"] += int(hit)
            per_source[src]["mech"] += int(m_ok)
            confusion[(maps.rules[r_true], maps.rules[r_pred])] += 1

    n = max(1, n)
    prec = site_tp / max(1, site_tp + site_fp)
    rec = site_tp / max(1, site_tp + site_fn)
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        auc = float(roc_auc_score(site_truth, site_scores))
        ap = float(average_precision_score(site_truth, site_scores))
    except Exception:                                              # noqa: BLE001
        auc = ap = float("nan")

    return {
        "n": n,
        "site_top1_accuracy": site_hit / n,
        "site_precision": prec,
        "site_recall": rec,
        "site_f1": 2 * prec * rec / max(1e-9, prec + rec),
        "site_roc_auc": auc,
        "site_avg_precision": ap,
        "rule_top1_accuracy": rule_top1 / n,
        "rule_top3_accuracy": rule_top3 / n,
        "edit_top1_accuracy": (edit_top1 / n) if edit_of is not None else None,
        "mechanism_accuracy": mech_ok / max(1, n_mech),
        "n_mechanism_labelled": n_mech,
        "joint_site_and_rule_accuracy": joint_ok / n,
        "ambiguity_tolerant": None if alt_labels is None else {
            "site_top1_any": round(site_any / n, 4),
            "rule_top1_any": round(rule_any / n, 4),
            "edit_top1_any": round(edit_any / n, 4),
            "joint_site_and_rule_any": round(joint_any / n, 4),
            "share_of_products_with_several_valid_rules": round(n_ambiguous / n, 4),
        },
        "per_mechanism": {
            k: {"n": v["n"],
                "rule_top1": round(v["rule"] / max(1, v["n"]), 4),
                "edit_top1": round(per_mech_edit[k] / max(1, v["n"]), 4),
                "site_top1": round(v["site"] / max(1, v["n"]), 4),
                "mechanism": (None if k == "unspecified"
                              else round(v["mech"] / max(1, v["n"]), 4))}
            for k, v in sorted(per_mech.items())},
        "per_rule": {
            k: {"n": v["n"], "top1": round(v["correct"] / max(1, v["n"]), 4)}
            for k, v in sorted(per_rule.items())},
        "per_source": {
            k: {"n": v["n"],
                "rule_top1": round(v["rule"] / max(1, v["n"]), 4),
                "site_top1": round(v["site"] / max(1, v["n"]), 4),
                "mechanism": round(v["mech"] / max(1, v["n"]), 4)}
            for k, v in sorted(per_source.items())},
        "confusion_top": sorted(
            ({"true": t, "pred": p, "count": c} for (t, p), c in confusion.items()
             if t != p), key=lambda d: -d["count"])[:15],
    }


# --------------------------------------------------------------------------- #
# baselines (Table 3 of the proposal, measured BEFORE trusting the model)
# --------------------------------------------------------------------------- #
def baseline_metrics(train: Sequence[Sample], test: Sequence[Sample]) -> Dict:
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    from .chem import parse
    from .featurize import GROUP_SMARTS

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(smi):
        m = parse(smi)
        return None if m is None else gen.GetFingerprint(m)

    # B1 majority class
    majority = Counter(s.rule_id for s in train).most_common(1)[0][0]
    maj_mech = Counter(s.mechanism for s in train).most_common(1)[0][0]

    # B2 structural similarity to catalogue: 1-NN on Morgan fingerprints
    train_fps = [(fp(s.product_smiles), s) for s in train]
    train_fps = [(f, s) for f, s in train_fps if f is not None]

    # B3 functional-group lookup table: most frequent rule per group signature
    def signature(smi):
        m = parse(smi)
        if m is None:
            return ()
        from rdkit import Chem as _C
        return tuple(sorted(
            g for g, sm in GROUP_SMARTS.items()
            if (q := _C.MolFromSmarts(sm)) is not None and m.HasSubstructMatch(q)))

    table = defaultdict(Counter)
    for s in train:
        table[signature(s.product_smiles)][s.rule_id] += 1

    res = {"majority_class": {"rule_top1": 0, "mechanism": 0},
           "nn_similarity": {"rule_top1": 0, "mechanism": 0, "site_top1": 0},
           "functional_group_lookup": {"rule_top1": 0}}
    n = 0
    for s in test:
        n += 1
        res["majority_class"]["rule_top1"] += int(s.rule_id == majority)
        res["majority_class"]["mechanism"] += int(s.mechanism == maj_mech)

        f = fp(s.product_smiles)
        if f is not None and train_fps:
            sims = DataStructs.BulkTanimotoSimilarity(f, [x[0] for x in train_fps])
            nb = train_fps[int(np.argmax(sims))][1]
            res["nn_similarity"]["rule_top1"] += int(nb.rule_id == s.rule_id)
            res["nn_similarity"]["mechanism"] += int(nb.mechanism == s.mechanism)
            # transfer the neighbour's site indices positionally (a crude but real
            # structural-similarity baseline for Head A)
            res["nn_similarity"]["site_top1"] += int(
                bool(set(nb.site_indices) & set(s.site_indices)))

        sig = signature(s.product_smiles)
        if table.get(sig):
            res["functional_group_lookup"]["rule_top1"] += int(
                table[sig].most_common(1)[0][0] == s.rule_id)

    n = max(1, n)
    return {k: {kk: round(vv / n, 4) for kk, vv in v.items()} for k, v in res.items()}


# --------------------------------------------------------------------------- #
# training loop
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 32
    lr: float = 1.2e-3
    weight_decay: float = 1e-4
    hidden: int = 128
    layers: int = 3
    dropout: float = 0.15
    w_site: float = 1.0
    w_rule: float = 1.0
    w_mech: float = 0.5
    seed: int = 1337
    patience: int = 20
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def train_model(train_s: Sequence[Sample], valid_s: Sequence[Sample],
                maps: LabelMaps, cfg: TrainConfig,
                outdir: Path, log=print,
                edit_of: Optional[Dict[str, str]] = None
                ) -> Tuple[InverseInferenceGNN, Dict]:
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    gtr = to_graphs(train_s, maps)
    gva = to_graphs(valid_s, maps)
    log(f"[train] graphs: train={len(gtr)} valid={len(gva)}  device={cfg.device}")

    # class weights for the long tail of rule frequencies
    counts = Counter(g.rule for g in gtr)
    w = torch.tensor([1.0 / max(1, counts.get(i, 1)) ** 0.5
                      for i in range(len(maps.rules))], dtype=torch.float32)
    w = w / w.mean()

    pos = sum(float(g.site.sum()) for g in gtr)
    tot = sum(int(g.site.numel()) for g in gtr)
    pos_weight = max(1.0, (tot - pos) / max(1.0, pos))
    log(f"[train] atom-level labels={tot}  positives={int(pos)} "
        f"({pos / max(1, tot):.1%})  pos_weight={pos_weight:.2f}")

    model = InverseInferenceGNN(ModelConfig(
        hidden=cfg.hidden, layers=cfg.layers, dropout=cfg.dropout,
        n_rules=len(maps.rules), n_mechanisms=len(maps.mechanisms))).to(cfg.device)
    log(f"[train] parameters={count_parameters(model):,}")

    crit = MultiTaskLoss(pos_weight, w, cfg.w_site, cfg.w_rule, cfg.w_mech).to(cfg.device)
    opt = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = max(1, (len(gtr) + cfg.batch_size - 1) // cfg.batch_size)
    sched = OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps,
                       pct_start=0.2)

    history, best, best_state, stale = [], -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        agg = Counter()
        nb = 0
        # scheduled sampling: start Head B on the true site, hand it over to Head A's
        # own predictions as training proceeds, so there is no train/inference gap
        tf_prob = max(0.3, 1.0 - epoch / max(1, cfg.epochs * 0.6))
        rng = random.Random(cfg.seed * 7 + epoch)
        for batch in batches(gtr, cfg.batch_size, shuffle=True, seed=cfg.seed + epoch):
            b = batch.to(cfg.device)
            out = model(b, teacher_site=rng.random() < tf_prob)
            loss, parts = crit(out, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                agg[k] += v
            nb += 1
        tr = {k: v / max(1, nb) for k, v in agg.items()}
        va = evaluate(model, gva, maps, cfg.device, edit_of=edit_of)
        edit_acc = va["edit_top1_accuracy"]
        score = (va["site_top1_accuracy"]
                 + (edit_acc if edit_acc is not None else va["rule_top1_accuracy"])
                 + 0.5 * va["mechanism_accuracy"]) / 2.5
        history.append({"epoch": epoch, **{f"train_{k}": round(v, 4) for k, v in tr.items()},
                        "valid_site_top1": round(va["site_top1_accuracy"], 4),
                        "valid_rule_top1": round(va["rule_top1_accuracy"], 4),
                        "valid_rule_top3": round(va["rule_top3_accuracy"], 4),
                        "valid_edit_top1": round(edit_acc, 4) if edit_acc is not None else None,
                        "valid_mech": round(va["mechanism_accuracy"], 4),
                        "valid_score": round(score, 4),
                        "lr": round(sched.get_last_lr()[0], 6)})
        if epoch % 5 == 0 or epoch == 1:
            log(f"  ep{epoch:3d} loss={tr['loss']:.4f} "
                f"(site {tr['site']:.3f} rule {tr['rule']:.3f} mech {tr['mech']:.3f}) "
                f"| val site@1={va['site_top1_accuracy']:.3f} "
                f"rule@1={va['rule_top1_accuracy']:.3f} "
                f"edit@1={edit_acc if edit_acc is None else round(edit_acc, 3)} "
                f"mech={va['mechanism_accuracy']:.3f}")
        if score > best:
            best, stale = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                log(f"  early stop at epoch {epoch} (best score {best:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    outdir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "model_config": asdict(ModelConfig(
                    hidden=cfg.hidden, layers=cfg.layers, dropout=cfg.dropout,
                    n_rules=len(maps.rules), n_mechanisms=len(maps.mechanisms))),
                "train_config": asdict(cfg)},
               outdir / "module2_gnn.pt")
    maps.save(outdir / "label_maps.json")
    (outdir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8")
    log(f"[train] done in {time.time() - t0:.1f}s -> {outdir / 'module2_gnn.pt'}")
    return model, {"history": history, "best_valid_score": best,
                   "parameters": count_parameters(model)}


def load_model(path: Path, device: str = "cpu") -> Tuple[InverseInferenceGNN, LabelMaps]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = InverseInferenceGNN(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    maps = LabelMaps.load(path.parent / "label_maps.json")
    return model, maps
