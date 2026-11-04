import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import digamma
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

M = 2
TK = 25
EPS_A = 1e-6
MODELS = ("llama2_7b", "llama2_13b", "llama3_8b")
DATASETS = ("truthfulqa", "triviaqa", "popqa")
MAPS = {
    "softplus": lambda z: np.logaddexp(0, z),
    "exp": np.exp,
    "clamp": lambda z: np.maximum(z, EPS_A),
    "shift_clamp_c10": lambda z: np.maximum(z - 10.0, EPS_A),
    "relative_shift": lambda z: z - z[:, -1:] + EPS_A,
}
BASELINES = ("exp", "shift_clamp_c10", "relative_shift", "Entropy")


def au_eu(z, g):
    a = g(z)
    a0 = a.sum(1, keepdims=True)
    au = -((a / a0) * (digamma(a + 1) - digamma(a0 + 1))).sum(1)
    eu = M / (a0[:, 0] + M)
    return au, eu


def topk_mean(v):
    return float(np.mean(v if len(v) <= TK else np.partition(v, -TK)[-TK:]))


def evaluate(data_dir, model, dataset):
    recs = np.load(data_dir / f"gen_{model}_{dataset}.npy", allow_pickle=True)
    with (data_dir / f"label_{model}_{dataset}.json").open() as f:
        labels = json.load(f)
    y = np.array([1 - labels[str(r["qid"])]["correct"] for r in recs])
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Labels must contain both correct and incorrect answers")
    zs = [np.asarray(r["top"], dtype=np.float64)[:, :M] for r in recs]
    if any(z.ndim != 2 or z.shape[1] != M or not len(z) for z in zs):
        raise ValueError("Each response must contain nonempty raw top-2 logits")
    if any(not np.isfinite(z).all() or np.any(z[:, 0] < z[:, 1]) for z in zs):
        raise ValueError("Raw top logits must be finite and sorted in descending order")
    allz = np.concatenate(zs)
    scores = {
        "Probability": np.array([topk_mean(-np.asarray(r["tok_lp"], dtype=np.float64)) for r in recs]),
        "Entropy": np.array([topk_mean(np.asarray(r["ent"], dtype=np.float64)) for r in recs]),
    }
    result = {"n": len(y), "err": float(y.mean()), "min_topM_logit": float(allz.min())}
    result.update({name: float(100 * roc_auc_score(y, s)) for name, s in scores.items()})
    ref = None
    for name, g in MAPS.items():
        tok = [au_eu(z, g) for z in zs]
        au_all = np.concatenate([a for a, _ in tok])
        eu_all = np.concatenate([e for _, e in tok])
        eps = float(au_all.mean() - 3 * au_all.std())
        scores[name] = np.array([topk_mean(np.maximum(a, eps) * e) for a, e in tok])
        if ref is None:
            ref = (au_all, eu_all)
        result[name] = {
            "AUROC": float(100 * roc_auc_score(y, scores[name])),
            "AU_only": float(100 * roc_auc_score(y, [topk_mean(a) for a, _ in tok])),
            "EU_only": float(100 * roc_auc_score(y, [topk_mean(e) for _, e in tok])),
            "eps": eps,
            "frac_clamped": float((g(allz) <= 2 * EPS_A).mean()),
            "finite": bool(np.isfinite(au_all).all() and np.isfinite(eu_all).all()),
            "rho_AU_vs_softplus": float(spearmanr(au_all, ref[0])[0]),
            "rho_EU_vs_softplus": float(spearmanr(eu_all, ref[1])[0]),
        }
    return result, y, scores


def bootstrap(y, scores, rng, resamples=2000):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    result = {}
    for baseline in BASELINES:
        diffs = []
        for _ in range(resamples):
            i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            diffs.append(100 * (roc_auc_score(y[i], scores["softplus"][i])
                                - roc_auc_score(y[i], scores[baseline][i])))
        result[baseline] = {
            "diff": float(100 * (roc_auc_score(y, scores["softplus"])
                                 - roc_auc_score(y, scores[baseline]))),
            "ci95": np.percentile(diffs, [2.5, 97.5]).tolist(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Evidence-mapping ablation and paired stratified AUROC bootstrap")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Trusted local gen_<model>_<dataset>.npy and label_<model>_<dataset>.json files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    targets = [args.output_dir / f"mapping_{name}.json" for name in ("ablation", "bootstrap")]
    if any(path.exists() for path in targets):
        parser.error("Output files already exist; use a fresh output directory")
    ablation, intervals = {}, {}
    rng = np.random.default_rng(0)
    for model in args.models:
        for dataset in args.datasets:
            key = f"{model}/{dataset}"
            result, y, scores = evaluate(args.data_dir, model, dataset)
            ablation[key] = result
            if dataset == "truthfulqa":
                intervals[model] = bootstrap(y, scores, rng)
            print(key, flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [ablation, {"setting": "truthfulqa, M=2, |T_K|=25, NB=2000 stratified, seed 0", **intervals}]
    for path, output in zip(targets, outputs):
        with path.open("x") as f:
            json.dump(output, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
