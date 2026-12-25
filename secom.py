"""How much do the usual evaluation shortcuts overstate a fab yield model?

Rules, written before any model was fitted: PREREG.md.

    python secom.py      # CPU only; writes RESULTS.md and results.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
BLOCKS, TOP = 6, 40
JOBS = 6  # of the CPU's threads, to keep the machine cool


def load() -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Sensors, fail flag and time stamp, oldest first."""
    x = np.loadtxt(HERE / "data" / "secom.data")
    lab = pd.read_csv(HERE / "data" / "secom_labels.data", sep=" ", header=None, names=["y", "t"])
    t = pd.to_datetime(lab.t, format="%d/%m/%Y %H:%M:%S")
    o = np.argsort(t.to_numpy(), kind="stable")
    return x[o], (lab.y.to_numpy() == 1).astype(int)[o], t.iloc[o].reset_index(drop=True)


def model(kind: str, seed: int = 0):
    clf = (LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000) if kind == "LR" else
           RandomForestClassifier(300, class_weight="balanced", random_state=seed, n_jobs=1))
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), clf)


def forward(x, y, order, kind) -> list[dict]:
    """Train on blocks 1..k of ``order``, predict block k+1."""
    x, y = x[order], y[order]
    edge = np.linspace(0, len(y), BLOCKS + 1).astype(int)
    out = []
    for a, b in zip(edge[1:-1], edge[2:]):
        p = model(kind).fit(x[:a], y[:a]).predict_proba(x[a:b])[:, 1]
        top = np.argsort(-p)[: (b - a) // 10]
        out.append({"auroc": roc_auc_score(y[a:b], p), "recall_top10": y[a:b][top].sum() / y[a:b].sum(),
                    "n_train": int(a), "fails": int(y[a:b].sum()), "fail_rate": float(y[a:b].mean())})
    return out


def swap_within_class(y, seed: int) -> np.ndarray:
    """A shuffle that leaves the pass/fail sequence as it was."""
    rng, order = np.random.default_rng(seed), np.arange(len(y))
    for c in (0, 1):
        i = np.flatnonzero(y == c)
        order[i] = rng.permutation(i)
    return order


def mean(rows: list[dict], key: str = "auroc") -> float:
    return float(np.mean([r[key] for r in rows]))


def top_t(x, y) -> np.ndarray:
    """The TOP columns with the largest absolute Welch t between fails and passes."""
    a, b = x[y == 1], x[y == 0]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a constant column has too few samples for a variance
        t = (np.nanmean(a, 0) - np.nanmean(b, 0)) / np.sqrt(
            np.nanvar(a, 0) / (~np.isnan(a)).sum(0) + np.nanvar(b, 0) / (~np.isnan(b)).sum(0))
    return np.argsort(-np.nan_to_num(np.abs(t), nan=-1, posinf=-1))[:TOP]


def selection(x, y, seed: int) -> tuple[float, float]:
    """Mean 5-fold AUROC with features chosen inside each fold, and with features chosen on all data."""
    everything, honest, leaky = top_t(x, y), [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
        for cols, out in ((top_t(x[tr], y[tr]), honest), (everything, leaky)):
            p = model("LR").fit(x[tr][:, cols], y[tr]).predict_proba(x[te][:, cols])[:, 1]
            out.append(roc_auc_score(y[te], p))
    return float(np.mean(honest)), float(np.mean(leaky))


def strict(par, x, y, kind: str, n: int, observed: float) -> dict:
    null = np.array([mean(s) for s in par(delayed(forward)(x, y, swap_within_class(y, s), kind) for s in range(n))])
    return {"strict_auroc": float(null.mean()), "strict_95": np.percentile(null, [2.5, 97.5]).tolist(),
            "strict_p": float((1 + (null <= observed).sum()) / (n + 1))}


def main() -> None:
    x, y, t = load()
    assert x.shape == (1567, 590) and y.sum() == 104, (x.shape, y.sum())
    res, real = {}, np.arange(len(y))
    with Parallel(n_jobs=JOBS, inner_max_num_threads=1) as par:
        for kind, n in (("LR", 500), ("RF", 200)):
            time_order = forward(x, y, real, kind)
            shuffled = par(delayed(forward)(x, y, np.random.default_rng(s).permutation(len(y)), kind) for s in range(n))
            null = np.array([mean(s) for s in shuffled])
            res[kind] = {"time": time_order, "time_auroc": mean(time_order), "shuffled_auroc": float(null.mean()),
                         "shuffled_95": np.percentile(null, [2.5, 97.5]).tolist(),
                         "p": float((1 + (null <= mean(time_order)).sum()) / (n + 1)),
                         **strict(par, x, y, kind, n, mean(time_order)),
                         "time_recall": mean(time_order, "recall_top10"),
                         "shuffled_recall": float(np.mean([mean(s, "recall_top10") for s in shuffled]))}
        pairs = np.array(par(delayed(selection)(x, y, s) for s in range(20)))
    gain = pairs[:, 1] - pairs[:, 0]
    res["selection"] = {"honest": float(pairs[:, 0].mean()), "leaky": float(pairs[:, 1].mean()),
                        "gain": float(gain.mean()), "higher": int((gain > 0).sum())}
    res["first_fail_rate"] = float(y[: len(y) // BLOCKS].mean())
    (HERE / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    report(res, t)


def report(res: dict, t: pd.Series) -> None:
    lr, s = res["LR"], res["selection"]
    ok1, ok2 = lr["p"] < 0.05, s["gain"] >= 0.02 and s["higher"] >= 19
    edge = np.linspace(0, len(t), BLOCKS + 1).astype(int)
    out = ["# 結果", "", "由 `python secom.py` 產生，規則見 [PREREG.md](PREREG.md)。", "",
           "| 主張 | 結果 | 判定 |", "| --- | --- | --- |",
           f"| H1：隨機切分高估了未來表現 | 時序 AUROC {lr['time_auroc']:.3f}，打亂後 {lr['shuffled_auroc']:.3f}，"
           f"p = {lr['p']:.3f} | {'成立' if ok1 else '不成立'} |",
           f"| H2：先選特徵再切分會高估 | {s['honest']:.3f} 變成 {s['leaky']:.3f}（{s['gain']:+.3f}），"
           f"20 次中 {s['higher']} 次較高 | {'成立' if ok2 else '不成立'} |", "",
           "## 時序與打亂的比較", "",
           "| 模型 | 時序 AUROC | 打亂後 AUROC（95% 範圍） | p | 複檢前 10% 抓到的不良：時序 | 打亂後 |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    out += [f"| {n} | {r['time_auroc']:.3f} | {r['shuffled_auroc']:.3f}（{r['shuffled_95'][0]:.3f} 到 {r['shuffled_95'][1]:.3f}） | "
            f"{r['p']:.3f} | {r['time_recall']:.1%} | {r['shuffled_recall']:.1%} |"
            for n, r in (("邏輯迴歸", lr), ("隨機森林", res["RF"]))]
    out += ["", "## 事後檢查：保留每個時點的良／不良，只在同類裡互換產品", "",
            "| 模型 | 時序 AUROC | 互換後 AUROC（95% 範圍） | p |", "| --- | ---: | ---: | ---: |"]
    out += [f"| {n} | {r['time_auroc']:.3f} | {r['strict_auroc']:.3f}（{r['strict_95'][0]:.3f} 到 {r['strict_95'][1]:.3f}） | "
            f"{r['strict_p']:.3f} |" for n, r in (("邏輯迴歸", lr), ("隨機森林", res["RF"]))]
    out += ["", f"訓練起點的第一個區段不良率為 {res['first_fail_rate']:.1%}。", "", "## 逐段", "", "| 測試區段 | 訓練筆數 | 不良數 | 不良率 | 邏輯迴歸 AUROC | 隨機森林 AUROC |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    out += [f"| {t[edge[k + 1]]:%Y-%m-%d} 到 {t[edge[k + 2] - 1]:%Y-%m-%d} | {a['n_train']} | {a['fails']} | {a['fail_rate']:.1%} | "
            f"{a['auroc']:.3f} | {b['auroc']:.3f} |" for k, (a, b) in enumerate(zip(lr["time"], res["RF"]["time"]))]
    (HERE / "RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
