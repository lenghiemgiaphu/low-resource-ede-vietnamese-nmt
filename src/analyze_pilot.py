"""Phân tích sâu kết quả pilot NLLB. Viết và chốt TRƯỚC khi mở bất kỳ điểm nào của hai mô hình.

Câu hỏi chính (một con số mỗi chiều dịch): hiệu ứng rò rỉ lên NLLB, chrF++ mức câu, CI 95%, p hiệu chỉnh Holm
cho 2 chiều. Mọi mục khác là phụ, để hiểu kết quả, không dùng để đổi kết luận chính:
  gap        khoảng cách NLLB - TM và NLLB - bảng từ, lúc sạch và lúc rò rỉ (thứ hạng có đổi không?)
  strata     hiệu ứng theo tầng nguồn gốc, và hiệu ứng hiệu chỉnh khi hai nửa lệch tỉ lệ tầng
  side       câu gần trùng giống ở phía đích (thấy trước lời giải) hay chỉ giống ở phía nguồn
  recall     khi bị rò rỉ, bản dịch có nghiêng về lời dịch của câu gần trùng hơn không?
  corpus     BLEU / chrF++ mức kho lúc sạch và lúc rò rỉ
  mde        hiệu ứng nhỏ nhất mà pilot có 80% cơ hội phát hiện (2,8 x sai số chuẩn)

  python src/analyze_pilot.py --out DIR       # DIR có {A,B}_{ede2vi,vi2ede}.predictions.csv
Ra: DIR/analysis.json (chỉ có số, không có văn bản của bên thứ ba).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines  # noqa: E402
import leakage as lk  # noqa: E402
import stats  # noqa: E402
from pilot import COLS, HALVES, check_same_settings, read_scores  # noqa: E402


def halves_mean(x, half, n=5000, seed=13):
    """Trung bình của (trung bình nửa A, trung bình nửa B), CI bootstrap trong từng nửa, p hai phía xấp xỉ chuẩn."""
    from math import erfc, sqrt
    x, half = np.asarray(x, float), np.asarray(half)
    parts = [x[half == h] for h in HALVES]
    if min(map(len, parts)) < 5:
        return {"mean": None, "n": len(x)}
    rng = np.random.default_rng(seed)
    boot = np.mean([p[rng.integers(0, len(p), (n, len(p)))].mean(1) for p in parts], axis=0)
    m, se = float(np.mean([p.mean() for p in parts])), float(boot.std(ddof=1))
    return {"mean": m, "ci95": [float(v) for v in np.quantile(boot, [0.025, 0.975])], "se": se,
            "p": erfc(abs(m) / se / sqrt(2)) if se > 0 else 1.0, "n": len(x)}


def split_cond(a, b, half):
    """(điểm lúc rò rỉ, điểm lúc sạch) của từng câu, từ điểm của mô hình A và B."""
    is_a = np.asarray(half) == "A"
    return np.where(is_a, a, b), np.where(is_a, b, a)


def poststratified(d, half, strata):
    """Hiệu ứng khi mỗi tầng có cùng trọng số ở hai nửa: khử phần chênh mô hình khác nhau theo tầng."""
    tot = w = 0.0
    for k in np.unique(strata):
        p = [d[(strata == k) & (half == h)] for h in HALVES]
        if min(map(len, p)):
            tot, w = tot + (strata == k).sum() * np.mean([q.mean() for q in p]), w + (strata == k).sum()
    return float(tot / w)


def leaked_neighbour(train, test, half):
    """Chỉ số dòng (trong train của mô hình tương ứng) của câu gần trùng, và độ giống từng phía."""
    idx, sim = np.zeros(len(test), int), {c: np.zeros(len(test)) for c in ("text_ede", "text_vi")}
    for h in HALVES:
        rows = np.flatnonzero(half == h)
        S = {}
        for c in sim:
            vocab = {}
            B = lk.shingle_matrix(train[h][c].tolist(), vocab)
            A = lk.shingle_matrix(test[c].iloc[rows].tolist(), vocab)
            S[c] = np.asarray(lk.cross_similarity(A, B, 1e-6).todense())
        idx[rows] = best = np.maximum(S["text_ede"], S["text_vi"]).argmax(1)
        for c in sim:
            sim[c][rows] = S[c][np.arange(len(rows)), best]
    return idx, sim


def analyse(out, arms):
    check_same_settings(out)
    test = pd.read_csv(f"{arms}/A/test.csv", keep_default_na=False)
    train = {h: pd.read_csv(f"{arms}/{h}/train.csv", keep_default_na=False) for h in HALVES}
    half, strata = test.half.to_numpy(), test.stratum.to_numpy()
    idx, sim = leaked_neighbour(train, test, half)
    if min(np.maximum(sim["text_ede"], sim["text_vi"])) < 0.5 - 1e-6:
        raise SystemExit("có câu test không có câu gần trùng trong train của nó: sai dữ liệu")
    res = {}
    for d, (s, t) in COLS.items():
        P = {h: read_scores(out, h, d) for h in HALVES}
        if any(P[h].id.tolist() != test.id.tolist() for h in HALVES):
            raise SystemExit(f"{d}: tập test không khớp")
        ref = P["A"].ref.tolist()
        hyp = split_cond(P["A"].hyp.to_numpy(object), P["B"].hyp.to_numpy(object), half)
        leak, clean = {}, {}
        leak["nllb"], clean["nllb"] = split_cond(P["A"].chrf, P["B"].chrf, half)
        for name in ("tm", "lexical"):
            sc = [stats.sentence_chrf(baselines.SYSTEMS[name](train[h][s].tolist(), train[h][t].tolist(),
                                                              test[s].tolist()), test[t].tolist()) for h in HALVES]
            leak[name], clean[name] = split_cond(*sc, half)
        eff = leak["nllb"] - clean["nllb"]
        near = [train[h][t].iloc[i] for h, i in zip(half, idx)]
        towards = [stats.sentence_chrf(list(x), near) for x in hyp]
        r = {"main": {**halves_mean(eff, half), "leaked": float(halves_mean(leak["nllb"], half)["mean"]),
                      "clean": float(halves_mean(clean["nllb"], half)["mean"])}}
        r["mde80"] = 2.8 * r["main"]["se"]
        r["share_changed"] = float(np.mean([x != y for x, y in zip(*hyp)]))
        r["baseline_effect"] = {n: halves_mean(leak[n] - clean[n], half) for n in ("tm", "lexical")}
        r["gap"] = {n: {"clean": halves_mean(clean["nllb"] - clean[n], half),
                        "leaked": halves_mean(leak["nllb"] - leak[n], half)} for n in ("tm", "lexical")}
        r["strata"] = {k: halves_mean(eff[strata == k], half[strata == k]) for k in np.unique(strata)}
        r["poststratified"] = poststratified(eff, half, strata)
        tgt = sim[t] >= 0.5 - 1e-6
        r["side"] = {"target_similar": halves_mean(eff[tgt], half[tgt]),
                     "source_only": halves_mean(eff[~tgt], half[~tgt])}
        r["recall"] = halves_mean(towards[0] - towards[1], half)
        r["corpus"] = {c: stats.corpus_scores(list(x), ref)[0] for c, x in zip(("leaked", "clean"), hyp)}
        res[d] = r
    for r, p in zip(res.values(), stats.holm([r["main"]["p"] for r in res.values()])):
        r["main"]["p_holm"] = float(p)
    return res


def fmt(r):
    return "quá ít câu" if r["mean"] is None else f"{r['mean']:+.1f} [{r['ci95'][0]:+.1f}; {r['ci95'][1]:+.1f}] (n={r['n']})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/pilot")
    ap.add_argument("--arms", default="data/pilot")
    a = ap.parse_args()
    res = analyse(a.out, a.arms)
    with open(f"{a.out}/analysis.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    for d, r in res.items():
        m = r["main"]
        print(f"\n== {d} ==\nCHÍNH  hiệu ứng rò rỉ lên NLLB {fmt(m)}, p Holm = {m['p_holm']:.4f}; "
              f"sạch {m['clean']:.1f} -> rò rỉ {m['leaked']:.1f}; phát hiện được từ {r['mde80']:.1f} điểm")
        print(f"  đổi bản dịch ở {r['share_changed']:.0%} số câu; hiệu chỉnh theo tầng {r['poststratified']:+.1f}")
        print("  mốc:     ", "; ".join(f"{k} {fmt(v)}" for k, v in r["baseline_effect"].items()))
        for n, g in r["gap"].items():
            print(f"  NLLB - {n}: sạch {fmt(g['clean'])}; rò rỉ {fmt(g['leaked'])}")
        print("  theo tầng:", "; ".join(f"{k} {fmt(v)}" for k, v in r["strata"].items()))
        print("  phía giống:", "; ".join(f"{k} {fmt(v)}" for k, v in r["side"].items()))
        print("  nghiêng về lời dịch của câu gần trùng:", fmt(r["recall"]))
        print("  mức kho:", r["corpus"])


if __name__ == "__main__":
    main()
