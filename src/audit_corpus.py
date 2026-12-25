"""Kiểm toán một kho song ngữ: nguồn gốc, trùng lặp, rò rỉ train/test, điểm thổi phồng.

Chạy:
  python src/fetch_nirvlab.py                      # hoặc đặt sẵn 3 file CSV vào data/external/
  python src/audit_corpus.py                       # kho Ê Đê (NIRVLab)
  python src/audit_corpus.py --single data/external/ViKhoMT.csv --src-col kho --tgt-col vi \
         --n-train 8124 --n-test 1000 --name vikhomt   # kho chỉ công bố kích thước split
Ra: results/audit_<name>.json; với kho Ê Đê còn có data/splits_clean/ và mẫu để đọc tay.
Không lưu văn bản gốc của bên thứ ba vào results/ (chỉ có số liệu và id).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines  # noqa: E402
import leakage as lk  # noqa: E402
import stats  # noqa: E402
from strata import assign_strata  # noqa: E402
from utils import dedup_key  # noqa: E402

COLS = {"ede2vi": ("text_ede", "text_vi"), "vi2ede": ("text_vi", "text_ede")}
TAUS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
TAU_MAIN = 0.5  # ngưỡng chặt nhất: "sạch" nghĩa là không câu train nào giống >= 0,5


def load_nirvlab(d):
    fr = []
    for s in ("train", "validation", "test"):
        x = pd.read_csv(os.path.join(d, f"nirvlab_{s}.csv"), keep_default_na=False)
        fr.append(x.assign(split=s))
    return pd.concat(fr, ignore_index=True)


def contamination_table(G, n_train, n_test, is_train=None, test_idx=None, reps=60):
    rows = []
    for tau in TAUS:
        H = lk.threshold(G, tau)
        d = lk.degrees(H)
        mc = lk.monte_carlo_contamination(H, n_train, n_test, reps)
        _, comp = connected_components(H, directed=False)
        r = {"tau": tau, "edges": int(H.nnz // 2), "largest_component": int(np.bincount(comp).max()),
             "expected": round(lk.expected_contamination(d, n_train), 4),
             "monte_carlo_mean": round(float(mc.mean()), 4), "monte_carlo_sd": round(float(mc.std()), 4)}
        if test_idx is not None:
            r["observed"] = round(float(lk.observed_contamination(H, is_train, test_idx).mean()), 4)
        rows.append(r)
    return rows


def contamination_by_side(df, test_idx, train_idx, keep):
    """Tỉ lệ nhiễm theo định nghĩa: giống ở một trong hai phía, từng phía, hoặc CẢ HAI phía với cùng một câu train."""
    S = []
    for c in ("text_ede", "text_vi"):
        M = lk.shingle_matrix(df[c].tolist())
        S.append(lk.cross_similarity(M[test_idx], M[train_idx], min(TAUS)))
    rows = []
    for tau in TAUS:
        e, v = (lk.threshold(x, tau) for x in S)
        hit = {"ede": lk.degrees(e) > 0, "vi": lk.degrees(v) > 0, "both_same_row": lk.degrees(e.multiply(v).tocsr()) > 0}
        hit["either"] = hit["ede"] | hit["vi"]
        rows.append({"tau": tau, "all": {k: round(float(x.mean()), 4) for k, x in hit.items()},
                     "long_enough": {k: round(float(x[keep].mean()), 4) for k, x in hit.items()}})
    return {"n_test": len(test_idx), "n_long_enough": int(keep.sum()), "by_tau": rows}


def _hyps(job):
    direction, system, train, test = job
    s, t = COLS[direction]
    return baselines.SYSTEMS[system](train[s].tolist(), train[t].tolist(), test[s].tolist())


def evaluate_published(train, test, contaminated, clusters, strata, workers):
    """Chấm các mốc trên split công bố, tách câu test sạch / bị nhiễm và từng tầng."""
    jobs = [(d, n, train, test) for d in COLS for n in ("lexical", "tm", "copy")]
    out, per = {d: {} for d in COLS}, {}
    with ProcessPoolExecutor(workers) as ex:
        for (d, name, _, _), hyps in zip(jobs, ex.map(_hyps, jobs)):
            refs = test[COLS[d][1]].tolist()
            x = per[(d, name)] = stats.sentence_chrf(hyps, refs)
            corpus, sig = stats.corpus_scores(hyps, refs)
            out[d][name] = {
                "corpus_bleu": corpus["bleu"], "corpus_chrf++": corpus["chrf++"],
                "sentence_chrf++": stats.bootstrap_mean(x),
                "sentence_chrf++_cluster_ci": stats.bootstrap_mean(x, clusters),
                "clean_only": stats.bootstrap_mean(x[~contaminated], clusters[~contaminated]),
                "contaminated_only": stats.bootstrap_mean(x[contaminated], clusters[contaminated]),
                "by_stratum": {k: float(x[strata == k].mean()) for k in np.unique(strata)}}
            out["signature"] = sig
    parts = {"all": np.ones(len(test), bool), "clean_only": ~contaminated, "contaminated_only": contaminated}
    for d in COLS:
        out[d]["tm_minus_lexical"] = {
            k: stats.paired_test(per[(d, "tm")][m], per[(d, "lexical")][m], clusters[m]) for k, m in parts.items()}
        ps = stats.holm([v["p"] for v in out[d]["tm_minus_lexical"].values()])
        for v, q in zip(out[d]["tm_minus_lexical"].values(), ps):
            v["p_holm"] = float(q)
    return out


def rounded(o, nd=4):
    if isinstance(o, dict):
        return {k: rounded(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rounded(v, nd) for v in o]
    return round(o, nd) if isinstance(o, float) else o


def audit_single(a):
    d = pd.read_csv(a.single, keep_default_na=False, encoding="utf-8-sig")
    src, tgt = d[a.src_col].tolist(), d[a.tgt_col].tolist()
    G = lk.similarity_graph(src, tgt, min(TAUS))
    n = len(d)
    return {"name": a.name, "n_pairs": n, "n_train": a.n_train, "n_test": a.n_test,
            "note": "Split gốc không công bố; đây là giá trị KỲ VỌNG nếu chia ngẫu nhiên theo câu.",
            "contamination": contamination_table(G, a.n_train, a.n_test)}


def audit_nirvlab(a):
    df = load_nirvlab(a.data_dir)
    df["stratum"] = assign_strata(df.text_ede, df.text_vi)
    n_words = df.text_ede.str.split().str.len().to_numpy()
    is_train = (df.split == "train").to_numpy()
    test_idx = np.flatnonzero(df.split == "test")
    G = lk.similarity_graph(df.text_ede.tolist(), df.text_vi.tolist(), min(TAUS))
    H = lk.threshold(G, TAU_MAIN)
    _, comp = connected_components(H, directed=False)
    hit = lk.observed_contamination(H, is_train, test_idx)
    exact = lk.observed_contamination(lk.threshold(G, 1.0), is_train, test_idx)
    test = df.iloc[test_idx]
    st = test.stratum.to_numpy()
    rep = {
        "name": "nirvlab", "n_pairs": len(df), "splits": df.split.value_counts().to_dict(),
        "strata": pd.crosstab(df.stratum, df.split).to_dict(),
        "median_ede_words": float(np.median(n_words)),
        "contamination": contamination_table(G, int(is_train.sum()), len(test_idx), is_train, test_idx),
        "contamination_by_stratum": {k: {"n": int((st == k).sum()), "exact": round(float(exact[st == k].mean()), 3),
                                         "tau_0.5": round(float(hit[st == k].mean()), 3)} for k in np.unique(st)},
    }

    rep["contamination_by_side"] = contamination_by_side(df, test_idx, np.flatnonzero(is_train), n_words[test_idx] >= a.min_words)

    label, comp = lk.clean_split(H, df.stratum.to_numpy(), n_words >= a.min_words, a.n_test, a.n_dev, seed=a.seed)
    cl_test = np.flatnonzero(label == "test")
    rep["clean_split"] = {
        "tau": TAU_MAIN, "seed": a.seed, "min_words": a.min_words,
        "sizes": {k: int((label == k).sum()) for k in ("train", "dev", "test")},
        "test_strata": pd.Series(df.stratum.to_numpy()[cl_test]).value_counts().to_dict(),
        "leaked_test_rows": int(lk.observed_contamination(H, label == "train", cl_test).sum()),
    }
    rep["published_split_scores"] = evaluate_published(df[is_train], test, hit, comp[test_idx], st, a.workers)
    legacy = pd.read_csv("data/aligned/legacy_v0_annotated.csv")
    news = legacy[legacy.source == "scraped_vov4"].text_ede
    known = {dedup_key(x) for x in df.text_ede}
    new = [x for x in news if dedup_key(x) not in known]
    rep["vov4_news_oov"] = {"n_sentences": len(news), "n_not_in_corpus": len(new),
                            "oov_rate_not_in_corpus": lk.oov_rate(df.text_ede[is_train], new),
                            "oov_rate_published_test": lk.oov_rate(df.text_ede[is_train], test.text_ede)}

    out = df.assign(split_clean=label, component=comp)
    os.makedirs(a.split_dir, exist_ok=True)
    for k in ("train", "dev", "test"):
        part = out[label == k]
        part[["id", "text_ede", "text_vi", "stratum", "component"]].to_csv(
            os.path.join(a.split_dir, f"{k}.csv"), index=False, encoding="utf-8")
    # công bố được: chỉ có id, không có văn bản
    out[["id", "stratum", "split_clean", "component"]].to_csv(
        "results/nirvlab_clean_split_ids.csv", index=False, lineterminator="\n")
    sample = out[out.stratum != "lexical"].groupby("stratum").sample(40, random_state=a.seed).sample(frac=1, random_state=a.seed)
    sample.assign(human_label="")[["id", "text_ede", "text_vi", "stratum", "human_label"]].to_csv(
        os.path.join(a.data_dir, "strata_check_120.csv"), index=False, encoding="utf-8-sig")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/external")
    ap.add_argument("--split-dir", default="data/splits_clean")
    ap.add_argument("--single")
    ap.add_argument("--src-col")
    ap.add_argument("--tgt-col")
    ap.add_argument("--n-train", type=int)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--n-dev", type=int, default=500)
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument("--name", default="nirvlab")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    rep = rounded(audit_single(a) if a.single else audit_nirvlab(a))
    path = f"results/audit_{a.name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print("[ok]", path)


if __name__ == "__main__":
    main()
