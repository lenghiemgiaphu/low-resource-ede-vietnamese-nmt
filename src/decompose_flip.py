"""Đổi từ chia ngẫu nhiên sang chia sạch thì khoảng cách TM - bảng từ thay đổi. Bao nhiêu do rò rỉ, bao nhiêu
do tập test chứa loại câu khác?

Với mỗi seed, ba điều kiện có CÙNG cỡ train:
  1. test ngẫu nhiên R, train ngẫu nhiên (có rò rỉ);
  2. vẫn test R, train bỏ hết láng giềng của R (không rò rỉ);
  3. test sạch C của leakage.clean_split, train không rò rỉ.
     g1 - g3  =  (g1 - g2)  +  (g2 - g3),     g = điểm trung bình TM - điểm trung bình bảng từ
     tổng        do rò rỉ      do loại câu
R và C có cùng tỉ lệ các tầng nguồn gốc nhưng khác ở chỗ C chỉ lấy câu thuộc cụm nhỏ. Bước 1->2 bỏ cả những
câu train chỉ hơi giống, nên "do rò rỉ" phụ thuộc ngưỡng tau. Các seed dùng chung một kho, không độc lập.

  python src/decompose_flip.py            # vài phút, CPU -> results/decompose_flip.json
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leakage as lk  # noqa: E402
import stats  # noqa: E402
from leak_experiment import COLS, SYS, _init, _score  # noqa: E402


def three_conditions(H, strata, eligible, seed, n_test=1000):
    """[(test, train)] cho ba điều kiện; mọi train cùng cỡ."""
    label, _ = lk.clean_split(H, strata, eligible, n_test, 0, seed=seed)
    clean_test, clean_rest = np.flatnonzero(label == "test"), np.flatnonzero(label == "train")
    rng, el = np.random.default_rng(seed), np.flatnonzero(eligible)
    rand_test = np.concatenate([rng.choice(el[strata[el] == k], (strata[clean_test] == k).sum(), replace=False)
                                for k in np.unique(strata[clean_test])])
    rest = np.setdiff1d(np.arange(H.shape[0]), rand_test)
    no_leak = np.setdiff1d(rest, H[rand_test].indices)
    n = min(len(no_leak), len(clean_rest))
    return [(t, rng.choice(p, n, replace=False)) for t, p in
            ((rand_test, rest), (rand_test, no_leak), (clean_test, clean_rest))]


def main():
    from audit_corpus import TAU_MAIN, load_nirvlab
    from strata import assign_strata
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/external")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--tau", type=float, default=TAU_MAIN)
    ap.add_argument("--out", default="results/decompose_flip.json")
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    a = ap.parse_args()
    df = load_nirvlab(a.data_dir)
    strata = np.asarray(assign_strata(df.text_ede, df.text_vi))
    eligible = (df.text_ede.str.split().str.len() >= a.min_words).to_numpy()
    H = lk.threshold(lk.similarity_graph(df.text_ede.tolist(), df.text_vi.tolist(), a.tau), a.tau)
    _, comp = connected_components(H, directed=False)
    cond = {sd: three_conditions(H, strata, eligible, sd) for sd in a.seeds}
    jobs = [((sd, i), d, s, tr, te) for sd, c in cond.items() for i, (te, tr) in enumerate(c) for d in COLS for s in SYS]
    jobs.sort(key=lambda j: j[2] != "lexical")
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(df.text_ede.tolist(), df.text_vi.tolist())) as ex:
        res = {(k, d, s): x for k, d, s, x in ex.map(_score, jobs)}
    out = {"tau": a.tau, "metric": "sentence chrF++ (0-100)", "seeds": a.seeds,
           "n_train": {sd: len(c[0][1]) for sd, c in cond.items()}, "directions": {}}
    for d in COLS:
        rows = []
        for sd in a.seeds:
            diff = [res[((sd, i), d, "tm")] - res[((sd, i), d, "lexical")] for i in range(3)]
            g = [float(x.mean()) for x in diff]
            te = cond[sd][0][0]
            rows.append({"seed": sd, "gap": g, "leakage_part": g[0] - g[1], "composition_part": g[1] - g[2],
                         "gap_tests": [stats.paired_test(x, 0 * x, comp[cond[sd][i][0]]) for i, x in enumerate(diff)],
                         "leakage_test": stats.paired_test(diff[0], diff[1], comp[te]),
                         "scores": {s: [float(res[((sd, i), d, s)].mean()) for i in range(3)] for s in SYS}})
        mean = {k: float(np.mean([r[k] for r in rows])) for k in ("leakage_part", "composition_part")}
        out["directions"][d] = {"per_seed": rows, "mean_gap": np.mean([r["gap"] for r in rows], 0).tolist(), **mean}
        print(f"{d}: g1, g2, g3 = {np.round(out['directions'][d]['mean_gap'], 1).tolist()}  "
              f"do rò rỉ {mean['leakage_part']:+.1f}, do loại câu {mean['composition_part']:+.1f}")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
