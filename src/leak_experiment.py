"""Đo ảnh hưởng của rò rỉ lên điểm số và lên THỨ HẠNG của các hệ thống dịch.

Thí nghiệm A (`splits`): nhiều seed, chia ngẫu nhiên so với chia sạch, cùng cỡ train và
    cùng tỉ lệ tầng trong test. Trả lời: thứ hạng có hay đổi không? Hạn chế: hai tập test
    khác nhau nên chênh lệch còn lẫn độ khó của câu.
Thí nghiệm B (`dose`): BẮT CẶP. Cố định tập test T (mỗi thành phần liên thông một câu) và
    phần lõi của train. Với mỗi câu test, train có thêm HOẶC một câu gần trùng của nó
    (bị rò rỉ), HOẶC một câu bất kỳ không giống nó (đối chứng). Liều c = tỉ lệ câu test bị
    rò rỉ. Cỡ train và tập test không đổi nên chênh lệch chỉ do rò rỉ.

    Nếu điểm từng câu chỉ phụ thuộc việc chính nó có bị rò rỉ hay không ("không can thiệp
    chéo") thì điểm trung bình tuyến tính theo c và liều đổi hạng là stats.flip_threshold.
    Các liều 0,25/0,5/0,75 dùng để KIỂM TRA giả định đó, không phải để ước lượng.

Chạy:
  python src/leak_experiment.py                         # cả hai, dùng nhiều tiến trình
  python src/leak_experiment.py --export-arms 1 2 3 --test-from results/pilot/reserved_ids.csv
                                                        # ghi data/arms/ để huấn luyện NLLB trên GPU;
                                                        # chỉ lấy test trong phần pilot.py đã để dành
Ra: results/leak_experiment.json
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines  # noqa: E402
import leakage as lk  # noqa: E402
import stats  # noqa: E402

COLS = {"ede2vi": ("text_ede", "text_vi"), "vi2ede": ("text_vi", "text_ede")}
SYS = ("tm", "lexical")
DOSES = (0.0, 0.25, 0.5, 0.75, 1.0)


def dose_design(H, comp, eligible, n_test, seed, n_dev=0):
    """Chọn (test, láng giềng rò rỉ, câu đối chứng, lõi train, dev). Mọi mảng là chỉ số dòng."""
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(np.asarray(eligible, bool) & (lk.degrees(H) > 0))
    rng.shuffle(cand)
    _, first = np.unique(comp[cand], return_index=True)      # mỗi thành phần một câu
    test = cand[np.sort(first)][:n_test]
    neigh = np.array([rng.choice(H.indices[H.indptr[i]:H.indptr[i + 1]]) for i in test])
    banned = np.zeros(H.shape[0], bool)
    banned[test] = True
    banned[H[test].indices] = True                           # mọi láng giềng của test
    pool = rng.permutation(np.flatnonzero(~banned))
    m = len(test)
    return {"test": test, "leak": neigh, "control": pool[:m], "dev": pool[m:m + n_dev],
            "core": np.sort(pool[m + n_dev:])}


def dose_train(design, dose, seed=0):
    """Train ở liều c: đúng round(c*m) câu test bị rò rỉ, chọn ngẫu nhiên nhưng lồng nhau theo c."""
    m = len(design["test"])
    leaked = np.zeros(m, bool)
    leaked[np.random.default_rng(seed + 10_000).permutation(m)[:int(round(dose * m))]] = True
    extra = np.where(leaked, design["leak"], design["control"])
    return np.concatenate([design["core"], extra]), leaked


_DATA = {}


def _init(ede, vi):
    _DATA["text_ede"], _DATA["text_vi"] = ede, vi


def _score(job):
    key, direction, system, train, test = job
    s, t = (_DATA[c] for c in COLS[direction])
    hyps = baselines.SYSTEMS[system]([s[i] for i in train], [t[i] for i in train], [s[i] for i in test])
    return key, direction, system, stats.sentence_chrf(hyps, [t[i] for i in test])


def run(df, H, comp, eligible, seeds, n_test, workers):
    strata = df.stratum.to_numpy()
    jobs, meta, designs = [], {}, {}
    for sd in seeds:
        label, _ = lk.clean_split(H, strata, eligible, 1000, 0, seed=sd)
        cl_test, cl_train = np.flatnonzero(label == "test"), np.flatnonzero(label == "train")
        rng = np.random.default_rng(sd)
        el = np.flatnonzero(eligible)
        rn_test = np.concatenate([rng.choice(el[strata[el] == k], (strata[cl_test] == k).sum(), replace=False)
                                  for k in np.unique(strata[cl_test])])
        rn_train = rng.choice(np.setdiff1d(np.arange(len(df)), rn_test), len(cl_train), replace=False)
        for arm, tr, te in (("random", rn_train, rn_test), ("clean", cl_train, cl_test)):
            meta[("A", sd, arm)] = te
            jobs += [(("A", sd, arm), d, s, tr, te) for d in COLS for s in SYS]
        g = designs[sd] = dose_design(H, comp, eligible, n_test, sd)
        for c in DOSES:
            tr, _ = dose_train(g, c, sd)
            jobs += [(("B", sd, c), d, s, tr, g["test"]) for d in COLS for s in SYS]
    # việc nặng (IBM Model 1) làm trước để các tiến trình cân tải
    jobs.sort(key=lambda j: j[2] != "lexical")
    res = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(df.text_ede.tolist(), df.text_vi.tolist())) as ex:
        for key, d, s, x in ex.map(_score, jobs):
            res[(key, d, s)] = x

    out = {"splits": {}, "dose": {}}
    for d in COLS:
        rows = []
        for sd in seeds:
            r = {"seed": sd}
            for arm in ("random", "clean"):
                a, b = (res[(("A", sd, arm), d, s)] for s in SYS)
                r[arm] = {"tm": round(a.mean(), 2), "lexical": round(b.mean(), 2),
                          "tm_minus_lexical": stats.paired_test(a, b, comp[meta[("A", sd, arm)]])}
            rows.append(r)
        gap = {arm: np.array([r[arm]["tm_minus_lexical"]["mean"] for r in rows]) for arm in ("random", "clean")}
        out["splits"][d] = {
            "per_seed": rows,
            "summary": {arm: {"tm_minus_lexical_mean": round(float(g.mean()), 2),
                              "sd_over_seeds": round(float(g.std(ddof=1)), 2) if len(g) > 1 else None,
                              "tm_ranked_first": int((g > 0).sum()), "n_seeds": len(g)} for arm, g in gap.items()},
            "rank_flips": int(((gap["random"] > 0) != (gap["clean"] > 0)).sum())}

        # gộp các seed: mỗi quan sát là một (câu test); cụm = thành phần liên thông
        cl = np.concatenate([comp[designs[sd]["test"]] for sd in seeds])
        st = np.concatenate([strata[designs[sd]["test"]] for sd in seeds])
        X = {(s, c): np.concatenate([res[(("B", sd, c), d, s)] for sd in seeds]) for s in SYS for c in DOSES}
        curve = {s: [round(float(X[(s, c)].mean()), 2) for c in DOSES] for s in SYS}
        lin = {s: max(abs(X[(s, c)].mean() - ((1 - c) * X[(s, 0.0)].mean() + c * X[(s, 1.0)].mean())) for c in DOSES)
               for s in SYS}
        cstar = stats.flip_threshold(*(X[k].mean() for k in (("tm", 0.0), ("tm", 1.0), ("lexical", 0.0), ("lexical", 1.0))))
        out["dose"][d] = {
            "doses": DOSES, "n_test_per_seed": [len(designs[sd]["test"]) for sd in seeds],
            "test_strata": {k: int((st == k).sum()) for k in np.unique(st)},
            "mean_chrf++": curve,
            "leak_effect": {s: stats.paired_test(X[(s, 1.0)], X[(s, 0.0)], cl) for s in SYS},
            "leak_effect_by_stratum": {s: {k: round(float((X[(s, 1.0)] - X[(s, 0.0)])[st == k].mean()), 2)
                                           for k in np.unique(st)} for s in SYS},
            "tm_minus_lexical": {str(c): stats.paired_test(X[("tm", c)], X[("lexical", c)], cl) for c in (0.0, 1.0)},
            "max_deviation_from_linear": {s: round(float(v), 2) for s, v in lin.items()},
            "flip_dose": None if cstar is None else round(float(cstar), 3)}
    return out


def export_arms(df, H, comp, eligible, seeds, n_test, root="data/arms"):
    for sd in seeds:
        g = dose_design(H, comp, eligible, n_test, sd, n_dev=300)
        for name, c in (("clean", 0.0), ("leaky", 1.0)):
            p = os.path.join(root, f"s{sd}_{name}")
            os.makedirs(p, exist_ok=True)
            tr, _ = dose_train(g, c, sd)
            for f, idx in (("train", tr), ("dev", g["dev"]), ("test", g["test"])):
                df.iloc[idx][["id", "text_ede", "text_vi", "stratum"]].assign(component=comp[idx]).to_csv(
                    os.path.join(p, f"{f}.csv"), index=False, encoding="utf-8")
            print(f"[ok] {p}: train={len(tr)} dev={len(g['dev'])} test={len(g['test'])}")


def main():
    from audit_corpus import TAU_MAIN, load_nirvlab
    from strata import assign_strata
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/external")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument("--export-arms", type=int, nargs="*")
    ap.add_argument("--test-from", help="CSV có cột id: chỉ những câu này được làm test")
    a = ap.parse_args()
    df = load_nirvlab(a.data_dir)
    df["stratum"] = assign_strata(df.text_ede, df.text_vi)
    eligible = (df.text_ede.str.split().str.len() >= a.min_words).to_numpy()
    if a.test_from:
        import pandas as pd
        eligible = eligible & df.id.isin(pd.read_csv(a.test_from).id).to_numpy()
    H = lk.threshold(lk.similarity_graph(df.text_ede.tolist(), df.text_vi.tolist(), TAU_MAIN), TAU_MAIN)
    _, comp = connected_components(H, directed=False)
    if a.export_arms is not None:
        return export_arms(df, H, comp, eligible, a.export_arms or [1, 2, 3], a.n_test)
    out = {"tau": TAU_MAIN, "seeds": a.seeds, "metric": "sentence chrF++ (0-100)",
           **run(df, H, comp, eligible, a.seeds, a.n_test, a.workers)}
    os.makedirs("results", exist_ok=True)
    with open("results/leak_experiment.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    for d in COLS:
        print(d, json.dumps(out["splits"][d]["summary"]), "đổi hạng:", out["splits"][d]["rank_flips"])
        print("  ", json.dumps({k: v for k, v in out["dose"][d].items() if k != "doses"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
