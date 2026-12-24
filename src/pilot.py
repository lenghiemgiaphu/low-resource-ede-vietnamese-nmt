"""Thí nghiệm THĂM DÒ (pilot): rò rỉ có làm phồng điểm của NLLB đã tinh chỉnh không?

Thiết kế bắt chéo. Chia ngẫu nhiên các câu test thành hai nửa h = A, B rồi huấn luyện hai mô hình:
    mô hình A: train có một câu gần trùng cho mỗi câu test của nửa A, nửa B thì không;
    mô hình B: ngược lại.
Hai train cùng cỡ, chung phần lõi. Với mỗi câu test i:  d_i = điểm khi bị rò rỉ - điểm khi sạch.
Hiệu ứng = trung bình của (trung bình d ở nửa A, trung bình d ở nửa B). Nếu một mô hình tình cờ tốt
hơn mô hình kia đều cho mọi câu thì phần chênh đó cộng vào nửa này, trừ ở nửa kia nên triệt tiêu.
Hai nhánh clean/leaky với một seed không tách được phần chênh này.

Giữ lại dữ liệu. Kho chỉ có vài trăm cụm câu dùng làm test được, và mọi seed của leak_experiment.py đều
lấy lại đúng các cụm đó. Vì vậy pilot chỉ dùng một phần (--frac); các cụm còn lại không được chấm bằng
NLLB ở đây, để dành cho lần chạy có tiền đăng ký.

  python src/pilot.py export                 # data/pilot/{A,B}/ và results/pilot/{test,reserved}_ids.csv
  python src/pilot.py run --smoke            # vài phút: bắt lỗi và ước lượng thời gian
  python src/pilot.py run --out DIR          # huấn luyện + chấm; chạy lại sẽ bỏ qua mô hình đã xong
  python src/pilot.py compare --out DIR      # DIR/summary.json (có cả hai mốc TM và bảng từ)
Kết quả là thăm dò: một seed, không dùng để kết luận chính thức.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baselines  # noqa: E402
import leakage as lk  # noqa: E402
import stats  # noqa: E402

HALVES = ("A", "B")
COLS = {"ede2vi": ("text_ede", "text_vi"), "vi2ede": ("text_vi", "text_ede")}
SPLIT_SEED = 2027      # chỉ quyết định cụm nào vào pilot, cụm nào để dành; đừng đổi sau khi đã chạy


def pilot_components(comp, candidates, frac, seed=SPLIT_SEED):
    """Chia các cụm có câu dùng làm test được thành (pilot, để dành)."""
    c = np.unique(comp[candidates])
    c = np.random.default_rng(seed).permutation(c)
    k = int(round(frac * len(c)))
    return np.sort(c[:k]), np.sort(c[k:])


def crossover_design(H, comp, eligible, pilot, seed, n_dev=300):
    """Như leak_experiment.dose_design nhưng chỉ lấy test trong `pilot` và chia test thành hai nửa."""
    from leak_experiment import dose_design
    g = dose_design(H, comp, np.asarray(eligible, bool) & np.isin(comp, pilot), len(pilot), seed, n_dev)
    m = len(g["test"])
    g["half"] = np.array(["B"] * m, dtype=object)
    g["half"][np.random.default_rng(seed + 20_000).permutation(m)[:m // 2]] = "A"
    g["train"] = {h: np.concatenate([g["core"], np.where(g["half"] == h, g["leak"], g["control"])]) for h in HALVES}
    return g


def crossover_effect(score_a, score_b, half, n=5000, seed=13):
    """Hiệu ứng rò rỉ và CI 95% (bootstrap câu trong từng nửa; mỗi câu test thuộc một cụm riêng)."""
    a, b, half = np.asarray(score_a, float), np.asarray(score_b, float), np.asarray(half)
    d = np.where(half == "A", a - b, b - a)
    parts = [d[half == h] for h in HALVES]
    rng = np.random.default_rng(seed)
    boot = np.mean([x[rng.integers(0, len(x), (n, len(x)))].mean(1) for x in parts], axis=0)
    return {"effect": float(np.mean([x.mean() for x in parts])),
            "ci95": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
            "model_offset_A_minus_B": float((parts[0].mean() - parts[1].mean()) / 2),
            "mean_when_leaked": float(np.mean([a[half == "A"].mean(), b[half == "B"].mean()])),
            "mean_when_clean": float(np.mean([b[half == "A"].mean(), a[half == "B"].mean()])), "n": len(d)}


def export(a):
    from audit_corpus import TAU_MAIN, load_nirvlab
    from strata import assign_strata
    df = load_nirvlab(a.data_dir)
    df["stratum"] = assign_strata(df.text_ede, df.text_vi)
    eligible = (df.text_ede.str.split().str.len() >= a.min_words).to_numpy()
    H = lk.threshold(lk.similarity_graph(df.text_ede.tolist(), df.text_vi.tolist(), TAU_MAIN), TAU_MAIN)
    _, comp = connected_components(H, directed=False)
    cand = eligible & (lk.degrees(H) > 0)
    pilot, reserved = pilot_components(comp, cand, a.frac)
    g = crossover_design(H, comp, eligible, pilot, a.seed)
    df["component"] = comp
    cols = ["id", "text_ede", "text_vi", "stratum", "component"]
    for h in HALVES:
        p = os.path.join(a.arms, h)
        os.makedirs(p, exist_ok=True)
        df.iloc[g["train"][h]][cols].to_csv(f"{p}/train.csv", index=False, encoding="utf-8")
        df.iloc[g["dev"]][cols].to_csv(f"{p}/dev.csv", index=False, encoding="utf-8")
        df.iloc[g["test"]][cols].assign(half=g["half"]).to_csv(f"{p}/test.csv", index=False, encoding="utf-8")
    # chỉ có id, không có văn bản: commit được
    os.makedirs("results/pilot", exist_ok=True)
    df.iloc[g["test"]][["id", "stratum", "component"]].assign(half=g["half"]).to_csv(
        "results/pilot/test_ids.csv", index=False, lineterminator="\n")
    df[cand & np.isin(comp, reserved)][["id", "stratum", "component"]].to_csv(
        "results/pilot/reserved_ids.csv", index=False, lineterminator="\n")
    print(f"[ok] {a.arms}: train={len(g['train']['A'])} dev={len(g['dev'])} test={len(g['test'])} "
          f"(A {int((g['half'] == 'A').sum())}, B {int((g['half'] == 'B').sum())}); để dành {len(reserved)} cụm")


def smoke_data(arms, root, n_train=400, n_other=40):
    for h in HALVES:
        os.makedirs(f"{root}/{h}", exist_ok=True)
        for f, n in (("train", n_train), ("dev", n_other), ("test", n_other)):
            pd.read_csv(f"{arms}/{h}/{f}.csv", keep_default_na=False).head(n).to_csv(f"{root}/{h}/{f}.csv", index=False)


def call(*cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True)


def run(a):
    arms, out, epochs = a.arms, a.out, a.epochs
    if a.smoke:
        arms, out, epochs = "data/pilot_smoke", os.path.join(a.work, "smoke_results"), 1
        shutil.rmtree(out, ignore_errors=True)      # luôn chạy lại từ đầu
        smoke_data(a.arms, arms)
    os.makedirs(out, exist_ok=True)
    for h in HALVES[:1] if a.smoke else HALVES:
        done = [os.path.exists(f"{out}/{h}_{d}.metrics.json") for d in COLS]
        if all(done):
            print(f"[bỏ qua] mô hình {h} đã xong")
            continue
        model = os.path.join(a.work, h)              # ổ đĩa tạm của Colab, không phải Drive
        call(f"{HERE}/train.py", "--config", a.config, "--output", model, "--seed", str(a.seed),
             "--set", f"data_dir={arms}/{h}", f"epochs={epochs}", "patience=99", *a.set)
        for f in ("run_meta.json", "log_history.json"):
            shutil.copy(f"{model}/{f}", f"{out}/{h}_{f}")
        for d in COLS:
            call(f"{HERE}/eval_mt.py", "--model", f"{model}/best", "--data", f"{arms}/{h}/test.csv",
                 "--direction", d, "--out", f"{out}/{h}_{d}")
        shutil.rmtree(model)                         # mỗi mô hình khoảng 2,4 GB
    if a.smoke:
        with open(f"{out}/A_log_history.json") as f:
            sec = next(x["train_runtime"] for x in json.load(f) if "train_runtime" in x)
        n, m = (len(pd.read_csv(f"{p}/A/train.csv")) for p in (arms, a.arms))
        print(f"[ok] Chạy thử xong. Ước lượng: {sec * m / n * a.epochs / 3600:.1f} giờ huấn luyện cho MỖI mô hình "
              f"(cần 2), {a.epochs} epoch, chưa tính lúc chấm điểm.")


def read_scores(out, h, d):
    return pd.read_csv(f"{out}/{h}_{d}.predictions.csv", encoding="utf-8-sig", keep_default_na=False)


def compare(a):
    test = pd.read_csv(f"{a.arms}/A/test.csv", keep_default_na=False)
    train = {h: pd.read_csv(f"{a.arms}/{h}/train.csv", keep_default_na=False) for h in HALVES}
    res = {"status": "exploratory", "metric": "sentence chrF++ (0-100)", "systems": {}}
    for d, (s, t) in COLS.items():
        score = {}
        nllb = {h: read_scores(a.out, h, d) for h in HALVES}
        for h in HALVES:
            if nllb[h].id.tolist() != test.id.tolist():
                raise SystemExit(f"{h}_{d}: tập test không khớp {a.arms}; hãy export lại và chạy lại")
        score["nllb"] = [nllb[h].chrf.to_numpy() for h in HALVES]
        for name in ("tm", "lexical"):
            score[name] = [stats.sentence_chrf(baselines.SYSTEMS[name](
                train[h][s].tolist(), train[h][t].tolist(), test[s].tolist()), test[t].tolist()) for h in HALVES]
        res["systems"][d] = {k: crossover_effect(x, y, test.half) for k, (x, y) in score.items()}
    path = f"{a.out}/summary.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    for d, r in res["systems"].items():
        print(f"\n{d}  (chrF++ mức câu)\n{'':9}{'sạch':>7}{'rò rỉ':>8}{'hiệu ứng':>10}   CI 95%")
        for k, v in r.items():
            print(f"{k:9}{v['mean_when_clean']:7.1f}{v['mean_when_leaked']:8.1f}{v['effect']:+10.1f}   "
                  f"[{v['ci95'][0]:+.1f}; {v['ci95'][1]:+.1f}]")
    print("\n[ok]", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["export", "run", "compare"])
    ap.add_argument("--data-dir", default="data/external")
    ap.add_argument("--arms", default="data/pilot")
    ap.add_argument("--out", default="results/pilot")
    ap.add_argument("--work", default="runs/pilot")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--frac", type=float, default=0.5, help="phần cụm dùng cho pilot; còn lại để dành")
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè cấu hình của train.py")
    a = ap.parse_args()
    {"export": export, "run": run, "compare": compare}[a.step](a)


if __name__ == "__main__":
    main()
