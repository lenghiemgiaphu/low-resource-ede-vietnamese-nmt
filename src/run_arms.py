"""Huấn luyện NLLB trên hai nhánh "clean"/"leaky" (nhiều seed) rồi so sánh bắt cặp.

  python src/leak_experiment.py --export-arms 1 2 3
  python src/run_arms.py --config configs/leak.yaml --skip-existing
  python src/run_arms.py --config configs/leak.yaml --compare-only
Mỗi seed có tập test riêng, giống hệt nhau giữa hai nhánh; chỉ `train` khác nhau.
Ra: <results_root>/summary.json (hiệu leaky - clean, chrF++ mức câu, CI theo cụm).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stats  # noqa: E402

ARMS, DIRS = ("clean", "leaky"), ("ede2vi", "vi2ede")


def run(*cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True)


def compare(cfg):
    out = {}
    for d in DIRS:
        parts = []
        for seed in cfg["seeds"]:
            c, k = (pd.read_csv(f"{cfg['results_root']}/s{seed}_{arm}_{d}.predictions.csv", encoding="utf-8-sig",
                                keep_default_na=False) for arm in ARMS)
            if c.id.tolist() != k.id.tolist():
                raise SystemExit(f"seed {seed}: hai nhánh không cùng tập test")
            parts.append(c.assign(leaky=k.chrf, seed=seed))
        p = pd.concat(parts)
        by_seed = (p.leaky - p.chrf).groupby(p.seed).mean()
        out[d] = {"clean": float(p.chrf.mean()), "leaky": float(p.leaky.mean()),
                  "leak_effect": stats.paired_test(p.leaky, p.chrf, p.component),
                  "per_seed": {int(s): float(v) for s, v in by_seed.items()},
                  "sd_over_seeds": float(np.std(by_seed, ddof=1)) if len(by_seed) > 1 else None}
    path = f"{cfg['results_root']}/summary.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2), "\n[ok]", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/leak.yaml")
    ap.add_argument("--skip-existing", action="store_true", help="chạy tiếp sau khi Colab bị ngắt")
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not a.compare_only:
        extra = [f"{k}={json.dumps(v)}" for k, v in cfg.get("overrides", {}).items()]
        for seed in cfg["seeds"]:
            for arm in ARMS:
                data, model = f"{cfg['arms_root']}/s{seed}_{arm}", f"{cfg['output_root']}/s{seed}_{arm}"
                if not (a.skip_existing and os.path.exists(f"{model}/run_meta.json")):
                    run(f"{HERE}/train.py", "--config", cfg["base_config"], "--output", model, "--seed", str(seed),
                        "--proxy", cfg["ede_code"], "--set", f"data_dir={data}", *extra)
                for d in DIRS:
                    res = f"{cfg['results_root']}/s{seed}_{arm}_{d}"
                    if not (a.skip_existing and os.path.exists(res + ".metrics.json")):
                        run(f"{HERE}/eval_mt.py", "--model", f"{model}/best", "--data", f"{data}/test.csv",
                            "--direction", d, "--ede-code", cfg["ede_code"], "--out", res)
    compare(cfg)


if __name__ == "__main__":
    main()
