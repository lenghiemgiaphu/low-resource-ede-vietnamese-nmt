"""Chạy thí nghiệm mã ngôn ngữ đại diện (proxy) với nhiều seed rồi tóm tắt.

  python src/run_ablation.py --config configs/ablation_proxy.yaml
Mỗi (proxy, seed): huấn luyện -> đánh giá trên DEV (hai hướng). Không đụng test.
Bảng tổng hợp: results/ablation_proxy_dev.md (trung bình ± độ lệch chuẩn qua các seed).
"""
import argparse
import json
import os
import statistics as st
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ablation_proxy.yaml")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    py = sys.executable
    table = {}
    for proxy in cfg["proxies"]:
        for seed in cfg["seeds"]:
            name = f"{proxy}_s{seed}"
            out = os.path.join(cfg["output_root"], name)
            if not (a.skip_existing and os.path.isdir(os.path.join(out, "best"))):
                run([py, os.path.join(HERE, "train.py"), "--config", cfg["base_config"],
                     "--proxy", proxy, "--seed", str(seed), "--output", out])
            for d in ("ede2vi", "vi2ede"):
                res = os.path.join("results", f"{name}_dev_{d}")
                run([py, os.path.join(HERE, "eval_mt.py"), "--model", os.path.join(out, "best"),
                     "--data", "data/splits/dev.csv", "--direction", d, "--ede-code", proxy, "--out", res])
                with open(res + ".metrics.json") as f:
                    m = json.load(f)
                table.setdefault((proxy, d), []).append((m["bleu"]["score"], m["chrf++"]["score"]))
    lines = ["| proxy | hướng | BLEU (mean±sd) | chrF++ (mean±sd) | số seed |", "|---|---|---|---|---|"]
    for (proxy, d), v in table.items():
        b, c = [x[0] for x in v], [x[1] for x in v]
        sd = lambda xs: st.pstdev(xs) if len(xs) > 1 else 0.0  # noqa: E731
        lines.append(f"| {proxy} | {d} | {st.mean(b):.2f}±{sd(b):.2f} | {st.mean(c):.2f}±{sd(c):.2f} | {len(v)} |")
    path = "results/ablation_proxy_dev.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("[ok]", path)


if __name__ == "__main__":
    main()
