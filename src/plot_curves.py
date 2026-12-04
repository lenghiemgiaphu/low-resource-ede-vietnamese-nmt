"""Vẽ train loss và eval loss từ log_history.json (cùng thang đo, không nhân/chia gì).

  python src/plot_curves.py --run runs/ind_s1 --out results/ind_s1_loss.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(os.path.join(a.run, "log_history.json")) as f:
        log = json.load(f)
    tr = [(e["epoch"], e["loss"]) for e in log if "loss" in e]
    ev = [(e["epoch"], e["eval_loss"]) for e in log if "eval_loss" in e]
    plt.figure(figsize=(8, 5))
    if tr:
        plt.plot(*zip(*tr), marker="o", label="train loss")
    if ev:
        plt.plot(*zip(*ev), marker="s", label="dev loss")
    plt.xlabel("epoch"); plt.ylabel("cross-entropy loss"); plt.grid(alpha=.4); plt.legend()
    plt.tight_layout(); plt.savefig(a.out, dpi=200)
    print("[ok]", a.out)


if __name__ == "__main__":
    main()
