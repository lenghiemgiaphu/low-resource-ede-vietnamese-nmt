"""Vẽ results/leak.png từ results/audit_*.json và results/leak_experiment.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"


def load(name):
    with open(f"results/{name}.json", encoding="utf-8") as f:
        return json.load(f)


def main():
    ede, kho, leak = load("audit_nirvlab"), load("audit_vikhomt"), load("leak_experiment")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": AXIS,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.1), layout="constrained")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(length=0)

    a = ax[0]
    for r, c, lab in ((ede, BLUE, "Ê Đê–Việt"), (kho, ORANGE, "K'Ho–Việt")):
        t = [x["tau"] for x in r["contamination"]]
        a.plot(t, [100 * x["expected"] for x in r["contamination"]], color=c, lw=2, label=f"{lab}: công thức")
        a.annotate(lab, (t[-1], 100 * r["contamination"][-1]["expected"]), xytext=(0, 7),
                   textcoords="offset points", ha="right", color=INK)
    a.plot([x["tau"] for x in ede["contamination"]], [100 * x["observed"] for x in ede["contamination"]], "o", ms=8,
           color=BLUE, mec="white", mew=2, label="Ê Đê–Việt: đo trên split công bố")
    a.invert_xaxis()
    a.set(ylim=(0, 48), xlabel="Ngưỡng giống nhau τ (sang phải: nới lỏng)", ylabel="% câu test bị nhiễm")
    a.set_title("Tỉ lệ nhiễm: công thức khớp số đo", loc="left", fontsize=10, fontweight="bold")
    a.legend(frameon=False, fontsize=8, loc="upper left")

    a, s = ax[1], ede["published_split_scores"]["vi2ede"]
    for k, (name, c, lab) in enumerate((("tm", BLUE, "Bộ nhớ dịch"), ("lexical", ORANGE, "Bảng từ (IBM 1)"))):
        for j, part in enumerate(("clean_only", "contaminated_only")):
            m, (lo, hi) = s[name][part]["mean"], s[name][part]["ci95"]
            x = j + (k - 0.5) * 0.34
            a.bar(x, m, 0.32, color=c, label=lab if j == 0 else None)
            a.plot([x, x], [lo, hi], color=INK, lw=1)
            a.text(x, hi + 1, f"{m:.1f}", ha="center", color=INK)
    a.set_xticks([0, 1], [f"câu sạch (n={s['tm']['clean_only']['n']})", f"câu nhiễm (n={s['tm']['contaminated_only']['n']})"])
    a.set(ylim=(0, 64), ylabel="chrF++ mức câu")
    a.set_title("Việt→Ê Đê, split công bố: câu sạch và câu nhiễm", loc="left", fontsize=10, fontweight="bold")
    a.legend(frameon=False, fontsize=8, loc="upper left")

    a, d = ax[2], leak["dose"]["vi2ede"]
    for name, c, lab in (("tm", BLUE, "Bộ nhớ dịch"), ("lexical", ORANGE, "Bảng từ (IBM 1)")):
        y, x = d["mean_chrf++"][name], [100 * v for v in d["doses"]]
        a.plot([0, 100], [y[0], y[-1]], color=c, lw=2)
        a.plot(x, y, "o", ms=8, color=c, mec="white", mew=2)
        a.annotate(lab, (100, y[-1]), xytext=(0, 9 if name == "tm" else -16), textcoords="offset points", ha="right")
    a.set(ylim=(0, 80), xlabel="% câu test có một câu gần trùng trong train", ylabel="chrF++ mức câu")
    a.set_title("Việt→Ê Đê, cùng tập test, đổi liều rò rỉ", loc="left", fontsize=10, fontweight="bold")
    fig.savefig("results/leak.png", dpi=170)
    print("[ok] results/leak.png")


if __name__ == "__main__":
    main()
