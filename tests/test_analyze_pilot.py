"""Dữ liệu giả với hiệu ứng biết trước: analyze_pilot.py phải tìm lại đúng."""
import json

import numpy as np
import pandas as pd

import analyze_pilot
import stats


def test_recovers_planted_effect(tmp_path):
    rng = np.random.default_rng(0)
    syll = ["kâo", "hriăm", "hră", "adei", "amai", "sang", "čar", "êa", "mnuih", "buôn", "kpă", "druh", "tlâo", "găp"]
    say = lambda k: " ".join(rng.choice(syll, k)) + f" {rng.integers(1e6)}"  # noqa: E731
    n = 40
    half = np.array(["A", "B"] * (n // 2))
    test = pd.DataFrame({"id": [f"t{i}" for i in range(n)], "text_ede": [say(8) for _ in range(n)],
                         "text_vi": [say(8) for _ in range(n)], "stratum": ["x", "x", "y", "y"] * (n // 4),
                         "component": range(n)})
    near = test.assign(id="n" + test.id, text_ede=test.text_ede + " mơ", text_vi=[say(8) for _ in range(n)])
    other = pd.DataFrame({"id": [f"o{i}" for i in range(n)], "text_ede": [f"zzz{i} qqq{i}" for i in range(n)],
                          "text_vi": [f"www{i} xxx{i}" for i in range(n)], "stratum": "x", "component": range(n, 2 * n)})
    for h in "AB":
        d = tmp_path / "arms" / h
        d.mkdir(parents=True)
        pd.concat([near[half == h], other]).to_csv(d / "train.csv", index=False)
        test.assign(half=half).to_csv(d / "test.csv", index=False)
        for k, (_, t) in analyze_pilot.COLS.items():
            # bị rò rỉ: chép đúng lời dịch của câu gần trùng; sạch: một chuỗi vô nghĩa
            hyp = [nb if hh == h else "vvv jjj" for nb, hh in zip(near[t], half)]
            test[["id"]].assign(ref=test[t], hyp=hyp, chrf=stats.sentence_chrf(hyp, test[t].tolist())).to_csv(
                tmp_path / f"{h}_{k}.predictions.csv", index=False, encoding="utf-8-sig")
        (tmp_path / f"{h}_run_meta.json").write_text(json.dumps({"config": {"epochs": 3, "data_dir": h}}))
    r = analyze_pilot.analyse(str(tmp_path), str(tmp_path / "arms"))
    v = r["vi2ede"]                                    # đích là Ê Đê: câu gần trùng giống ở phía đích
    want = stats.sentence_chrf(near.text_ede.tolist(), test.text_ede.tolist()) \
        - stats.sentence_chrf(["vvv jjj"] * n, test.text_ede.tolist())
    assert abs(v["main"]["mean"] - want.mean()) < 1e-3 and v["main"]["p_holm"] < 1e-6 and v["share_changed"] == 1
    assert v["side"]["target_similar"]["n"] == n and r["ede2vi"]["side"]["source_only"]["n"] == n
    assert v["recall"]["mean"] > 90 and abs(v["poststratified"] - want.mean()) < 2


def test_poststratified_removes_stratum_specific_model_gap():
    half, strata = np.array(["A"] * 12 + ["B"] * 12), np.array(["x"] * 9 + ["y"] * 3 + ["x"] * 3 + ["y"] * 9)
    gap = np.where(strata == "x", 6.0, 0.0)            # mô hình A hơn 6 điểm nhưng chỉ ở tầng x
    d = 4 + np.where(half == "A", gap, -gap)
    assert abs(analyze_pilot.poststratified(d, half, strata) - 4) < 1e-9
    assert abs(analyze_pilot.halves_mean(d, half)["mean"] - 4) > 1
