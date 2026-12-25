"""Kiểm tra thiết kế bắt chéo của src/pilot.py (không cần GPU, không cần dữ liệu thật)."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components

import pilot
from resume import SlotStore


def toy_graph(n_pairs=60, n_single=200):
    """n_pairs cụm hai câu, cộng n_single câu đứng riêng."""
    n = 2 * n_pairs + n_single
    i = np.arange(0, 2 * n_pairs, 2)
    H = sparse.csr_matrix((np.ones(2 * n_pairs), (np.r_[i, i + 1], np.r_[i + 1, i])), shape=(n, n))
    return H, connected_components(H, directed=False)[1]


def test_design_leaks_each_test_sentence_in_exactly_one_model():
    H, comp = toy_graph()
    cand = np.diff(H.indptr) > 0
    used, reserved = pilot.pilot_components(comp, cand, 0.5)
    assert len(used) == len(reserved) == 30 and not set(used) & set(reserved)
    g = pilot.crossover_design(H, comp, np.ones(len(comp), bool), used, seed=1, n_dev=10)
    assert set(comp[g["test"]]) == set(used)
    assert abs((g["half"] == "A").sum() - (g["half"] == "B").sum()) <= 1
    assert len(g["train"]["A"]) == len(g["train"]["B"])
    for h, tr in g["train"].items():
        assert len(set(tr)) == len(tr) and not set(tr) & (set(g["test"]) | set(g["dev"]))
        leaked = np.array([bool(set(H[i].indices) & set(tr)) for i in g["test"]])
        assert (leaked == (g["half"] == h)).all()


def test_effect_ignores_uniform_quality_gap_between_models():
    rng = np.random.default_rng(0)
    half = np.array(["A", "B"] * 100)
    base = rng.normal(40, 10, 200)
    a = base + 5 * (half == "A") + 7      # rò rỉ cộng 5; mô hình A tốt hơn đều 7 điểm
    b = base + 5 * (half == "B")
    r = pilot.crossover_effect(a, b, half)
    assert abs(r["effect"] - 5) < 1e-9 and abs(r["model_offset_A_minus_B"] - 7) < 1e-9
    assert r["ci95"][0] <= 5 + 1e-9 and r["ci95"][1] >= 5 - 1e-9
    assert abs(r["mean_when_leaked"] - r["mean_when_clean"] - r["effect"]) < 1e-9


def test_compare_reads_predictions_and_writes_summary(tmp_path, monkeypatch):
    n = 8
    df = pd.DataFrame({"id": [f"r{i}" for i in range(n)], "text_ede": [f"Kâo hriăm hră {i}" for i in range(n)],
                       "text_vi": [f"Tôi học bài {i}" for i in range(n)], "stratum": "other", "component": range(n)})
    for h in pilot.HALVES:
        d = tmp_path / "arms" / h
        d.mkdir(parents=True)
        df.to_csv(d / "train.csv", index=False)
        df.assign(half=["A", "B"] * (n // 2)).to_csv(d / "test.csv", index=False)
        for k in pilot.COLS:
            df[["id"]].assign(chrf=[30.0 + 10 * (x == h) for x in ["A", "B"] * (n // 2)]).to_csv(
                tmp_path / f"{h}_{k}.predictions.csv", index=False, encoding="utf-8-sig")
        (tmp_path / f"{h}_run_meta.json").write_text(json.dumps({"config": {"epochs": 3, "data_dir": h}}))
    monkeypatch.setattr(sys, "argv", ["pilot.py", "compare", "--arms", str(tmp_path / "arms"), "--out", str(tmp_path)])
    pilot.main()
    with open(os.path.join(tmp_path, "summary.json"), encoding="utf-8") as f:
        s = json.load(f)["systems"]
    assert s["ede2vi"]["nllb"]["effect"] == s["vi2ede"]["nllb"]["effect"] == 10
    assert s["ede2vi"]["tm"]["effect"] == 0      # hai train giống nhau nên không có hiệu ứng


def test_compare_refuses_different_settings(tmp_path):
    for h, ep in (("A", 3), ("B", 2)):
        (tmp_path / f"{h}_run_meta.json").write_text(json.dumps({"config": {"epochs": ep, "data_dir": h}}))
    with pytest.raises(SystemExit, match="epochs"):
        pilot.check_same_settings(str(tmp_path))


def test_slots_survive_a_broken_newest_checkpoint(tmp_path):
    def ckpt(step):
        d = tmp_path / f"c{step}"
        d.mkdir()
        (d / "model").write_bytes(b"w" * step)
        return str(d)
    store = SlotStore(str(tmp_path / "s"), "run1")
    assert store.restore(str(tmp_path / "x")) == (None, 0)
    for step in (10, 20, 30):
        store.save(ckpt(step), step)
    path, step = store.restore(str(tmp_path / "x"))
    assert step == 30 and os.path.getsize(os.path.join(path, "model")) == 30
    newest = max(store.slots, key=lambda s: store._meta(s)["step"])
    with open(os.path.join(newest, "model"), "wb") as f:
        f.write(b"w" * 29)                                       # tải lên dở dang
    assert store.restore(str(tmp_path / "y"))[1] == 20
    assert SlotStore(str(tmp_path / "s"), "run2").restore(str(tmp_path / "z")) == (None, 0)   # lần chạy khác
    store.clear()
    assert store.restore(str(tmp_path / "t")) == (None, 0)
