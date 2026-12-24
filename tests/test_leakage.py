"""Kiểm thử phần rò rỉ, thống kê, baseline (không cần GPU, không cần dữ liệu tải về)."""
from itertools import combinations
from math import comb

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components

import baselines
import leakage as lk
import stats
from leak_experiment import dose_design, dose_train
from strata import assign_strata


def random_graph(n, p, seed):
    A = np.triu(np.random.default_rng(seed).random((n, n)) < p, 1)
    return sparse.csr_matrix((A | A.T).astype(np.float32))


def test_prob_clean_equals_binomial_ratio():
    for N, n in ((9, 4), (12, 7)):
        got = lk.prob_clean(np.arange(N), N, n)
        want = [comb(N - 1 - d, n) / comb(N - 1, n) for d in range(N)]
        assert np.allclose(got, want)


def test_expected_contamination_by_exhaustive_enumeration():
    """Liệt kê MỌI cách chọn train và câu test trên đồ thị nhỏ rồi so với công thức."""
    for seed in range(4):
        N, n = 8, 4
        G = random_graph(N, 0.25, seed)
        A = G.toarray() > 0
        hit = tot = 0
        for tr in combinations(range(N), n):
            for i in set(range(N)) - set(tr):
                hit += A[i, list(tr)].any()
                tot += 1
        assert lk.expected_contamination(lk.degrees(G), n) == pytest.approx(hit / tot)


def test_expected_contamination_matches_monte_carlo():
    G = random_graph(400, 0.004, 1)
    mc = lk.monte_carlo_contamination(G, 300, 50, reps=800)
    assert abs(mc.mean() - lk.expected_contamination(lk.degrees(G), 300)) < 4 * mc.std() / np.sqrt(len(mc))


def test_similarity_graph_matches_brute_force():
    ede = ["Kâo hriăm hră", "Kâo hriăm hră hŏng ñu", "Ñu nao kơ đang", "Kâo hriăm hră", "ƀuôn sang"]
    vi = ["Tôi học bài", "Tôi học bài với nó", "Nó đi rẫy", "Tôi đi học", "Nó đi lên rẫy"]
    G = lk.similarity_graph(ede, vi, 0.3).toarray()

    def jac(a, b):
        a, b = lk.shingles(a), lk.shingles(b)
        return len(a & b) / len(a | b)
    for i in range(5):
        for j in range(5):
            s = max(jac(ede[i], ede[j]), jac(vi[i], vi[j])) if i != j else 0
            assert G[i, j] == pytest.approx(s if s >= 0.3 else 0, abs=1e-5)


def test_clean_split_has_no_cross_edges_and_respects_quota():
    G = random_graph(600, 0.002, 3)
    strata = np.array(["a", "b", "b"] * 200)
    ok = np.arange(600) % 5 != 0
    label, comp = lk.clean_split(G, strata, ok, n_test=60, n_dev=30, seed=0)
    r, c = G.nonzero()
    assert (label[r] == label[c]).all()
    assert (label == "test").sum() <= 60 and (label == "test").sum() >= 55
    assert ok[label != "train"].all()
    assert (label == lk.clean_split(G, strata, ok, 60, 30, seed=0)[0]).all()


def test_dose_design_isolates_the_leak():
    H = random_graph(500, 0.003, 5)
    _, comp = connected_components(H, directed=False)
    g = dose_design(H, comp, np.ones(500, bool), 40, seed=2, n_dev=20)
    t = g["test"]
    assert len(set(comp[t])) == len(t)
    sizes = set()
    for c in (0.0, 0.5, 1.0):
        tr, leaked = dose_train(g, c, seed=2)
        mask = np.zeros(500, bool)
        mask[tr] = True
        assert not mask[t].any() and not mask[g["dev"]].any() and len(set(tr)) == len(tr)
        assert (lk.observed_contamination(H, mask, t) == leaked).all()   # đúng câu được chọn, không câu nào khác
        sizes.add(len(tr))
    assert len(sizes) == 1


def test_ibm1_recovers_a_toy_dictionary():
    lex = {"kâo": "tôi", "ñu": "nó", "nao": "đi", "ƀơ̆ng": "ăn", "hma": "rẫy", "êsei": "cơm"}
    rng = np.random.default_rng(0)
    src = [list(rng.choice(list(lex), 3, replace=False)) for _ in range(200)]
    table = baselines.ibm1([" ".join(s) for s in src], [" ".join(lex[w] for w in s) for s in src])
    assert {w: table[w] for w in lex} == lex
    assert baselines.lexical_baseline(None, None, ["Kâo nao hma."], table) == ["Tôi đi rẫy."]


def test_tm_copies_the_nearest_translation():
    assert baselines.tm_baseline(["Kâo hriăm hră", "Ñu nao hma"], ["Tôi học", "Nó đi rẫy"],
                                 ["Kâo hriăm hră leh"]) == ["Tôi học"]


def test_cluster_bootstrap_widens_interval_for_duplicated_items():
    x = np.random.default_rng(0).normal(50, 10, 40)
    dup, cl = np.repeat(x, 10), np.repeat(np.arange(40), 10)
    a, b = stats.bootstrap_mean(dup), stats.bootstrap_mean(dup, cl)
    assert a["mean"] == pytest.approx(b["mean"])
    assert b["se"] / a["se"] == pytest.approx(np.sqrt(10), rel=0.15)


def test_paired_test_and_holm():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 200)
    assert stats.paired_test(a + 0.5 + rng.normal(0, 0.1, 200), a)["p"] < 0.01
    assert stats.paired_test(a, a)["p"] == 1.0
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_flip_threshold():
    c = stats.flip_threshold(20, 60, 30, 35)
    assert (1 - c) * 20 + c * 60 == pytest.approx((1 - c) * 30 + c * 35)
    assert stats.flip_threshold(30, 60, 20, 35) is None


def test_strata_on_clear_cases():
    ede = ["ƀuôn"] + [f"Awa êkei dôk blei {w}" for w in "ala mnŭ êmô kbao un bê".split()] + ["Yêhôwa lač kơ Môis"]
    vi = ["buôn"] + [f"Bác trai đang mua {w}" for w in "ớt gà bò trâu heo dê".split()] + ["Đức Giê-hô-va phán với Môi-se"]
    assert list(assign_strata(ede, vi)) == ["lexical"] + ["template"] * 6 + ["bible"]
