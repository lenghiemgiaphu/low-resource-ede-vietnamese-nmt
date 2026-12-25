"""Ba điều kiện của decompose_flip.py: cùng cỡ train, cùng tỉ lệ tầng, chỉ điều kiện 1 được phép rò rỉ."""
import numpy as np
from scipy import sparse

import leakage as lk
from decompose_flip import three_conditions


def test_three_conditions():
    n = 1200                                   # 200 cặp gần trùng + 800 câu riêng lẻ, hai tầng
    i = np.arange(0, 400, 2)
    H = sparse.csr_matrix((np.ones(400, np.float32), (np.r_[i, i + 1], np.r_[i + 1, i])), shape=(n, n))
    strata = np.where(np.arange(n) % 4 < 2, "x", "y")
    c = three_conditions(H, strata, np.ones(n, bool), seed=0, n_test=300)
    assert (c[0][0] == c[1][0]).all() and len({len(tr) for _, tr in c}) == 1
    for te, tr in c:
        assert len(set(tr)) == len(tr) and not set(tr) & set(te)
    assert [(strata[te] == "x").sum() for te, _ in c] == [(strata[c[0][0]] == "x").sum()] * 3
    leaked = [lk.observed_contamination(H, np.isin(np.arange(n), tr), te).sum() for te, tr in c]
    assert leaked[0] > 0 and leaked[1] == leaked[2] == 0
