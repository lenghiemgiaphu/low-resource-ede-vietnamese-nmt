"""Thống kê cho đánh giá dịch máy trên tập nhỏ và phụ thuộc.

Điểm câu là chrF++ mức câu (0-100). Trung bình của chúng là một trung bình cộng thật sự
nên phân rã được chính xác theo nhóm (sạch/nhiễm, theo tầng); BLEU/chrF++ mức kho thì không.
"""
import numpy as np


def sentence_chrf(hyps, refs):
    from sacrebleu.metrics import CHRF
    m = CHRF(word_order=2)
    return np.array([m.sentence_score(h, [r]).score for h, r in zip(hyps, refs)])


def corpus_scores(hyps, refs):
    from sacrebleu.metrics import BLEU, CHRF
    b, c = BLEU(), CHRF(word_order=2)
    res = {"bleu": b.corpus_score(hyps, [refs]).score, "chrf++": c.corpus_score(hyps, [refs]).score}
    return res, {"bleu": str(b.get_signature()), "chrf++": str(c.get_signature())}


def bootstrap_mean(x, clusters=None, n=2000, seed=13, alpha=0.05):
    """CI phần trăm vị cho trung bình. `clusters`: lấy mẫu lại cả cụm thay vì từng câu."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if clusters is None:
        tot, cnt = x, np.ones(len(x))
    else:
        _, inv = np.unique(clusters, return_inverse=True)
        tot, cnt = np.bincount(inv, x), np.bincount(inv).astype(float)
    k = len(tot)
    draws = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, k, k)
        draws[i] = tot[idx].sum() / cnt[idx].sum()
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(x.mean()), "ci95": [float(lo), float(hi)], "se": float(draws.std(ddof=1)),
            "n": len(x), "k": int(k)}


def paired_test(a, b, clusters=None, n=2000, seed=13):
    """Hiệu trung bình a-b trên cùng câu: CI bằng bootstrap (theo cụm nếu có), p hai phía bằng
    hoán vị dấu ngẫu nhiên của từng cụm (giả thuyết không: hiệu đối xứng quanh 0)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    r = bootstrap_mean(d, clusters, n, seed)
    rng = np.random.default_rng(seed + 1)
    _, inv = np.unique(np.arange(len(d)) if clusters is None else clusters, return_inverse=True)
    tot = np.bincount(inv, d)
    signs = rng.choice([-1.0, 1.0], size=(n, len(tot)))
    null = np.abs(signs @ tot) / len(d)
    r["p"] = float((1 + (null >= abs(d.mean()) - 1e-12).sum()) / (n + 1))
    return r


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def flip_threshold(a_clean, a_leak, b_clean, b_leak):
    """Tỉ lệ nhiễm c* mà tại đó hai hệ thống đổi thứ hạng; None nếu không đổi trong (0,1).

    Điểm báo cáo S(c) = (1-c)*sạch + c*nhiễm là hàm tuyến tính của c, nên hai hệ cắt nhau
    nhiều nhất một lần: c* = D_clean / (D_clean - D_leak), với D = điểm A - điểm B.
    """
    dc, dl = a_clean - b_clean, a_leak - b_leak
    if dc * dl >= 0:
        return None
    return dc / (dc - dl)
