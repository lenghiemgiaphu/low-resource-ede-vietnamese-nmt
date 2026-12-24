"""Ba hệ thống dịch không cần GPU, dùng làm mốc và làm "thuốc thử" rò rỉ.

  copy      chép nguyên đầu vào (mức sàn);
  tm        translation memory: chép bản dịch của câu train giống nhất. Hệ này KHÔNG học
            gì, nên điểm của nó đo trực tiếp phần điểm mà việc trùng train/test cho không;
  lexical   dịch từng từ bằng bảng xác suất IBM Model 1 (EM), giữ nguyên trật tự.
"""
import re

import numpy as np

from leakage import cross_similarity, shingle_matrix
from utils import WORD, normalize_text

_TOK = re.compile(rf"{WORD}(?:['’]{WORD})*|[^\w\s]")


def tokenize(text):
    return _TOK.findall(normalize_text(text))


def detok(tokens):
    s = re.sub(r"\s+([,.;:!?”’)])", r"\1", " ".join(tokens))
    return re.sub(r"([“‘(])\s+", r"\1", s)


def copy_baseline(train_src, train_tgt, test_src):
    return list(test_src)


def nearest(train_src, test_src):
    """(chỉ số câu train giống nhất, độ giống Jaccard) cho từng câu test."""
    vocab = {}
    A = shingle_matrix(train_src, vocab)
    B = shingle_matrix(test_src, vocab)
    S = cross_similarity(B, A, 1e-6)
    idx = np.asarray(S.argmax(1)).ravel()
    return idx, np.asarray(S.max(1).todense()).ravel()


def tm_baseline(train_src, train_tgt, test_src):
    idx, _ = nearest(train_src, test_src)
    return [train_tgt[i] for i in idx]


def ibm1(train_src, train_tgt, iters=5):
    """EM cho IBM Model 1 (có từ NULL). Trả về dict: từ nguồn -> từ đích xác suất cao nhất."""
    sv, tv = {"<null>": 0}, {}
    S = [[0] + [sv.setdefault(w.lower(), len(sv)) for w in tokenize(s)] for s in train_src]
    T = [[tv.setdefault(w.lower(), len(tv)) for w in tokenize(t)] for t in train_tgt]
    # mỗi liên kết (từ nguồn, từ đích) là một số nguyên; int32 để tiết kiệm RAM khi chạy song song
    V = len(tv)
    dtype = np.int32 if len(sv) * V < 2 ** 31 else np.int64
    pair = np.concatenate([np.add.outer(np.asarray(t, dtype), np.asarray(s, dtype) * V).ravel()
                           for s, t in zip(S, T)])
    code, link = np.unique(pair, return_inverse=True)
    del pair
    link = link.astype(np.int32)
    # mỗi (câu, vị trí đích) là một nhóm chuẩn hóa của bước E; các nhóm nằm liền nhau
    ls = np.concatenate([np.full(len(t), len(s)) for s, t in zip(S, T)])
    start = np.concatenate([[0], np.cumsum(ls)[:-1]])
    es, et = code // len(tv), code % len(tv)
    p = np.ones(len(code))
    for _ in range(iters):
        w = p[link]
        w /= np.repeat(np.add.reduceat(w, start), ls)
        c = np.bincount(link, w, minlength=len(code))
        p = c / np.bincount(es, c)[es]
    order = np.lexsort((-p, es))
    first = order[np.unique(es[order], return_index=True)[1]]
    inv_t = {i: w for w, i in tv.items()}
    best = {int(es[k]): inv_t[int(et[k])] for k in first}
    return {w: best[i] for w, i in sv.items() if i in best and i != 0}


def lexical_baseline(train_src, train_tgt, test_src, table=None):
    table = ibm1(train_src, train_tgt) if table is None else table
    out = []
    for s in test_src:
        hyp = [table.get(w.lower(), w) for w in tokenize(s)]
        text = detok(hyp)
        out.append(text[:1].upper() + text[1:] if s[:1].isupper() else text)
    return out


SYSTEMS = {"copy": copy_baseline, "tm": tm_baseline, "lexical": lexical_baseline}
