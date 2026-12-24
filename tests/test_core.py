"""Kiểm thử phần không cần GPU. Chạy: python -m pytest tests  (hoặc: python tests/test_core.py)"""
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import pandas as pd  # noqa: E402

from align_sentences import align  # noqa: E402
from make_splits import make_splits  # noqa: E402
from prepare_legacy import annotate  # noqa: E402
from utils import WORD, dedup_key, fix_known_artifacts, normalize_text  # noqa: E402


def test_normalize_and_artifacts():
    decomposed = unicodedata.normalize("NFD", "ĕ  ê\u00a0x")
    assert normalize_text(decomposed) == unicodedata.normalize("NFC", "ĕ ê x")
    assert fix_known_artifacts("Mlan 8 lehanăn Dak") == "Mlan 8 leh anăn Dak"
    assert fix_known_artifacts("Lehanăn x") == "Leh anăn x"
    assert fix_known_artifacts("hŏng ƀuôn sang./.") == "hŏng ƀuôn sang."
    assert dedup_key("Anei jing, klei!") == dedup_key("anei jing klei")


def test_words_with_combining_breve_stay_whole():
    """ơ̆ ư̆ ô̆ ê̆ không có dạng dựng sẵn; `\\w+` từng cắt "ƀơ̆ng" thành "ƀơ" + "ng"."""
    assert dedup_key("Ñu ƀơ̆ng êsei, mơ̆ng hma.") == "ñu ƀơ̆ng êsei mơ̆ng hma"
    assert re.findall(WORD, "kơ̆ng ênưih") == ["kơ̆ng", "ênưih"]


def _toy_corpus():
    rows = []
    for g in range(10):                       # 10 "bài", mỗi bài 8 câu
        for k in range(8):
            rows.append({"text_ede": f"ede {g} {k} " + "x " * 8, "text_vi": f"vi {g} {k}",
                         "doc_id": f"d{g}", "source": "scraped_vov4"})
    rows.append({"text_ede": "ede 0 0 " + "x " * 8, "text_vi": "bản dịch khác",   # trùng câu
                 "doc_id": "extra", "source": "unverified"})
    return pd.DataFrame(rows)


def test_split_has_no_group_leakage():
    train, dev, test, log = make_splits(_toy_corpus(), dev_frac=0.2, test_frac=0.2, seed=1)
    assert len(test) > 0 and len(dev) > 0
    assert not set(train.doc_id) & set(test.doc_id) - {"extra"}
    assert not set(dev.doc_id) & set(test.doc_id)
    assert log["dropped_duplicate_ede"] == 1
    keys = lambda d: {dedup_key(t) for t in d.text_ede}  # noqa: E731
    assert not keys(train) & keys(test)


def test_split_is_deterministic():
    a = make_splits(_toy_corpus(), seed=7)[2].text_ede.tolist()
    b = make_splits(_toy_corpus(), seed=7)[2].text_ede.tolist()
    assert a == b


def test_aligner_recovers_merges_on_real_pairs():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "legacy",
                        "ede_vi_parallel_corpus.csv")
    df = annotate(pd.read_csv(path)).iloc[:12]
    ede = df.text_ede.tolist()
    vi = df.text_vi.tolist()
    vi_mod = vi[:3] + [vi[3] + " " + vi[4]] + vi[5:]   # gộp câu 4 và 5 phía tiếng Việt
    beads = align(ede, vi_mod)
    kinds = {(b[0], b[1], b[2], b[3]) for b in beads}
    assert (3, 5, 3, 4) in kinds, beads                # nhận ra bead 2-1
    one_to_one = [b for b in beads if b[1] - b[0] == 1 and b[3] - b[2] == 1]
    assert len(one_to_one) >= 8


def test_scraper_splitting_no_glue():
    try:
        from scraper import extract_sentences_from_html
    except ImportError:
        return
    html = "<p>Anei jing <b>leh</b> <i>anăn</i> klei găl prŏng. Hlăm wưng êgao hŏng klei nao hgŭm.</p>"
    sents = extract_sentences_from_html(html, min_words=3)
    assert sents[0].startswith("Anei jing leh anăn")
    assert len(sents) == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
