"""Phân tầng nguồn gốc cho kho NIRVLab (bộ gốc không ghi nguồn của từng dòng).

Bốn tầng, gán theo thứ tự ưu tiên:
  lexical   mục từ điển: phía Ê Đê <= 3 từ;
  template  câu sinh theo khuôn: có >= MIN_GROUP câu khác nhau chỉ khác đúng một đoạn
            1-3 từ liên tiếp (vd "Bác trai đang mua ___");
  bible     Kinh Thánh: có tên riêng/danh xưng đặc trưng, hoặc Naive Bayes huấn
            luyện trên các câu đó đoán là Kinh Thánh;
  other     phần còn lại (hội thoại, tin tức, câu ví dụ).
Đây là nhãn MÁY theo luật, chỉ để phân tích. Trước khi đưa số liệu vào báo cáo phải đọc
tay một mẫu và báo độ chính xác (python src/audit_corpus.py ghi sẵn mẫu 120 dòng).
"""
import re
from collections import Counter, defaultdict

import numpy as np

from utils import WORD, normalize_text

LEXICAL_MAX = 3
MIN_GROUP = 5
ROUNDS = 8
_BIBLE = re.compile(
    r"Yêhôwa|Aê Diê|Khua Yang|Yêsu|Israel|Đức Chúa|Đấng|Giê-hô-va|Y-sơ-ra-ên|Chúa|môn đồ|tiên tri"
    r"|\b[A-ZĐ][a-zà-ỹ]*(?:-[a-zà-ỹ]+)+\b")
_ARCHAIC = re.compile(r"\b(?:các ngươi|ngươi|nầy|phán|Ngài|Con Người|âm phủ|chiên|lều|tôi tớ|đầy tớ)\b")
_MODERN = re.compile(
    r"Việt Nam|Chính phủ|Tổng thống|kỹ thuật|kỹ năng|cà phê|điện thoại|xe máy|công nghệ|bác sĩ|y tế|bác trai|bác gái"
    r"|đắk lắk|gia lai|kính chào|nhà dài|luật tục|hợp tác xã|biên giới|trưởng buôn|buôn làng|trong buôn|nương rẫy"
    r"|làm rẫy|cà pháo|chúng ta (?:nên|phải|không được|ăn|cùng)|\bbạn\b(?! hữu)|(?:cha|mẹ|anh|chị|em|ông|bà) tôi (?:đang|rất|sẽ)", re.I)


def template_mask(texts, min_group=MIN_GROUP, max_span=3, max_len=14):
    """True nếu câu thuộc một khuôn một-chỗ-trống có >= min_group cách điền khác nhau."""
    groups = defaultdict(set)
    toks = [re.findall(WORD, t.lower()) for t in texts]
    keys = []
    for i, w in enumerate(toks):
        ks = []
        if 4 <= len(w) <= max_len:
            for span in range(1, max_span + 1):
                if len(w) - span < max(3, len(w) / 2):
                    break
                for s in range(len(w) - span + 1):
                    k = (tuple(w[:s]), tuple(w[s + span:]))
                    ks.append(k)
                    groups[k].add(tuple(w[s:s + span]))
        keys.append(ks)
    slot = np.array([any(len(groups[k]) >= min_group for k in ks) for ks in keys])
    # khuôn "trạng ngữ, câu ngắn": cùng một cụm đầu <= 3 từ trước dấu phẩy, lặp >= 20 lần
    head = [t.split(",")[0].strip().lower() if "," in t[:30] else "" for t in texts]
    freq = Counter(head)
    adv = np.array([bool(h) and len(h.split()) <= 3 and freq[h] >= 20 and len(w) <= max_len
                    for h, w in zip(head, toks)])
    return slot | adv


def naive_bayes(docs, pos, neg, smooth=0.5):
    """Naive Bayes nhị phân trên tập từ; trả về log-odds (dương = lớp pos) cho mọi văn bản."""
    vocab = {}
    sets = [{vocab.setdefault(w, len(vocab)) for w in d} for d in docs]
    cnt = np.full((2, len(vocab)), smooth)
    for k, mask in enumerate((neg, pos)):
        for i in np.flatnonzero(mask):
            cnt[k, list(sets[i])] += 1
    logp = np.log(cnt) - np.log(np.array([[neg.sum()], [pos.sum()]]) + 2 * smooth)
    w = logp[1] - logp[0]
    return np.array([w[list(s)].sum() if s else 0.0 for s in sets])


def assign_strata(ede, vi):
    ede, vi = [normalize_text(t) for t in ede], [normalize_text(t) for t in vi]
    lexical = np.array([len(t.split()) <= LEXICAL_MAX for t in ede])
    kw = np.array([bool(_BIBLE.search(a) or _BIBLE.search(b)) for a, b in zip(ede, vi)])
    modern = np.array([bool(_MODERN.search(b)) for b in vi])
    old = np.array([bool(_ARCHAIC.search(b)) for b in vi])
    template = (template_mask(ede) | template_mask(vi)) & ~lexical & ~kw & ~old
    pos = (kw | old) & ~lexical
    neg = (template | modern) & ~pos & ~lexical
    docs = [re.findall(WORD, f"{a} ||| {b}".lower()) for a, b in zip(ede, vi)]
    # tự huấn luyện: câu chưa có nhãn được gán dần theo dấu của log-odds
    todo = ~pos & ~neg & ~lexical
    for _ in range(ROUNDS):
        odds = naive_bayes(docs, pos, neg)
        pos = pos | (todo & (odds > 0))
        neg = (neg | (todo & (odds <= 0))) & ~kw
        pos = pos & ~(todo & (odds <= 0))
        neg = neg & ~(todo & (odds > 0))
    bible = kw | (todo & pos)
    out = np.full(len(ede), "other", dtype=object)
    out[bible] = "bible"
    out[template] = "template"
    out[lexical] = "lexical"
    return out
