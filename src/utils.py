"""Hàm dùng chung cho toàn dự án (không phụ thuộc torch/transformers)."""
import hashlib
import re
import unicodedata

_WS = re.compile(r"\s+")
# Ê Đê có chữ KHÔNG có dạng dựng sẵn trong Unicode (ơ̆ ư̆ ô̆ ê̆): sau NFC vẫn là chữ + dấu rời U+0306.
# `\w` của Python không khớp dấu rời nên `\w+` cắt đôi từ; luôn dùng WORD thay cho `\w+`.
WORD = r"[\w\u0300-\u036f]+"
_NONWORD = re.compile(r"[^\w\u0300-\u036f]+")
# Các lỗi dính từ đã biết do scraper cũ dùng get_text(strip=True) không có dấu cách.
_GLUE = [(re.compile(r"\b([Ll])ehanăn\b"), lambda m: m.group(1) + "eh anăn")]
_TRAILING_SLASH = re.compile(r"\./\.?\s*$")  # "./." ở cuối bài của VOV4


def normalize_text(text) -> str:
    """NFC + bỏ ký tự lạ + gộp khoảng trắng. Trả về '' nếu không phải chuỗi."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ").replace("\ufeff", "")
    return _WS.sub(" ", text).strip()


def fix_known_artifacts(text: str) -> str:
    """Sửa các lỗi dữ liệu đã biết (từ dính, './.' cuối câu)."""
    for pattern, repl in _GLUE:
        text = pattern.sub(repl, text)
    return _TRAILING_SLASH.sub(".", text)


def word_count(text: str) -> int:
    return len(text.split())


def dedup_key(text: str) -> str:
    """Khóa để phát hiện câu trùng: chữ thường, bỏ dấu câu."""
    return _NONWORD.sub(" ", normalize_text(text).lower()).strip()


def short_hash(text: str, n: int = 10) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:n]


def edge_ids(ids):
    """Vài id đầu và cuối của chuỗi (nơi thẻ ngôn ngữ NLLB có thể nằm)."""
    return list(ids[:2]) + list(ids[-3:])


def check_tags(tokenizer, src_lang: str, tgt_lang: str,
               sample_src: str = "Xin chào", sample_tgt: str = "Xin chào các bạn") -> dict:
    """Kiểm tra thẻ ngôn ngữ của NLLB tokenizer cho input và labels.

    Đây là phép kiểm tra lỗi 'tgt_lang không được đặt' của notebook cũ:
    nếu nhãn mang thẻ của ngôn ngữ NGUỒN thì ok_tgt = False.
    """
    tokenizer.src_lang = src_lang
    tokenizer.tgt_lang = tgt_lang
    enc = tokenizer(sample_src, text_target=sample_tgt)
    src_id = tokenizer.convert_tokens_to_ids(src_lang)
    tgt_id = tokenizer.convert_tokens_to_ids(tgt_lang)
    inp, lab = enc["input_ids"], enc["labels"]
    ok_src = src_id in edge_ids(inp)
    ok_tgt = tgt_id in edge_ids(lab)
    wrong_tag_in_labels = (src_lang != tgt_lang) and (src_id in edge_ids(lab))
    return {
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "input_tokens": tokenizer.convert_ids_to_tokens(inp)[:3],
        "label_tokens": tokenizer.convert_ids_to_tokens(lab)[:3],
        "ok_src": ok_src,
        "ok_tgt": ok_tgt,
        "wrong_tag_in_labels": wrong_tag_in_labels,
        "ok": ok_src and ok_tgt and not wrong_tag_in_labels,
    }
