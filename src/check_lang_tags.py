"""Kiểm tra giả thuyết lỗi thẻ ngôn ngữ của notebook cũ (CẦN INTERNET để tải tokenizer).

Chạy:  python src/check_lang_tags.py
Kết quả mong đợi:
  * 'CÁCH CŨ' (chỉ đặt src_lang): nếu nhãn mang thẻ ngôn ngữ NGUỒN -> lỗi được xác nhận.
  * 'CÁCH MỚI' (đặt cả src_lang và tgt_lang): nhãn phải mang thẻ NGÔN NGỮ ĐÍCH.
Ghi kết quả (đúng hay sai) vào docs/RESEARCH_LOG.md.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import check_tags  # noqa: E402


def main():
    from transformers import AutoTokenizer
    name = "facebook/nllb-200-distilled-600M"

    print("=== CÁCH CŨ (notebook v0): chỉ đặt src_lang ===")
    for src, tgt in (("ind_Latn", "vie_Latn"), ("vie_Latn", "ind_Latn")):
        tok = AutoTokenizer.from_pretrained(name)
        tok.src_lang = src
        enc = tok("Xin chào", text_target="Xin chào các bạn")
        labels = tok.convert_ids_to_tokens(enc["labels"])[:3]
        print(f"  hướng {src} -> {tgt}: 3 token đầu của nhãn = {labels}")
        print(f"    (thẻ đúng phải là {tgt}; nếu thấy {src} thì nhãn bị gắn sai thẻ)")

    print("\n=== CÁCH MỚI: đặt cả src_lang và tgt_lang ===")
    all_ok = True
    for src, tgt in (("ind_Latn", "vie_Latn"), ("vie_Latn", "ind_Latn")):
        tok = AutoTokenizer.from_pretrained(name, src_lang=src, tgt_lang=tgt)
        res = check_tags(tok, src, tgt)
        all_ok &= res["ok"]
        print(json.dumps(res, ensure_ascii=False))
    print("\nTỔNG KẾT:", "cách mới đúng thẻ ở cả hai hướng." if all_ok else "CÓ LỖI, xem chi tiết ở trên.")


if __name__ == "__main__":
    main()
