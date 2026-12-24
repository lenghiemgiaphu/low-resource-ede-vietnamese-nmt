"""Kiểm toán (audit) và gắn nhãn kho dữ liệu cũ 408 cặp câu.

Chạy:  python src/prepare_legacy.py
Vào :  data/legacy/ede_vi_parallel_corpus.csv
Ra   :  data/aligned/legacy_v0_annotated.csv  +  results/legacy_audit.json

Việc script làm (không đổi nghĩa của câu):
  * chuẩn hóa NFC, sửa lỗi dính từ ('lehanăn' -> 'leh anăn'), bỏ './.' cuối câu;
  * gắn nguồn: ID 1..281 = 'scraped_vov4', ID 282.. = 'unverified' (không rõ nguồn);
  * gắn cờ câu quá ngắn (<=5 từ, kiểu từ điển), câu trùng, tỉ lệ độ dài bất thường;
  * gom các câu liên tiếp thành 'doc_id' giả (khối 13 câu ~ 1 bài báo) để chia tập
    theo nhóm thay vì theo câu.
Mọi tham chiếu tiếng Việt vẫn là 'silver' (do Gemini sinh ra).
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import dedup_key, fix_known_artifacts, normalize_text, word_count  # noqa: E402


def annotate(df: pd.DataFrame, scraped_max_id: int = 281, block: int = 13,
             short_max_words: int = 5) -> pd.DataFrame:
    df = df.copy()
    for col in ("text_ede", "text_vi"):
        df[col] = df[col].map(normalize_text).map(fix_known_artifacts)
    df["n_ede"] = df.text_ede.map(word_count)
    df["n_vi"] = df.text_vi.map(word_count)
    df["source"] = df["id"].map(lambda i: "scraped_vov4" if i <= scraped_max_id else "unverified")
    df["is_short"] = df.n_ede <= short_max_words
    df["doc_id"] = df["id"].map(
        lambda i: f"legacy_blk{(i - 1) // block:02d}" if i <= scraped_max_id else f"extra_{i:03d}")
    df["ratio_vi_ede"] = (df.n_vi / df.n_ede.clip(lower=1)).round(3)
    df["ratio_outlier"] = (~df.is_short) & ((df.ratio_vi_ede > 2) | (df.ratio_vi_ede < 0.5))
    df["ede_key"] = df.text_ede.map(dedup_key)
    df["dup_ede"] = df.duplicated("ede_key", keep="first")
    df["silver"] = True  # tham chiếu tiếng Việt do LLM sinh, chưa có người bản ngữ kiểm
    return df.drop(columns=["ede_key"])


def audit(df: pd.DataFrame) -> dict:
    keys = df.text_ede.map(dedup_key)
    conflicts = []
    for k, grp in df.groupby(keys):
        if len(grp) > 1 and grp.text_vi.nunique() > 1:
            conflicts.append({"ids": grp["id"].tolist(), "n_distinct_vi": int(grp.text_vi.nunique())})
    long_rows = df[~df.is_short]
    return {
        "n_rows": int(len(df)),
        "n_scraped_vov4": int((df.source == "scraped_vov4").sum()),
        "n_unverified_source": int((df.source == "unverified").sum()),
        "n_short_le5_words": int(df.is_short.sum()),
        "n_sentences_gt5_words": int(len(long_rows)),
        "n_duplicate_ede": int(df.dup_ede.sum()),
        "duplicate_ede_with_conflicting_vi": conflicts,
        "n_ratio_outliers": int(df.ratio_outlier.sum()),
        "ede_tokens": int(df.n_ede.sum()),
        "ede_types": int(len({w.lower().strip('.,;"“”()') for t in df.text_ede for w in t.split()})),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/legacy/ede_vi_parallel_corpus.csv")
    ap.add_argument("--out", default="data/aligned/legacy_v0_annotated.csv")
    ap.add_argument("--report", default="results/legacy_audit.json")
    ap.add_argument("--scraped-max-id", type=int, default=281)
    ap.add_argument("--block", type=int, default=13)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    out = annotate(df, args.scraped_max_id, args.block)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    rep = audit(out)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(f"\n[ok] Ghi {args.out} và {args.report}")


if __name__ == "__main__":
    main()
