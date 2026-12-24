"""Chia train/dev/test THEO NHÓM (bài báo), không theo câu.

Chạy:  python src/make_splits.py --input data/aligned/legacy_v0_annotated.csv
Ra  :  data/splits/{train,dev,test}.csv + split_report.json

Quy tắc chống rò rỉ dữ liệu:
  1. Các câu cùng doc_id luôn nằm cùng một tập.
  2. Chỉ câu có nguồn trong --eval-sources và >= --min-eval-words từ mới được vào dev/test.
  3. Mỗi cặp câu chỉ lưu MỘT lần; hai chiều (Ê Đê->Việt, Việt->Ê Đê) được sinh ra
     lúc huấn luyện, nên không bao giờ có chiều này ở train mà chiều kia ở test.
  4. Câu Ê Đê trùng lặp bị loại (giữ bản đầu tiên); câu ở train trùng với dev/test bị loại.
LƯU Ý: với dữ liệu cũ, dev/test vẫn dùng tham chiếu 'silver' của Gemini -> chỉ để
chạy thử quy trình. Tập test thật phải do người bản ngữ kiểm tra.
"""
import argparse
import json
import os
import random
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import dedup_key, word_count  # noqa: E402


def split_groups(group_sizes: dict, test_frac: float, dev_frac: float, seed: int):
    """group_sizes: {doc_id: số câu hợp lệ}. Trả về (test_ids, dev_ids) là hai tập nhóm."""
    total = sum(group_sizes.values())
    test_target, dev_target = total * test_frac, total * dev_frac
    ids = sorted(group_sizes)
    random.Random(seed).shuffle(ids)
    test, dev, n_test, n_dev = set(), set(), 0, 0
    for g in ids:
        if n_test < test_target:
            test.add(g); n_test += group_sizes[g]
        elif n_dev < dev_target:
            dev.add(g); n_dev += group_sizes[g]
    return test, dev


def make_splits(df: pd.DataFrame, eval_sources=("scraped_vov4",), min_eval_words=6,
                dev_frac=0.1, test_frac=0.1, seed=42):
    df = df.copy()
    if "n_ede" not in df:
        df["n_ede"] = df.text_ede.map(word_count)
    if "doc_id" not in df:
        df["doc_id"] = [f"row_{i}" for i in range(len(df))]
    log = {}

    df["_key"] = df.text_ede.map(dedup_key)
    before = len(df)
    df = df.drop_duplicates("_key", keep="first")
    log["dropped_duplicate_ede"] = before - len(df)

    eligible = df[df.source.isin(eval_sources) & (df.n_ede >= min_eval_words)] \
        if "source" in df else df[df.n_ede >= min_eval_words]
    sizes = eligible.groupby("doc_id").size().to_dict()
    test_g, dev_g = split_groups(sizes, test_frac, dev_frac, seed)

    is_elig = df.index.isin(eligible.index)
    test = df[is_elig & df.doc_id.isin(test_g)]
    dev = df[is_elig & df.doc_id.isin(dev_g)]
    train = df[~df.index.isin(test.index) & ~df.index.isin(dev.index)]

    eval_keys = set(test._key) | set(dev._key)
    leak = train._key.isin(eval_keys)
    log["dropped_train_overlapping_eval"] = int(leak.sum())
    train = train[~leak]

    assert not (set(train.doc_id) & set(test.doc_id) & set(eligible.doc_id)), "rò rỉ nhóm train/test"
    assert not (set(dev.doc_id) & set(test.doc_id)), "rò rỉ nhóm dev/test"
    assert not (set(train._key) & set(test._key)), "rò rỉ câu train/test"
    log.update({"n_train": len(train), "n_dev": len(dev), "n_test": len(test),
                "n_eligible_for_eval": int(len(eligible)),
                "groups_test": sorted(test_g), "groups_dev": sorted(dev_g), "seed": seed})
    drop = ["_key"]
    return (train.drop(columns=drop), dev.drop(columns=drop), test.drop(columns=drop), log)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/aligned/legacy_v0_annotated.csv")
    ap.add_argument("--out-dir", default="data/splits")
    ap.add_argument("--eval-sources", nargs="+", default=["scraped_vov4"])
    ap.add_argument("--min-eval-words", type=int, default=6)
    ap.add_argument("--dev-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = pd.read_csv(a.input)
    train, dev, test, log = make_splits(df, a.eval_sources, a.min_eval_words, a.dev_frac, a.test_frac, a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    for name, part in (("train", train), ("dev", dev), ("test", test)):
        part.to_csv(os.path.join(a.out_dir, f"{name}.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(a.out_dir, "split_report.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in log.items() if not k.startswith("groups")}, indent=2))
    print("[ok] Đã ghi train/dev/test vào", a.out_dir)


if __name__ == "__main__":
    main()
