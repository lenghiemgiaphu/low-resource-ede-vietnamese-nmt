"""Tải bộ NIRVLab/rhade-vietnamese-mt (CC BY-NC 4.0) về data/external/ dưới dạng CSV.

Chạy:  python src/fetch_nirvlab.py
Ra  :  data/external/nirvlab_{train,validation,test}.csv  (KHÔNG commit, xem .gitignore)
       data/external/nirvlab_manifest.json                (revision, số dòng, SHA-256)

Mặc định tải parquet ở revision đã ghim (cần `pyarrow`; Colab có sẵn). Máy nào chặn pyarrow
thì script tự chuyển sang --api: đọc từng trang JSON, chậm hơn vì phải giãn cách để không bị chặn (HTTP 429),
và API chỉ phục vụ revision mới nhất nên script dừng nếu revision đã đổi.
Phải trích dẫn khi dùng; không phân phối lại văn bản vì nguồn gồm VOV4 và một bản dịch Kinh
Thánh (bản quyền thuộc bên thứ ba).
"""
import argparse
import csv
import hashlib
import io
import json
import os
import time

import requests

DATASET = "NIRVLab/rhade-vietnamese-mt"
REVISION = "dfbbffa09652e34054ef676589067f2ef965633b"
SIZES = {"train": 15092, "validation": 1000, "test": 1000}
HUB = "https://huggingface.co"
ROWS = "https://datasets-server.huggingface.co/rows"


def get(url, params=None, tries=8):
    for k in range(tries):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code not in (429, 500, 502, 503, 504):
            r.raise_for_status()
            return r
        time.sleep(float(r.headers.get("Retry-After") or min(2 ** k, 60)))
    r.raise_for_status()


def pair(row):
    t = row.get("translation", row)
    return t["ede"], t["vi"]


def via_parquet(split):
    import pandas as pd
    r = get(f"{HUB}/datasets/{DATASET}/resolve/{REVISION}/data/{split}-00000-of-00001.parquet")
    try:
        df = pd.read_parquet(io.BytesIO(r.content))
    except ImportError:
        print("[chú ý] máy này không dùng được pyarrow; chuyển sang đọc qua API (chậm hơn)")
        return via_api(split)
    return [pair(x) for x in df.to_dict("records")]


def via_api(split, page=100, pause=0.5):
    if get(f"{HUB}/api/datasets/{DATASET}").json()["sha"] != REVISION:
        raise SystemExit("Bộ dữ liệu đã có revision mới; dùng cách parquet để lấy đúng bản đã ghim.")
    rows = []
    while len(rows) < SIZES[split]:
        d = get(ROWS, {"dataset": DATASET, "config": "default", "split": split,
                       "offset": len(rows), "length": page}).json()
        rows += [pair(x["row"]) for x in d["rows"]]
        time.sleep(pause)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="data/external")
    ap.add_argument("--api", action="store_true", help="không dùng pyarrow")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    man = {"dataset": DATASET, "revision": REVISION, "license": "cc-by-nc-4.0", "files": {}}
    for s, n in SIZES.items():
        rows = (via_api if a.api else via_parquet)(s)
        if len(rows) != n:
            raise SystemExit(f"{s}: cần {n} dòng, nhận {len(rows)}")
        path = os.path.join(a.out_dir, f"nirvlab_{s}.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "text_ede", "text_vi"])
            w.writerows((f"{s}_{i}", e, v) for i, (e, v) in enumerate(rows))
        with open(path, "rb") as f:
            man["files"][os.path.basename(path)] = {"rows": n, "sha256": hashlib.sha256(f.read()).hexdigest()}
        print(f"[ok] {s}: {n} dòng -> {path}")
    with open(os.path.join(a.out_dir, "nirvlab_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)


if __name__ == "__main__":
    main()
