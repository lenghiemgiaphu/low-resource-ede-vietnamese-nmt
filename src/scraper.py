"""Cào câu từ danh sách URL (dùng được cho cả bài Ê Đê lẫn bài tiếng Việt).

Chạy:
  python src/scraper.py --urls data/sources/ede_urls_v0.txt \
      --out data/raw/ede_sentences.csv --contact ban@email.com
Ra: CSV với cột article_id,url,sent_idx,text,fetched_at

Khác bản cũ:
  * get_text(' ') thay vì get_text(strip=True) -> hết lỗi dính từ ('lehanăn');
  * lưu URL + thứ tự câu của MỖI câu (cần để chia tập theo bài và để gióng hàng);
  * tôn trọng robots.txt, có độ trễ giữa các lần tải, khai báo User-Agent;
  * lọc theo số TỪ (không phải ký tự), bỏ câu trùng trong cùng bài.
Hãy đọc điều khoản sử dụng của trang trước khi cào số lượng lớn và ghi rõ nguồn
trong dữ liệu công bố.
"""
import argparse
import csv
import os
import re
import sys
import time
import urllib.robotparser
from datetime import datetime, timezone
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import fix_known_artifacts, normalize_text, short_hash  # noqa: E402

BOILERPLATE = ("Giấy phép", "Bản quyền", "Copyright", "Tòa soạn", "Tổng biên tập")
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-ZÀ-ỸƁČĐĂÂÊÔƠƯ"“‘(])')


def split_sentences(paragraph: str) -> list:
    return [s.strip() for s in _SENT_SPLIT.split(paragraph) if s.strip()]


def extract_sentences_from_html(html: str, min_words: int = 5) -> list:
    from bs4 import BeautifulSoup  # import muộn để test không cần bs4 nếu không dùng
    soup = BeautifulSoup(html, "html.parser")
    seen, out = set(), []
    for p in soup.find_all("p"):
        text = normalize_text(p.get_text(" ", strip=True))  # dấu cách giữa các thẻ con
        for sent in split_sentences(text):
            sent = fix_known_artifacts(sent)
            if len(sent.split()) < min_words or any(b in sent for b in BOILERPLATE):
                continue
            if sent in seen:
                continue
            seen.add(sent)
            out.append(sent)
    return out


def allowed_by_robots(url: str, ua: str, cache: dict) -> bool:
    import requests
    host = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
    if host not in cache:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = requests.get(host + "/robots.txt", timeout=10, headers={"User-Agent": ua})
            rp.parse(r.text.splitlines() if r.ok else [])
        except Exception:
            rp.parse([])
        cache[host] = rp
    return cache[host].can_fetch(ua, url)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urls", required=True, help="file .txt, mỗi dòng một URL (dòng bắt đầu bằng # bị bỏ qua)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--contact", default="", help="email liên hệ, đưa vào User-Agent")
    ap.add_argument("--delay", type=float, default=2.0, help="giây chờ giữa các lần tải")
    ap.add_argument("--min-words", type=int, default=5)
    a = ap.parse_args()

    import requests
    ua = f"ede-vi-nmt-research/0.2 (student research; {a.contact})"
    with open(a.urls, encoding="utf-8") as f:
        urls = [u.strip() for u in f if u.strip() and not u.startswith("#")]
    robots_cache, n_total = {}, 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["article_id", "url", "sent_idx", "text", "fetched_at"])
        for url in urls:
            if not allowed_by_robots(url, ua, robots_cache):
                print(f"[robots.txt cấm] {url}")
                continue
            try:
                r = requests.get(url, timeout=20, headers={"User-Agent": ua})
                r.encoding = "utf-8"
                r.raise_for_status()
            except Exception as e:
                print(f"[lỗi] {url}: {e}")
                continue
            sents = extract_sentences_from_html(r.text, a.min_words)
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for k, s in enumerate(sents):
                w.writerow([short_hash(url), url, k, s, stamp])
            n_total += len(sents)
            print(f"[{len(sents):3d} câu] {url}")
            time.sleep(a.delay)
    print(f"[ok] {n_total} câu -> {a.out}")


if __name__ == "__main__":
    main()
