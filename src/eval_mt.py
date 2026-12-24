"""Đánh giá dịch máy: BLEU + chrF++ kèm khoảng tin cậy 95% (bootstrap).

Ví dụ:
  # baseline chép nguyên đầu vào (không cần mô hình, không cần GPU)
  python src/eval_mt.py --baseline copy --data data/splits/dev.csv --direction ede2vi --out results/copy_dev_ede2vi
  # NLLB chưa fine-tune (zero-shot)
  python src/eval_mt.py --model facebook/nllb-200-distilled-600M --data data/splits/dev.csv --direction ede2vi --ede-code ind_Latn --out results/zeroshot_dev_ede2vi
  # mô hình đã fine-tune
  python src/eval_mt.py --model runs/ind_s1/best --data data/splits/dev.csv --direction ede2vi --out results/ind_s1_dev_ede2vi

KỶ LUẬT: chỉ dùng dev.csv khi thử nghiệm. Chạy test.csv ĐÚNG MỘT LẦN cho mô hình cuối.
Ra: <out>.metrics.json và <out>.predictions.csv
"""
import argparse
import json
import os
import random
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import normalize_text  # noqa: E402

VI = "vie_Latn"


def bootstrap_ci(hyps, refs, metric, n=1000, seed=13):
    rng = random.Random(seed)
    N, scores = len(hyps), []
    for _ in range(n):
        idx = [rng.randrange(N) for _ in range(N)]
        scores.append(metric.corpus_score([hyps[i] for i in idx], [[refs[i] for i in idx]]).score)
    scores.sort()
    return scores[int(0.025 * n)], scores[int(0.975 * n) - 1]


def translate(model, tok, texts, src_lang, tgt_lang, beams, max_new, batch_size, device):
    import torch
    tok.src_lang = src_lang
    tgt_id = tok.convert_tokens_to_ids(tgt_lang)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    for s in range(0, len(order), batch_size):
        ids = order[s:s + batch_size]
        enc = tok([texts[i] for i in ids], return_tensors="pt", padding=True,
                  truncation=True, max_length=256).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, forced_bos_token_id=tgt_id, num_beams=beams,
                                 max_new_tokens=max_new)
        for i, t in zip(ids, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = t
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--baseline", choices=["copy"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--direction", choices=["ede2vi", "vi2ede"], required=True)
    ap.add_argument("--ede-code", default="ind_Latn")
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, help="chỉ chấm N câu ngẫu nhiên (thử nhanh trên CPU)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if bool(a.model) == bool(a.baseline):
        ap.error("chọn đúng một trong --model hoặc --baseline")

    from sacrebleu.metrics import BLEU, CHRF
    df = pd.read_csv(a.data, keep_default_na=False)
    if a.limit:
        df = df.sample(min(a.limit, len(df)), random_state=0)
    scol, tcol = ("text_ede", "text_vi") if a.direction == "ede2vi" else ("text_vi", "text_ede")
    srcs = [normalize_text(x) for x in df[scol]]
    refs = [normalize_text(x) for x in df[tcol]]
    src_lang, tgt_lang = (a.ede_code, VI) if a.direction == "ede2vi" else (VI, a.ede_code)

    if a.baseline == "copy":
        hyps = list(srcs)
    else:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForSeq2SeqLM.from_pretrained(a.model).to(device).eval()
        hyps = translate(model, tok, srcs, src_lang, tgt_lang, a.beams, a.max_new_tokens,
                         a.batch_size, device)

    bleu, chrf = BLEU(), CHRF(word_order=2)  # chrF++
    res = {"n": len(srcs), "direction": a.direction, "data": a.data,
           "model": a.model or f"baseline:{a.baseline}", "ede_code": a.ede_code}
    for name, metric in (("bleu", bleu), ("chrf++", chrf)):
        sc = metric.corpus_score(hyps, [refs]).score
        lo, hi = bootstrap_ci(hyps, refs, metric, a.bootstrap)
        res[name] = {"score": round(sc, 2), "ci95": [round(lo, 2), round(hi, 2)],
                     "signature": str(metric.get_signature())}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    from stats import sentence_chrf
    keep = [c for c in ("id", "stratum", "component") if c in df]
    df[keep].assign(src=srcs, ref=refs, hyp=hyps, chrf=sentence_chrf(hyps, refs).round(3)).to_csv(
        a.out + ".predictions.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({k: res[k] for k in ("model", "direction", "n", "bleu", "chrf++")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
