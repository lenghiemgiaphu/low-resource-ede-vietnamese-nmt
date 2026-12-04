"""Dịch nhanh một câu bằng mô hình đã fine-tune.

  python src/translate.py --model runs/ind_s1/best --direction ede2vi --text "Klei bhiăn ..."
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_mt import translate  # noqa: E402
from utils import normalize_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--direction", choices=["ede2vi", "vi2ede"], required=True)
    ap.add_argument("--ede-code", default="ind_Latn")
    ap.add_argument("--text", required=True)
    ap.add_argument("--beams", type=int, default=4)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model).to(dev).eval()
    src, tgt = (a.ede_code, "vie_Latn") if a.direction == "ede2vi" else ("vie_Latn", a.ede_code)
    print(translate(model, tok, [normalize_text(a.text)], src, tgt, a.beams, 160, 1, dev)[0])


if __name__ == "__main__":
    main()
