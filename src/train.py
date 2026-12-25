"""Fine-tune NLLB-200 cho Ê Đê <-> Việt (cấu hình bằng YAML).

Ví dụ:
  python src/train.py --config configs/base.yaml --output runs/ind_s1 --seed 1
  python src/train.py --config configs/base.yaml --proxy ace_Latn --output runs/ace_s1
  python src/train.py --set use_lora=true epochs=30 --output runs/lora

Điểm khác notebook cũ:
  * đặt ĐÚNG cả src_lang và tgt_lang cho từng hướng và có kiểm tra tự động (check_tags);
  * dev set tách riêng (theo nhóm bài), dừng sớm theo eval_loss, lưu mô hình tốt nhất;
  * seed, cấu hình và phiên bản thư viện được ghi vào run_meta.json;
  * tùy chọn LoRA và tùy chọn thêm token ngôn ngữ mới (new_lang_token);
  * --resume-dir + save_steps: chạy tiếp đúng chỗ khi Colab bị ngắt (xem resume.py).
Đã chạy thử trọn vòng (huấn luyện -> lưu -> đánh giá) trên CPU với mô hình tí hon, xem
tests/test_train_smoke.py. Với NLLB thật trên GPU T4 mới chạy thử 100 bước (24/12/2026).
"""
import argparse
import glob
import hashlib
import inspect
import json
import os
import random
import shutil
import subprocess
import sys
import time

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resume import SlotStore  # noqa: E402
from utils import check_tags, normalize_text  # noqa: E402

VI = "vie_Latn"
STOPPED = 75      # mã thoát của --stop-at


def load_cfg(path, overrides, proxy=None, seed=None):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        k, v = item.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    if proxy:
        cfg["ede_code"] = proxy
    if seed is not None:
        cfg["seed"] = seed
    return cfg


def direction_langs(direction, ede_code):
    if direction == "ede2vi":
        return "text_ede", "text_vi", ede_code, VI
    if direction == "vi2ede":
        return "text_vi", "text_ede", VI, ede_code
    raise ValueError(direction)


def encode(batch, tok, src_lang, tgt_lang, max_len):
    tok.src_lang = src_lang
    tok.tgt_lang = tgt_lang
    return tok(batch["src"], text_target=batch["tgt"], max_length=max_len, truncation=True)


def build_dataset(df, directions, ede_code, tok, max_len, seed):
    """Danh sách dict {input_ids, attention_mask, labels}; Trainer nhận trực tiếp, không cần `datasets`."""
    rows = []
    for d in directions:
        scol, tcol, sl, tl = direction_langs(d, ede_code)
        res = check_tags(tok, sl, tl)
        if not res["ok"]:
            raise RuntimeError(f"Thẻ ngôn ngữ sai cho hướng {d}: {res}")
        enc = encode({"src": [normalize_text(x) for x in df[scol]],
                      "tgt": [normalize_text(x) for x in df[tcol]]}, tok, sl, tl, max_len)
        rows += [dict(zip(enc.keys(), v)) for v in zip(*enc.values())]
    random.Random(seed).shuffle(rows)
    return rows


def maybe_add_lang_token(tok, model, cfg):
    """Thêm token ngôn ngữ mới (vd ede_Latn), khởi tạo embedding từ token có sẵn."""
    import torch
    code = cfg.get("new_lang_token")
    if not code:
        return cfg["ede_code"]
    # transformers 5 đổi tên additional_special_tokens -> extra_special_tokens
    name = "extra_special_tokens" if hasattr(tok, "extra_special_tokens") else "additional_special_tokens"
    existing = list(getattr(tok, name))
    if code not in existing:
        tok.add_special_tokens({name: existing + [code]})
    new_id = tok.convert_tokens_to_ids(code)
    if new_id >= model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(new_id + 1)
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        emb[new_id] = emb[tok.convert_tokens_to_ids(cfg.get("init_from", "ind_Latn"))].clone()
    return code


class Collator:
    """Đệm batch rồi tự tạo decoder_input_ids (nhãn dịch phải một ô).

    Khi bật label smoothing, Trainer tách `labels` ra khỏi input nên mô hình không tự suy ra được
    decoder_input_ids; lớp M2M100 (NLLB) cũng không có hàm để DataCollatorForSeq2Seq làm hộ.
    """

    def __init__(self, tok, model):
        from transformers import DataCollatorForSeq2Seq
        self.pad = DataCollatorForSeq2Seq(tok)
        self.start, self.pad_id = model.config.decoder_start_token_id, model.config.pad_token_id

    def __call__(self, rows):
        b = self.pad(rows)
        y = b["labels"]
        dec = y.new_full(y.shape, self.start)
        dec[:, 1:] = y[:, :-1]
        b["decoder_input_ids"] = dec.masked_fill(dec == -100, self.pad_id)
        return b


def run_tag(cfg, train_csv):
    """Nhận diện một lần huấn luyện: đổi cấu hình hoặc dữ liệu thì không được chạy tiếp từ checkpoint cũ."""
    with open(train_csv, "rb") as f:
        h = hashlib.sha256(f.read())
    h.update(json.dumps(cfg, sort_keys=True).encode())
    return h.hexdigest()


def make_callback(store, stop_at):
    from transformers import TrainerCallback

    class Progress(TrainerCallback):
        """Đo thời gian từng bước, chép checkpoint sang nơi bền, và giả lập bị ngắt (stop_at)."""
        steps, step_sec, save_sec, t = 0, 0.0, 0.0, 0.0

        def on_step_begin(self, args, state, control, **kw):
            self.t = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            now = time.perf_counter()
            self.steps += 1
            if self.steps > 10:                  # bỏ vài bước đầu (khởi động GPU)
                self.step_sec += now - self.t
            self.t = now
            if stop_at and state.global_step >= stop_at:
                print(f"[giả lập bị ngắt] ở bước {state.global_step}", flush=True)
                os._exit(STOPPED)

        def on_save(self, args, state, control, **kw):
            if store:
                try:
                    store.save(os.path.join(args.output_dir, f"checkpoint-{state.global_step}"), state.global_step)
                    print(f"[đã lưu] bước {state.global_step}/{state.max_steps}", flush=True)
                except OSError as e:             # vd Drive hết chỗ: vẫn huấn luyện tiếp
                    print(f"[CHÚ Ý] không lưu được checkpoint ({e}); nếu bị ngắt sẽ mất phần này", flush=True)
            self.save_sec = time.perf_counter() - self.t

        def timing(self):
            n = self.steps - 10
            return {"sec_per_step": self.step_sec / n if n > 0 else None, "sec_per_save": self.save_sec}
    return Progress()


def checked_trainer(base, batch_size):
    """Trainer thử lô dài nhất ngay trước bước đầu, để thiếu bộ nhớ thì lộ ra sau 1 phút chứ không phải 1 giờ."""
    import torch

    class CheckedTrainer(base):
        checked = False

        def training_step(self, model, inputs, *a, **k):
            if not self.checked:
                self.checked = True
                rows = sorted(self.train_dataset, key=lambda r: -len(r["input_ids"]) - len(r["labels"]))[:batch_size]
                gpus = list(range(torch.cuda.device_count()))
                try:
                    with torch.random.fork_rng(gpus):    # không làm lệch chuỗi ngẫu nhiên của lần chạy
                        super().training_step(model, self.data_collator(rows), *a, **k)
                except torch.OutOfMemoryError:
                    raise SystemExit("[HẾT BỘ NHỚ GPU] Thêm vào lệnh: --set batch_size=4 grad_accum=2 "
                                     "(dùng cho CẢ HAI mô hình, và ghi vào nhật ký).")
                model.zero_grad()
                if gpus:
                    print(f"[bộ nhớ] lô dài nhất: {torch.cuda.max_memory_allocated() / 2**30:.1f} / "
                          f"{torch.cuda.mem_get_info()[1] / 2**30:.1f} GB", flush=True)
            return super().training_step(model, inputs, *a, **k)
    return CheckedTrainer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--output", required=True)
    ap.add_argument("--proxy")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè cấu hình: key=value")
    ap.add_argument("--resume-dir", help="thư mục bền (Google Drive) để lưu và chạy tiếp; cần save_steps")
    ap.add_argument("--stop-at", type=int, help="giả lập bị ngắt ở bước này (để thử --resume-dir)")
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set, a.proxy, a.seed)

    import torch
    import transformers
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, EarlyStoppingCallback,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)
    set_seed(cfg["seed"])

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_name"])
    ede_code = maybe_add_lang_token(tok, model, cfg)

    d = cfg["data_dir"]
    train_df, dev_df = (pd.read_csv(f"{d}/{k}.csv", keep_default_na=False) for k in ("train", "dev"))
    train_ds = build_dataset(train_df, cfg["directions"], ede_code, tok, cfg["max_length"], cfg["seed"])
    dev_ds = build_dataset(dev_df, cfg["directions"], ede_code, tok, cfg["max_length"], cfg["seed"])
    print(f"[data] train={len(train_ds)} mẫu, dev={len(dev_ds)} mẫu, ede_code={ede_code}")

    if cfg.get("use_lora"):
        from peft import LoraConfig, get_peft_model
        lc = cfg["lora"]
        model = get_peft_model(model, LoraConfig(
            r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"], task_type="SEQ_2_SEQ_LM"))
        model.print_trainable_parameters()
        if cfg.get("gradient_checkpointing"):
            model.enable_input_require_grads()
    model.config.use_cache = not cfg.get("gradient_checkpointing", False)

    params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    best = cfg.get("select_best", True)      # False: lấy mô hình ở bước cuối
    save = {"save_strategy": "epoch"} if best else {"save_strategy": "no"}
    store = None
    if cfg.get("save_steps"):
        save = {"save_strategy": "steps", "save_steps": cfg["save_steps"]}
    if a.resume_dir:
        if best or not cfg.get("save_steps"):
            ap.error("--resume-dir cần select_best=false và save_steps")
        store = SlotStore(a.resume_dir, run_tag(cfg, f"{d}/train.csv"))
    strat = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    kw = dict(
        output_dir=a.output, **{strat: "epoch"}, **save, logging_strategy="epoch",
        per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        num_train_epochs=cfg["epochs"], label_smoothing_factor=cfg["label_smoothing"],
        fp16=bool(cfg["fp16"] and torch.cuda.is_available()),
        gradient_checkpointing=cfg.get("gradient_checkpointing", False),
        optim=cfg.get("optim", "adamw_torch"), save_total_limit=2 if best else 1, report_to=cfg["report_to"], seed=cfg["seed"],
        predict_with_generate=False,
    )
    if best:
        kw.update(load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False)
    if "save_only_model" in params and not store:  # không chạy tiếp thì không cần lưu optimizer: nhẹ đi nhiều
        kw["save_only_model"] = True
    if "warmup_ratio" in params:
        kw["warmup_ratio"] = cfg["warmup_ratio"]
    else:  # transformers 5: warmup_steps dạng số thực trong [0, 1) là tỉ lệ
        kw["warmup_steps"] = float(cfg["warmup_ratio"])
    if "gradient_checkpointing_kwargs" in params and kw["gradient_checkpointing"]:
        kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    progress = make_callback(store, a.stop_at)
    trainer = checked_trainer(Seq2SeqTrainer, cfg["batch_size"])(
        model=model, args=Seq2SeqTrainingArguments(**kw), train_dataset=train_ds, eval_dataset=dev_ds,
        data_collator=Collator(tok, model),
        callbacks=[progress] + ([EarlyStoppingCallback(early_stopping_patience=cfg["patience"])] if best else []))
    ckpt, step = store.restore(a.output) if store else (None, 0)
    if ckpt:
        print(f"[chạy tiếp] từ bước {step}", flush=True)
    trainer.train(resume_from_checkpoint=ckpt)

    out = os.path.join(a.output, "best")
    final_model = trainer.model.merge_and_unload() if cfg.get("use_lora") else trainer.model
    final_model.save_pretrained(out)
    tok.save_pretrained(out)
    if not cfg.get("keep_checkpoints", False):  # Colab hết ổ đĩa rất nhanh nếu giữ lại
        for c in glob.glob(os.path.join(a.output, "checkpoint-*")):
            shutil.rmtree(c)
    with open(os.path.join(a.output, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = None
    with open(os.path.join(a.output, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "ede_code": ede_code, "git_commit": commit,
                   "torch": torch.__version__, "transformers": transformers.__version__,
                   "n_train": len(train_ds), "n_dev": len(dev_ds),
                   "resumed_from_step": step, **progress.timing()}, f, indent=2, ensure_ascii=False)
    print("[ok] Mô hình ->", out)


if __name__ == "__main__":
    main()
