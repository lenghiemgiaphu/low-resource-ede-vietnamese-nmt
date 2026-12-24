"""Chạy trọn vòng train -> save -> eval -> compare với mô hình NLLB tí hon khởi tạo ngẫu nhiên.

Không đo chất lượng dịch, chỉ bắt lỗi API/đường ống. Cần torch, transformers, accelerate và
tokenizer NLLB trong cache; thiếu thì bỏ qua:  RUN_SMOKE=1 python -m pytest tests/test_train_smoke.py
"""
import json
import os
import sys

import pandas as pd
import pytest
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
pytestmark = pytest.mark.skipif(not os.environ.get("RUN_SMOKE"), reason="đặt RUN_SMOKE=1 để chạy")


def test_two_arms_end_to_end(tmp_path, monkeypatch):
    from transformers import AutoTokenizer, M2M100Config, M2M100ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    cfg = M2M100Config(vocab_size=256206, d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                       decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16, max_position_embeddings=256,
                       decoder_start_token_id=2, bos_token_id=0, pad_token_id=1, eos_token_id=2)
    tiny = str(tmp_path / "tiny")
    M2M100ForConditionalGeneration(cfg).save_pretrained(tiny)
    tok.save_pretrained(tiny)
    df = pd.DataFrame({"id": [f"r{i}" for i in range(12)], "text_ede": [f"Kâo hriăm hră {i}" for i in range(12)],
                       "text_vi": [f"Tôi học bài {i}" for i in range(12)], "stratum": "other", "component": range(12)})
    for arm, tr in (("clean", df[:6]), ("leaky", df[2:8])):
        d = tmp_path / "arms" / f"s1_{arm}"
        d.mkdir(parents=True)
        tr.to_csv(d / "train.csv", index=False)
        df[8:10].to_csv(d / "dev.csv", index=False)
        df[10:].to_csv(d / "test.csv", index=False)
    conf = {"base_config": "configs/base.yaml", "arms_root": (tmp_path / "arms").as_posix(),
            "output_root": (tmp_path / "runs").as_posix(), "results_root": (tmp_path / "res").as_posix(),
            "seeds": [1], "ede_code": "ind_Latn",
            "overrides": {"model_name": tiny.replace("\\", "/"), "epochs": 1, "gradient_checkpointing": False,
                          "new_lang_token": "ede_Latn"}}
    (tmp_path / "leak.yaml").write_text(yaml.safe_dump(conf), encoding="utf-8")
    # chạy trong cùng tiến trình: đỡ phải nạp torch lại cho từng bước
    import eval_mt
    import run_arms
    import train
    mains = {"train.py": train.main, "eval_mt.py": eval_mt.main}

    def in_process(script, *args):
        monkeypatch.setattr(sys, "argv", [script, *args])
        mains[os.path.basename(script)]()
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(run_arms, "run", in_process)
    monkeypatch.setattr(sys, "argv", ["run_arms.py", "--config", str(tmp_path / "leak.yaml")])
    run_arms.main()
    s = json.loads((tmp_path / "res" / "summary.json").read_text(encoding="utf-8"))
    assert s["ede2vi"]["leak_effect"]["k"] == 2
