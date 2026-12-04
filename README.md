<div align="center">

# Ede–Vietnamese Machine Translation

**Low-resource neural machine translation for Ede (Rade) via transfer learning on NLLB-200 with a proxy language code**

PIISE Research Program — Board B (Research Idea) | Pho Thong Nang Khieu (PTNK), VNU-HCM | Sep–Oct 2026

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![Base Model](https://img.shields.io/badge/Base%20Model-NLLB--200%20distilled%20600M-0467DF?style=flat-square)](https://huggingface.co/facebook/nllb-200-distilled-600M)
[![SacreBLEU (v0 PoC)](https://img.shields.io/badge/SacreBLEU%20%28v0%20in--sample%2C%2015%20sents%29-12.46-16A34A?style=flat-square)](#4-key-results--benchmarks)
[![Val Loss (v0 PoC)](https://img.shields.io/badge/Validation%20Loss%20%28v0%29-4.709%20%E2%86%92%202.888-2563EB?style=flat-square)](#42-v0-loss-trajectory)
[![Status](https://img.shields.io/badge/Status-v0%20PoC%20%7C%20v1%20Rigorous%20Pipeline-F59E0B?style=flat-square)](#7-scope-limitations--caveats)

[📄 Research Proposal (VI)](./docs/Research_Proposal.pdf) • [🖼️ Poster (VI)](./docs/Research_Poster.pdf) • [📈 v0 Loss Curves](./results/training_validation_loss_curve.png) • [🔍 Legacy Corpus Audit](./results/legacy_audit.json)

</div>

---

## 1. Overview

Ede (Rade) is an Austronesian (Chamic) language spoken by roughly 400,000 people in the Central Highlands of Vietnam (2019 Census). It has almost no parallel text, no official language token in NLLB-200, and no commercial machine translation support. This repository documents both our **v0 Proof-of-Concept (PoC)**—built for the PIISE 2026 Research Program—and the **v1 refactored research pipeline** designed to eliminate data leakage, replace LLM-generated silver references with aligned bilingual news articles, and evaluate proxy language codes rigorously.

**Key Contributions**

1. **End-to-End Data & Alignment Pipeline:**
   * **v0 (PoC):** Scraped 281 raw Ede sentences from VOV4, normalized to Unicode NFC, paired via Gemini 1.5 Flash into 408 Ede–Vietnamese entries, and bidirectionally augmented into **816 training samples** ([`legacy/`](./legacy/)).
   * **v1 (Refactored):** Added a polite, article-grouped web scraper ([`src/scraper.py`](./src/scraper.py)), a Gale–Church + proper-noun/number anchor dynamic programming aligner ([`src/align_sentences.py`](./src/align_sentences.py)) to harvest real human-translated news pairs, and a leakage-free group-splitting pipeline ([`src/make_splits.py`](./src/make_splits.py)).
2. **Proxy-Language Transfer Learning & Tag Verification:** Since Ede lacks a native NLLB token, Indonesian (`ind_Latn`, a related Latin-script Austronesian language) serves as the source proxy alongside Vietnamese (`vie_Latn`) when fine-tuning `facebook/nllb-200-distilled-600M`. In v1, [`src/check_lang_tags.py`](./src/check_lang_tags.py) explicitly verifies target language token attachment (`tgt_lang`) and [`src/run_ablation.py`](./src/run_ablation.py) benchmarks proxy codes across multiple seeds.
3. **Memory-Bounded Training Recipe:** Per-device batch size 1 with 8 gradient accumulation steps (`fp16`, gradient checkpointing, max length 128–256) fine-tunes the 600M-parameter encoder–decoder on a single Google Colab T4 GPU (16 GB VRAM).
4. **Transparent Auditing & Bootstrap Evaluation:** In v0, validation loss dropped from `4.709` to `2.888` over 328 steps and in-sample SacreBLEU reached **12.46 / 100** on the first 15 corpus sentences. Automated auditing ([`src/prepare_legacy.py`](./src/prepare_legacy.py)) uncovered critical methodological flaws in v0 (sample-level leakage, target-tag misconfiguration, and unverified dictionary rows), motivating the v1 evaluation harness ([`src/eval_mt.py`](./src/eval_mt.py)) with SacreBLEU + chrF++ and 95% bootstrap confidence intervals.

> **Scope.** While the PIISE proposal outlines a multimodal system (Text-to-Text + VITS Text-to-Speech), this repository implements the **Text-to-Text NMT pipeline and Gradio interface**. VITS speech synthesis remains planned for Phase 3 (§7).

---

## 2. System Architecture

```text
   VOV4 Ede & Vietnamese News Articles (public)
                  |
                  v
+-----------------------------------+
| 1. Polite Web Scraping            |  src/scraper.py (robots.txt, rate-limited)
|    URL lists -> per-article sents |  get_text(" ") prevents word-joining bugs
+-----------------+-----------------+
                  | article_id, url, sent_idx, text (NFC)
                  v
+-----------------------------------+
| 2. Sentence Alignment / Audit     |  v1: src/align_sentences.py (Gale-Church + anchors)
|    & Legacy Corpus Diagnostics    |  v0: src/prepare_legacy.py -> results/legacy_audit.json
+-----------------+-----------------+
                  | verified parallel pairs (text_ede, text_vi, doc_id)
                  v
+-----------------------------------+
| 3. Leakage-Free Group Splitting   |  src/make_splits.py (grouped by doc_id)
|    Deduplication & Length Filter  |  -> data/splits/{train,dev,test}.csv
+-----------------+-----------------+
                  | train / dev / test (single direction stored)
                  v
+-----------------------------------+
| 4. Bidirectional Fine-Tuning      |  src/train.py + configs/*.yaml
|    NLLB-200-distilled-600M (fp16) |  src/check_lang_tags.py verifies tgt_lang
+-----------------+-----------------+
                  | best checkpoint + log_history.json
                  v
+-----------------------------------+      +--------------------------------+
| 5. Evaluation & Proxy Ablation    |      | 6. Interactive Web Demo        |
|    src/eval_mt.py (BLEU, chrF++,  |----->|    Gradio bidirectional UI     |
|    95% bootstrap CI) & curves     |      |    (legacy notebook / script)  |
+-----------------------------------+      +----------------+---------------+
                                                            .
                                                            v   (planned, Phase 3)
                                           +--------------------------------+
                                           | 7. VITS Text-to-Speech (.wav)  |
                                           +--------------------------------+
```

---

## 3. Methodology

### 3.1 Data Collection, Auditing & Alignment

| Stage | Implementation & Findings |
| :--- | :--- |
| **v0 Scraper** | [`src/data_scraper.py`](./src/data_scraper.py) fetched 22 curated VOV4 Ede URLs (`vov4.vov.vn/ede`), splitting `<p>` tags into sentences (>30 chars) and yielding **281 raw sentences** (`data/raw/ede_raw_from_scraper.csv`). |
| **v0 Corpus & Audit** | Gemini 1.5 Flash generated structured JSON Vietnamese translations for the 281 scraped sentences plus 127 additional entries (**408 rows total**, `10,142` Ede tokens, `1,043` unique types). Running [`src/prepare_legacy.py`](./src/prepare_legacy.py) produced [`results/legacy_audit.json`](./results/legacy_audit.json), revealing: **(a)** 98 of the 127 unverified rows are $\le 5$ words (dictionary-style glosses rather than full sentences); **(b)** 11 duplicate Ede strings had conflicting Vietnamese translations; and **(c)** `get_text(strip=True)` caused minor word-merging artifacts (e.g., `lehanăn` $\rightarrow$ `leh anăn`), now auto-cleaned via `fix_known_artifacts`. |
| **v1 Polite Scraper** | [`src/scraper.py`](./src/scraper.py) replaces the v0 scraper. It enforces `robots.txt`, configurable request delays, explicit research `User-Agent` headers, `get_text(" ", strip=True)` to preserve inline tag spacing, and exports `article_id, url, sent_idx, text, fetched_at`. |
| **v1 Sentence Aligner** | [`src/align_sentences.py`](./src/align_sentences.py) aligns parallel Ede and Vietnamese VOV4 articles (`data/sources/url_pairs.csv`) using Gale–Church character-length dynamic programming (`1-1`, `1-0`, `0-1`, `2-1`, `1-2`, `2-2` beads) boosted by shared **anchors** (numbers and accent-stripped proper nouns). High-cost beads (`cost > 4.0`) are flagged with `needs_review=True` for human verification. |
| **Unicode Normalization** | All scripts apply `unicodedata.normalize("NFC", text)` to standardize Ede diacritics and special characters (`ê`, `ô`, `ơ`, `ư`, `ƀ`, `č`, `đ`, `ñ`, `ğ`). |

### 3.2 Group-Based Data Splitting (Anti-Leakage Protocol)

To fix the sample-level leakage present in v0, [`src/make_splits.py`](./src/make_splits.py) enforces four strict rules when generating `data/splits/{train,dev,test}.csv`:

1. **Document-level grouping:** Sentences sharing a `doc_id` (or contiguous 13-sentence article blocks for legacy data) never cross split boundaries.
2. **Quality gating for evaluation:** Only verified scraped sentences (`source == "scraped_vov4"`) with $\ge 6$ Ede words are eligible for `dev` and `test`.
3. **Single-direction storage:** Each pair is stored once; bidirectional swapping (`ede2vi` and `vi2ede`) occurs dynamically inside the training loop so a pair never appears in `train` in one direction and `dev`/`test` in the reverse direction.
4. **Exact deduplication:** Duplicate Ede keys are dropped prior to splitting, and any training sentence overlapping with `dev`/`test` keys is purged.

### 3.3 Proxy Language Code & Tokenizer Tag Fix

NLLB-200 supports 200 languages but has no token for Ede. A zero-shot CPU probe confirmed that NLLB's SentencePiece tokenizer segments Ede characters without `<unk>` corruption, though the untuned model copies its input nearly verbatim (`Klei čih pioh hriăm ti hră` $\rightarrow$ `Clei čih pioh hriăm ti hră`). We assign Indonesian (`ind_Latn`, a Latin-script Austronesian relative) as the Ede proxy and `vie_Latn` as Vietnamese.

* **Critical Tag Fix (`src/check_lang_tags.py`):** In the legacy v0 notebook, only `tokenizer.src_lang` was updated per direction while `tgt_lang` remained unset, causing target labels to carry the source language prefix during bidirectional training. The v1 pipeline explicitly initializes both `src_lang` and `tgt_lang` and forces `forced_bos_token_id` to the true target language token during generation.
* **Proxy Ablation (`src/run_ablation.py`):** Evaluates candidate proxy codes (`configs/ablation_proxy.yaml`) across multiple random seeds on `dev.csv` before touching `test.csv`.

### 3.4 Training Configuration

| Hyperparameter | v0 PoC (Legacy Notebook) | v1 Pipeline (`configs/*.yaml`) |
| :--- | :--- | :--- |
| Base model | `facebook/nllb-200-distilled-600M` | `facebook/nllb-200-distilled-600M` |
| Language codes | `ind_Latn` $\leftrightarrow$ `vie_Latn` | `ind_Latn` (and ablation proxies) $\leftrightarrow$ `vie_Latn` |
| Optimizer & LR | AdamW, $\text{lr} = 5 \times 10^{-5}$, weight decay $0.01$ | AdamW, configurable via `configs/` |
| Precision & Memory | `fp16`, gradient checkpointing, `max_length = 128` | `fp16`, gradient checkpointing, `max_length = 256` |
| Effective batch size | $1 \times 8\text{ grad accum} = 8$ | Configured per GPU budget (effective batch $\ge 8$) |
| Data split | 816 bidirectional samples, random 80/20 split (652 / 164) | Group-split by `doc_id` (`train` / `dev` / `test`) |
| Hardware | Google Colab, NVIDIA T4 (16 GB VRAM) | Google Colab T4 / local CUDA GPU ($\ge 16$ GB VRAM) |

Training minimizes token-level cross-entropy loss:

$$
\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T}\log p_{\theta}\left(y_t \mid y_{\lt t}, x\right)
$$

### 3.5 Evaluation Metrics

[`src/eval_mt.py`](./src/eval_mt.py) evaluates models in both `ede2vi` and `vi2ede` directions using corpus **SacreBLEU** and **chrF++** (`CHRF(word_order=2)`), reporting **95% confidence intervals** via 1,000-resample paired bootstrap (`--bootstrap 1000`), alongside a deterministic `copy` baseline and untuned `zero-shot` NLLB-200 baseline.

$$\text{BLEU} = BP \cdot \exp\left(\sum_{n=1}^{N} w_n \ln p_n\right), \qquad BP = \begin{cases} 1, & c > r \\ e^{1 - r/c}, & c \le r \end{cases}$$

---

## 4. Key Results & Benchmarks

### 4.1 Historical v0 Training Runs

| Run | Training Data | Epochs / Steps | Validation Loss | SacreBLEU |
| :--- | :--- | :---: | :--- | :---: |
| Zero-shot (untuned) | — | — | — | Not quantified (copies input) |
| **Stage 1 — Pilot (v0)** | 30 sentences | 10 epochs | `3.883` (ep 1) $\rightarrow$ min `3.704` (ep 3) $\rightarrow$ `3.843` (ep 10) | `9.39` *(logged 4 Oct 2026)* |
| **Stage 2 — Scaled (v0)** | 408 pairs $\rightarrow$ 816 samples | 4 epochs / 328 steps | **`4.709` (step 10) $\rightarrow$ `2.888` (step 328)** | **`12.46`** *(first 15 corpus sents, in-sample)* |

> **Methodological Caveat on v0 Scores:** The Stage 2 SacreBLEU score of `12.46` was evaluated on IDs 001–015 of `ede_vi_parallel_corpus.csv`, which were not held out from the random 80/20 sample split. Thus, `12.46` reflects in-sample fit rather than true out-of-sample generalization. Clean held-out benchmarks on `data/splits/test.csv` are tracked in `results/` via `src/eval_mt.py`.

### 4.2 v0 Loss Trajectory (Stage 2)

| Step | Training Loss (as logged) | Training Loss $\div 8$ *(derived)* | Validation Loss |
| :---: | :---: | :---: | :---: |
| 10 | 46.81 | 5.85 | 4.709 |
| 50 | 30.59 | 3.82 | 3.570 |
| 100 | 26.57 | 3.32 | 3.218 |
| 150 | 24.33 | 3.04 | 3.052 |
| 200 | 21.61 | 2.70 | 2.964 |
| 250 | 21.39 | 2.67 | 2.910 |
| 300 | 21.56 | 2.69 | 2.893 |
| 328 | 21.09 | 2.64 | 2.888 |

**Scale Note:** In the legacy Hugging Face Trainer run, logged training loss was accumulated across the 8 gradient accumulation micro-steps (`~8x` validation loss). The derived `÷ 8` column normalizes the scale for comparison. [`src/plot_curves.py`](./src/plot_curves.py) fixes this in v1 by plotting unscaled per-epoch `loss` and `eval_loss` directly from `log_history.json`.

### 4.3 Qualitative Analysis (v0 Stage 2 Model, Ede $\rightarrow$ Vietnamese)

| Ede Source | v0 Model Output | Human Reference |
| :--- | :--- | :--- |
| *Mâo dŭm mnuih ƀuôn sang amâo thâo dlăng, thâo čih klei yuăn.* | Trong đó, các nhà đầu tư đã xác định cách xử lý các vấn đề, giải quyết các vấn đề. | Một số người dân không biết lái xe, cũng không biết các quy tắc giao thông. |
| *Ară anei hlăm wăl anôk mnia mblei snăn hbâo pruê snăn djăp anôk, djăp mta* | Các cơ sở đã xác định cách thức sử dụng thuốc theo quy định của cơ sở và cơ sở. | Hiện nay trên thị trường, phân bón được bày bán ở khắp nơi với đủ mọi chủng loại. |

While the v0 model produces fluent Vietnamese syntax and captures isolated agricultural keywords (e.g., *sầu riêng*, *cà phê*, *cây trồng*), sentence-level semantic adequacy remains low with neural repetition loops (*"các vấn đề… các vấn đề"*), motivating the v1 alignment and tag-verification upgrades.

---

## 5. Repository Structure

```text
PIISE_Ede_Vietnamese_Multimodal_NMT/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── configs/                                    # Training & proxy ablation YAML configs
│   └── ablation_proxy.yaml
├── data/
│   ├── raw/
│   │   └── ede_raw_from_scraper.csv            # 281 scraped Ede sentences (v0)
│   ├── processed/
│   │   └── ede_vi_parallel_corpus.csv          # 408 Ede–Vietnamese pairs (v0)
│   ├── legacy/                                 # Archived v0 dataset inputs
│   ├── sources/                                # URL lists & bilingual article URL pairs
│   ├── aligned/                                # Audited v0 & Gale-Church aligned v1 CSVs
│   └── splits/                                 # Leakage-free train/dev/test splits
├── src/
│   ├── scraper.py                              # v1 polite, article-grouped web scraper
│   ├── align_sentences.py                      # Gale-Church + anchor sentence aligner
│   ├── prepare_legacy.py                       # Audits & annotates legacy 408-row corpus
│   ├── make_splits.py                          # Document-grouped anti-leakage splitter
│   ├── check_lang_tags.py                      # Verifies NLLB src_lang/tgt_lang tokens
│   ├── eval_mt.py                              # SacreBLEU + chrF++ with 95% bootstrap CI
│   ├── run_ablation.py                         # Multi-seed proxy language ablation runner
│   ├── plot_curves.py                          # v1 loss plotter from log_history.json
│   ├── data_scraper.py                         # v0 VOV4 scraper (22 curated URLs)
│   └── plot_training_curves.py                 # v0 static step-level loss plotter
├── legacy/
│   └── nllb200_ede_vi_finetune.ipynb           # Archived v0 Colab fine-tuning & Gradio notebook
├── results/
│   ├── legacy_audit.json                       # Automated quality report on v0 corpus
│   └── training_validation_loss_curve.png      # v0 training/validation loss curves
└── docs/
    ├── Research_Proposal.pdf                   # PIISE research proposal (Vietnamese)
    └── Research_Poster.pdf                     # PIISE research poster (Vietnamese)
```

*Model checkpoints (`runs/`) are excluded via `.gitignore` due to GitHub file-size limits (~2.4 GB per 600M checkpoint).*

---

## 6. Installation & Reproducibility

### 6.1 Environment Setup

```bash
git clone https://github.com/lenghiemgiaphu/PIISE_Ede_Vietnamese_Multimodal_NMT.git
cd PIISE_Ede_Vietnamese_Multimodal_NMT
pip install -r requirements.txt
```

Training and GPU inference require a CUDA GPU with at least **16 GB VRAM** (e.g., Google Colab T4). CPU environments can run data preparation, sentence alignment, language-tag checks, and `copy` baseline evaluations.

### 6.2 Running the v1 Research Pipeline

1. **Audit Legacy Data & Generate Leakage-Free Splits:**
   ```bash
   python src/prepare_legacy.py
   python src/make_splits.py --input data/aligned/legacy_v0_annotated.csv
   ```
   Outputs `results/legacy_audit.json` and `data/splits/{train,dev,test}.csv` along with `split_report.json`.

2. **Scrape & Align New Bilingual VOV4 Articles (Optional Expansion):**
   ```bash
   python src/scraper.py --urls data/sources/ede_urls_v0.txt --out data/raw/ede_sentences.csv --contact your@email.com
   python src/align_sentences.py --ede data/raw/ede_sentences.csv --vi data/raw/vi_sentences.csv --pairs data/sources/url_pairs.csv --out data/aligned/aligned_v1.csv
   ```
   Manually inspect rows flagged with `needs_review == True` before merging into splits.

3. **Verify NLLB Language Tag Behavior:**
   ```bash
   python src/check_lang_tags.py
   ```

4. **Evaluate Baselines & Fine-Tuned Checkpoints (Dev Set First):**
   ```bash
   # Deterministic copy baseline (CPU)
   python src/eval_mt.py --baseline copy --data data/splits/dev.csv --direction ede2vi --out results/copy_dev_ede2vi

   # Zero-shot NLLB-200 baseline
   python src/eval_mt.py --model facebook/nllb-200-distilled-600M --data data/splits/dev.csv --direction ede2vi --ede-code ind_Latn --out results/zeroshot_dev_ede2vi

   # Fine-tuned checkpoint
   python src/eval_mt.py --model runs/ind_s1/best --data data/splits/dev.csv --direction ede2vi --out results/ind_s1_dev_ede2vi
   ```
   *(Discipline rule: use `data/splits/dev.csv` during hyperparameter tuning and proxy selection; evaluate `data/splits/test.csv` once on the final model.)*

5. **Run Multi-Seed Proxy Ablation & Plot Training Curves:**
   ```bash
   python src/run_ablation.py --config configs/ablation_proxy.yaml
   python src/plot_curves.py --run runs/ind_s1 --out results/ind_s1_loss.png
   ```

### 6.3 Reproducing the Archived v0 Notebook

To reproduce the original PIISE submission artifacts, open `legacy/nllb200_ede_vi_finetune.ipynb` in Google Colab (T4 GPU runtime), upload `data/processed/ede_vi_parallel_corpus.csv`, and run the cells sequentially. To regenerate the v0 static curve:

```bash
python src/plot_training_curves.py
```

### 6.4 Data & Copyright Notice

Ede and Vietnamese news texts originate from publicly accessible VOV4 broadcasts and are used strictly for **non-commercial academic research**; all rights remain with the original publisher. The MIT License applies exclusively to the **source code** in this repository.

---

## 7. Scope, Limitations & Roadmap

1. **Small Corpus & Silver Labels in v0:** The legacy corpus contains 408 entries (310 sentences $>5$ words and 98 short dictionary entries) with Gemini-assisted Vietnamese translations. Native-speaker human verification of aligned VOV4 pairs is ongoing.
2. **In-Sample v0 Metrics:** v0 validation loss and BLEU (`12.46`) suffered from bidirectional sample-level split leakage and missing `tgt_lang` tags. All v1 experiments enforce document-level splits (`src/make_splits.py`) and verified target tags (`src/check_lang_tags.py`).
3. **Sentence-Level Adequacy:** Under 408 pairs, fine-tuned outputs exhibit lexical acquisition without reliable syntactic fidelity (§4.3).
4. **Unimplemented Modalities:** VITS speech synthesis and field evaluations with native Ede speakers in Đắk Lắk are not yet implemented.

**Development Roadmap**

| Phase | Planned Milestones | Target |
| :--- | :--- | :--- |
| **Phase 2 — Corpus Expansion & Ablation** | Complete human review of `aligned_v1.csv` from VOV4 and Báo Đắk Lắk (3,000–5,000 verified pairs); run multi-seed proxy ablations (`ind_Latn`, `zsm_Latn`, etc.) on `dev.csv` | Held-out `test.csv` BLEU > 25 |
| **Phase 3 — Multimodal Integration** | Train VITS end-to-end Text-to-Speech on native Ede audio; deploy unified Text + Speech web/mobile interface | End-to-end bilingual speech demo |
| **Phase 4 — Field Evaluation** | Conduct usability and translation quality trials with native speakers in Đắk Lắk | Native speaker MOS > 4.0 |

---

## 8. Team, AI Disclosure & Citation

**Authors** — Grade 11 Mathematics, High School for the Gifted (PTNK), Vietnam National University Ho Chi Minh City (VNU-HCM). Independent student research project (no faculty advisor).

* **Lê Nghiêm Gia Phú (Lead Author):** Designed and implemented the scraping, sentence alignment, anti-leakage splitting, training, and evaluation pipelines; ran Colab GPU experiments; surveyed low-resource NMT literature.
* **Trần Hưng Phát:** Collected and manually verified Ede data, implemented Unicode NFC preprocessing, built the Gradio web demo, and co-edited the research proposal and poster.

**AI & Digital-Tool Disclosure** (submitted with the PIISE dossier)

| Tool | Purpose | Human Verification |
| :--- | :--- | :--- |
| Google Gemini API (`gemini-1.5-flash`) | Initial v0 Ede–Vietnamese JSON/CSV silver labeling | Manually cross-checked by the team for semantic and font accuracy; audited via `prepare_legacy.py` |
| ChatGPT-4o / Claude 3.5 | Python engineering assistance (scraping, alignment, debugging) and structural editing | All code reviewed, tested, and executed directly by the authors |
| Google Colab (T4) & Hugging Face | GPU compute, pretrained `NLLB-200` weights, and `transformers` / `sacrebleu` libraries | Metrics logged directly and outputs qualitatively inspected |

**References**

* NLLB Team, Costa-jussà, M. R., et al. *No Language Left Behind: Scaling Human-Centered Machine Translation.* arXiv:2207.04672, 2022.
* Gale, W. A., & Church, K. W. *A Program for Aligning Sentences in Bilingual Corpora.* Computational Linguistics, 19(1), 75–102, 1993.
* Popović, M. *chrF++: words helping character n-grams.* WMT 2017.
* Post, M. *A Call for Clarity in Reporting BLEU Scores.* WMT 2018 (SacreBLEU).
* Kim, J., Kong, J., & Son, J. *Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech (VITS).* ICML 2021.

**Citation**

```bibtex
@techreport{piise2026_ede_vi_nmt,
  title       = {Research and Development of a Multimodal Ede--Vietnamese Bilingual Machine Translation System (Text-to-Text \& Text-to-Speech) for Communication Support and Cultural Preservation},
  author      = {Le, Nghiem Gia Phu and Tran, Hung Phat},
  institution = {High School for the Gifted, Vietnam National University Ho Chi Minh City (VNU-HCM)},
  year        = {2026},
  month       = {October},
  note        = {PIISE Research Program, Board B (Research Idea)}
}
```

---

## 9. License

Source code is released under the **MIT License** (see [`LICENSE`](./LICENSE)). Datasets and proposal documents are subject to the copyright notice in §6.4.
