# Ê Đê–Vietnamese NMT: how much of the score is leakage?

Low-resource machine translation for Ê Đê (Rhade), and an audit of how train/test leakage changes scores and system rankings.

**Author:** Lê Nghiêm Gia Phú, Grade 11 Mathematics, High School for the Gifted (PTNK), VNU-HCM.
**Status (24 Dec 2026):** exploratory results on simple baselines. No fine-tuned NLLB result yet.

![Leakage results](results/leak.png)

## Findings so far

Data: [NIRVLab/rhade-vietnamese-mt](https://huggingface.co/datasets/NIRVLab/rhade-vietnamese-mt), 17,092 pairs. A test sentence
is *contaminated* if a training sentence is at least 0.5 similar to it on either side (Jaccard over character 4-grams).

| Question | Result |
|---|---|
| How many published test sentences are contaminated? | 38.7% if either side counts; 16.3% if both sides must resemble the same training pair (25.3% and 20.1% for sentences of 5+ words) |
| Can this be predicted before splitting? | Yes. A closed-form expression gives 40.2%; simulation gives 40.3 ± 1.3% |
| Does the split change which system looks better? | Vietnamese→Ê Đê: the word table is clearly better on leak-free splits (5 of 5 seeds); on random splits the translation memory scores higher in 5 of 5, but the 95% interval of its lead includes zero in 4. Ê Đê→Vietnamese: no change of order |
| Is that shift caused by leakage or by different test sentences? | Mostly leakage. Same test sentences, same training size, near-duplicates removed from training: 4.9 of the 6.6-point shift. At a stricter similarity threshold (0.7) the order does not change |
| What does one leaked near-duplicate buy? | +24.8 chrF++ for a translation memory, +0.5 for a word table (same test set, same training size) |

Limits: three toy systems, one corpus for scores, seeds that resample the same corpus, machine-assigned source labels that nobody
has checked by hand. In the paired experiment, whose test set holds only sentences that have a near-duplicate, the ranking does *not* flip.
That leakage inflates MT scores is already known (AfroMT 2021; Toutou et al. 2026); this project does not claim it as new.
Full numbers: [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md).

**About v0.** The earlier BLEU score in [`legacy/`](legacy/) was measured on training sentences, against references written by
Gemini. It is not a valid result.

## Reproduce

```bash
pip install -r requirements.txt
python src/fetch_nirvlab.py        # add --api if pyarrow is unavailable
python src/audit_corpus.py         # results/audit_nirvlab.json, leak-free split
python src/leak_experiment.py      # results/leak_experiment.json
python src/decompose_flip.py       # results/decompose_flip.json (--tau 0.6 / 0.7 --out ... for the other two)
python src/plot_leak.py
python -m pytest tests             # RUN_SMOKE=1 also runs a tiny end-to-end training test
```

Neural experiments (GPU, not run yet):
1. Exploratory pilot, one seed, half of the usable test clusters: `notebooks/pilot_colab.ipynb`.
2. Main run on the other half, three seeds: `notebooks/colab_runner.ipynb`, section 7. Fill in [`docs/PREREG.md`](docs/PREREG.md) first.

## Layout

| Path | Content |
|---|---|
| `src/leakage.py` | similarity graph, expected contamination, leak-free split |
| `src/leak_experiment.py`, `src/run_arms.py` | paired leakage experiment: baselines on CPU, NLLB on GPU |
| `src/decompose_flip.py` | splits the change of ranking into a leakage part and a test-composition part |
| `src/pilot.py`, `src/analyze_pilot.py` | crossover pilot for NLLB and its analysis; holds back test clusters for the main run |
| `src/baselines.py`, `src/stats.py`, `src/strata.py` | baselines, cluster bootstrap and tests, source labels |
| `src/train.py`, `src/resume.py`, `src/eval_mt.py` | NLLB-200 fine-tuning (resumable) and evaluation |
| `docs/` | research log, datasheet, preregistration template, AI usage log (Vietnamese) |
| `legacy/` | the original PIISE 2026 project, kept for reference |

## Data and licence

Code: MIT. The NIRVLab corpus is CC BY-NC 4.0 and includes text owned by third parties, so this repository ships only row ids
and statistics, never its text. See [`docs/DATASHEET.md`](docs/DATASHEET.md).

## AI disclosure

Much of the code, the experiment design and the documents dated 24 Dec 2026 were produced with Claude Opus 5.6. Details:
[`docs/AI_USAGE_LOG.md`](docs/AI_USAGE_LOG.md).
