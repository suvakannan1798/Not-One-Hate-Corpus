# NOT ONE HATE CORPUS: LGBTQ+ Hate/Support comment analysis: code, data and results

This repository contains the dataset, all analysis code, and every computed result: the main descriptive and NLP analysis (report Parts 1–16) and the frozen sentence-encoder benchmark (report Parts 17–22). All paths are relative to this folder.

## Folder layout

| Path | Contents |
|---|---|
| `data/` | Input data and derived label files (see below) |
| `main_analysis/` | Main analysis notebook and transformer-inference script |
| `frozen_encoders/` | Frozen sentence-encoder benchmark scripts |
| `results/main_analysis/` | Outputs of the main notebook: tables, figures, statistics workbook |
| `results/frozen_encoders/` | Outputs of the benchmark: tables, figures, JSON results, workbook, MPNet predictions |
| `requirements.txt` | Python packages for both parts |

## Data (`data/`)

| File | Description |
|---|---|
| `enriched_dataset.xlsx` | Full dataset with 61 columns, sheet `enriched`. Used by the frozen-encoder benchmark. |
| `main_dataset.xlsx` | The 31,604-comment dataset workbook used by the main notebook (sheet 1). |
| `split_seed42.csv` | `comment_id, split` for every comment: train (25,283), dev (3,160), test (3,161). Created by stratified 80/10/10 split on `validity`, seed 42. |
| `error_categories_mpnet.csv` | `comment_id, category_no` for the 100 sampled MPNet Task B errors. |
| `error_category_codebook.csv` | Names of the nine error categories (`category_no, category`). |

## Main analysis (`main_analysis/`, results in `results/main_analysis/`)

**`analysis_notebook.ipynb`** — the main reproducible notebook, Parts 1–16. It has 33 code cells. Its first code cell writes `infer.py`, and it reads the workbook from the `DATA_XLSX` environment variable (default `data.xlsx`). It writes to `out/`, which is not included here; the copies in `results/main_analysis/` come from the run that produced the report.

What each part covers:
- Parts 1–2: dataset profile, column types, label frequencies, validity and annotation-consistency checks, text flags and language detection.
- Parts 3–7: sentiment distribution, validity, topic, target category, and their cross-tabulations with sentiment.
- Parts 8–11: comment types, length statistics, word and n-gram frequencies, distinctive and identity terms, and vocabulary richness.
- Parts 12–13: polarity scores from VADER, TextBlob and RoBERTa, emotion scores (GoEmotions), correlations, model-versus-label agreement and disagreement cases.
- Part 14: statistical tests.
- Part 15: multi-label co-occurrence, Jaccard, phi, lift and network edges.
- Part 16: exploratory semantic analysis (embedding similarity, UMAP/PCA, k-means, NMF topics, cross-validated baselines).

**`infer.py`** — transformer inference, called by the notebook. It runs `cardiffnlp/twitter-roberta-base-sentiment-latest` (sentiment) and `SamLowe/roberta-base-go_emotions` (emotion), then encodes comments with `sentence-transformers/all-MiniLM-L6-v2`. Inputs are read from `raw.pkl`; outputs are `roberta.pkl`, `emotion.pkl` and `emb.npy`. Expect about 50 minutes on 2 CPU cores.

**`results/main_analysis/tables/`** — 92 CSV tables, named by part: `P1_*` to `P16_*`. Examples: `P3_sentiment_distribution.csv`, `P12_scores_by_sentiment.csv`, `P13_model_comparison.csv`, `P14_statistical_tests_ALL.csv`, `P15_characteristic_cooc_phi.csv`, `P16_kmeans_clusters_profile.csv`.

**`results/main_analysis/figures/`** — 68 PNG figures at 300 dpi, `fig01a` to `fig17f`, grouped by part in the same way (for example `fig12*` for word frequencies and `fig14*` for model comparison).

**`results/main_analysis/statistical_tables.xlsx`** — all main-analysis tables in one workbook (93 sheets).

## Frozen sentence-encoder benchmark (`frozen_encoders/`, results in `results/frozen_encoders/`)

Run from inside `frozen_encoders/`:

    pip install -r ../requirements.txt
    python -m spacy download en_core_web_sm
    python run_all.py

`run_all.py` runs the steps below in order. It skips `make_split.py` if `data/split_seed42.csv` already exists.

| Script | What it does | Writes |
|---|---|---|
| `config.py` | Paths, encoder names, seed, hyper-parameter grids, error-sample size and seed | — |
| `common.py` | Data loading, task labels (Task A: 3-class stance; Task B: 4-class stance with OFFENSIVE merged into HATE; Task C: 19 rhetorical types; Task D: 7 targets), slur masking, spelling normalisation, identity-term substitution, bootstrap | — |
| `make_split.py` | Stratified 80/10/10 split, seed 42 | `data/split_seed42.csv` |
| `svm_baseline.py` | TF-IDF (word 1–2 grams + character 2–5 grams) with linear SVM, Tasks A–D, bootstrap CIs, robustness, identity substitution, Task B confusion and counter-speech diagnostics | `res_svm.json`, `svm_preds.pkl` |
| `embed.py <encoder>` | Frozen embeddings for MiniLM, bge-small or MPNet, for train, dev, test, and perturbed test sets | `embeddings/` |
| `encoder_eval.py <encoder>` | Logistic-regression heads with C chosen on dev, per-label thresholds for Tasks C and D, paired bootstrap against the SVM, robustness and identity checks | `res_<encoder>.json`, `predB_<encoder>.npy` |
| `error_analysis.py` | Draws 100 MPNet Task B errors (random seed 0) and joins them to the category codes | `tables/E9_*`, `E9b_*`, `E9c_*` |
| `pii_scan.py` | Pattern scan (email, URL, handles, phone, IP, street address) and spaCy named-entity counts | `pii.json` |
| `build_tables.py` | Assembles Tables E1–E11 | `tables/*.csv`, `Frozen_Encoder_Analysis_Tables.xlsx` |
| `build_figures.py` | Draws Figures 67–73 | `figures/*.png` |

Encoders: `all-MiniLM-L6-v2`, `bge-small-en-v1.5` and `all-mpnet-base-v2`. All three go through the same scripts.

### Results in `results/frozen_encoders/`
- `tables/E1_main_results.csv` — macro-F1 with bootstrap CI for SVM and all three encoders, Tasks A–D, with C and paired differences from SVM.
- `tables/E2_taskB_per_class_F1.csv`, `E3_taskB_confusion.csv`, `E4_counter_speech_errors.csv` — Task B per-class results, confusion matrices and counter-speech errors.
- `tables/E5_taskC_per_type.csv`, `E6_taskD_per_target.csv` — per-type and per-target precision, recall and F1.
- `tables/E7_robustness_macroF1.csv` — Tasks A and B under slur masking and spelling normalisation.
- `tables/E8_identity_swap_pct_pred_negative.csv` — share of identity-substituted comments predicted NEGATIVE.
- `tables/E9_error_categories_MPNet_taskB.csv`, `E9b_error_confusion_MPNet.csv`, `E9c_error_sample_ids_categories.csv` — the 100 sampled MPNet errors with categories, and their confusion counts.
- `tables/E10_split_composition_by_validity.csv`, `E10b_split_by_sentiment.csv` — split sizes.
- `tables/E11_pii_scan_summary.csv` — personal-information scan counts.
- `Frozen_Encoder_Analysis_Tables.xlsx` — all E-tables in one workbook.
- `figures/fig67` to `fig73` — encoder versus SVM macro-F1, Task B confusion matrices, Task C and D per-label F1, robustness, identity swap, and MPNet error categories.
- `res_svm.json` — full SVM baseline results for Tasks A–D, with bootstrap intervals, per-label scores, robustness, identity-swap and Task B diagnostics. Produced by `svm_baseline.py` and re-run for this package.
- `svm_preds.pkl` — SVM test predictions for each task, read by `encoder_eval.py` for the paired comparisons. Produced by `svm_baseline.py`.
- `res_all-MiniLM-L6-v2.json`, `res_bge-small-en-v1.5.json`, `res_all-mpnet-base-v2.json` — the full results for each encoder, including per-class scores and confusion matrices. These are the earlier outputs.
- `perlabel.json` — per-label SVM results from the earlier per-label run. The same per-label values are in `res_svm.json`.
- `pii.json` — full personal-information scan output, including the top person-name strings.
- `predB_all-mpnet-base-v2.npy` — the 3,161 MPNet Task B test predictions, used by `error_analysis.py`.
