# Analyzing Transaction Data for Fraud Prediction Using Structured Data Analytics

**Final technical report | CIS 731 • Fall 2026**  
**Team:** Genesis Joseph and Tatenda  
**Instructor:** Dr. William Hsu | **Revision:** December 15, 2026

**GitHub repository: https://github.com/genesisJoseph/cis531-731-2026_fall
**Final submission tag: https://github.com/genesisJoseph/cis531-731-2026_fall/tree/hw12-final


## 1. Project objective and executive summary

Our project investigates whether nonlinear machine learning can improve the detection of rare fraudulent transactions over a logistic regression baseline. We use the original IEEE-CIS Fraud Detection competition data, not a third-party transformed copy. The taxonomy is predictive analytics, structured/relational data (Table C, No. 5), and the primary task is binary classification of `isFraud` (0 = legitimate, 1 = fraud). The operational audience is a fraud-risk analyst deciding which model to advance for additional validation and human review, not whether to automatically decline individual payments.

The labeled dataset contains **590,540 transactions**, including **20,663 fraud cases (3.499%)**. Our final experiment uses chronologically ordered 70% training, 15% validation and 15% internal test partitions. This is distinct from the unlabeled Kaggle competition test file and from our earlier interim experiment.

| Main finding | Observed evidence |
|---|---|
| Nonlinear model comparison | Full-feature XGBoost achieved validation AP 0.5453 versus 0.4202 for unweighted logistic regression. |
| Five-fold chronological CV | LightGBM achieved AP 0.5487 ± 0.0238 and ROC-AUC 0.8888 ± 0.0092 (mean ± SD); later internal test AP was 0.4705. |
| Feature selection | Correctly ranking permutation importance identified C1, C14 and card6 as the top three features. |
| UMAP significance | Fraud-neighbor purity was 64.97% vs 42.09% expected by chance, with Monte Carlo p = 1/10,001; a frozen held-out projection also showed enrichment. |
| Earlier model uncertainty | On a separate MP10 time-held-out sample, weighted XGBoost's AP advantage over weighted LR was 0.01786 (95% CI −0.00184 to 0.03770); it was not significant after adjustment. |

**Conclusion.** The final validation experiments support advancing full-feature XGBoost as a candidate. LightGBM provides a separate time-ordered robustness experiment. The earlier held-out comparison favors XGBoost numerically but does not establish statistical superiority. High precision at the default model threshold also comes with low recall; an operational threshold and current-population validation are still necessary.

### 1.1 OSEMN plan and responsibilities

| Stage | Work and artifact |
|---|---|
| Obtain — Tatenda | Authenticate Kaggle CLI, download original CSVs, record file inventory and SHA-256 checksums (`obtain.ipynb`). |
| Scrub — Tatenda | Normalize schema, preserve missingness, join on TransactionID, and produce Silver Parquet splits (`scrub.ipynb`, `validate.ipynb`). |
| Explore — shared | Quantify imbalance, drift, missingness, cardinality, feature associations and 2-D structure (`features.ipynb`, `explain.ipynb`, `umap.ipynb`). |
| Model and Interpret — Genesis | Compare baseline classifiers, validate over time, study feature ablations, uncertainty and model limitations (`train.ipynb`, `cross_validation.ipynb`, MP10/PS11 artifacts). |

The December revisions respond to Dr. Hsu's presentation feedback: correct feature ordering and row counts, complete correlation analysis, explain and calculate a p-value, add held-out evidence and five-fold CV, and cite the statistical methods. Section 8 records the changes explicitly.

<!-- pagebreak -->

## 2. Data provenance, schema and cleaning

### 2.1 Source and edition

The IEEE Computational Intelligence Society hosted the [IEEE-CIS Fraud Detection competition](https://www.kaggle.com/competitions/ieee-fraud-detection) beginning July 15, 2019 [1]. The original acquisition notebook's Kaggle file listing records December 11, 2019 creation timestamps for the five competition CSVs. This is the precise file edition identifier available in our logs; it is separate from the team's proposal extraction date (October 11, 2026). There is no explicit dataset version number in our records. We recorded SHA-256 values for the original download rather than assuming a Hugging Face derivative is identical. The recorded training-transaction digest is malformed (62 rather than 64 hexadecimal characters); rehash the original CSV before treating provenance as fully pinned.

| Original CSV | Rows | Columns | Bytes |
|---|---:|---:|---:|
| train_transaction.csv | 590,540 | 394 | 683,351,067 |
| train_identity.csv | 144,233 | 41 | 26,529,680 |
| test_transaction.csv | 506,691 | 393 | 613,194,934 |
| test_identity.csv | 141,907 | 41 | 25,797,161 |
| Total (four tables) | 1,383,371 | — | 1,348,872,842 |

The summed row count includes identity rows, not 1.38 million distinct transactions. The four source files total about 1.349 GB (decimal); the sample submission is an additional template, not a labeled source. The source is accessed with a Kaggle token stored outside code. Provenance is recorded in the acquisition output and PS8 data card; Appendix A lists the matching original-download fingerprints. The separate competition test file has no public `isFraud` target.

### 2.2 Bronze, Silver and data quality

Original CSVs enter Bronze. Scrub uses 100,000-row CSV chunks and explicit intended types: TransactionID and TransactionDT are BIGINT, isFraud is INT, TransactionAmt and designated numeric measurements are DOUBLE, and other attributes use string handling. Identity names such as `id-24` are normalized to `id_24`. Temporary Parquet chunks are combined; transaction rows are left-joined against identity rows in 50,000-row batches on TransactionID. Only 24.42% of labeled transactions have an identity-table row. A left join preserves transactions without identity information instead of silently dropping them.

The executed validation notebook found no reported nonpositive amounts, invalid labels, negative time/count/distance values, duplicate transaction IDs, or fully null columns in the checked transaction tables; both identity tables passed the duplicate-key check. The earlier PS8 data card also verifies non-null IDs and binary labels. The merged labeled table preserved exactly **590,540 rows** and contains **434 columns**. Type-conversion fallback in Scrub catches exceptions, so the intended schema is not itself proof of strict runtime typing; rejecting failed casts explicitly is a future improvement.

### 2.3 Chronological partition and leakage control

TransactionDT is an elapsed-time offset, not a calendar timestamp [1]. The final validation code verifies ordered boundaries (allowing equality), and the five-fold CV uses strict disjoint timestamp boundaries inside the training split.

| Final partition | Rows | Fraud cases | Fraud rate |
|---|---:|---:|---:|
| Training (70%) | 413,378 | 14,538 | 3.5169% |
| Validation (15%) | 88,581 | 3,042 | 3.4341% |
| Internal test (15%) | 88,581 | 3,083 | 3.4804% |

The label, TransactionID and TransactionDT are excluded from the 431 raw model features. Relative time orders evaluation but is not a predictor in the corrected feature-ranking/CV notebooks. Training categories and transformations are fitted before validation/test use. Validation supports feature/model selection; the separate internal test supports final evaluation. The PS8 70/10/20 experiment (AP 0.37945, weighted LR) is historical and is not combined with the final scores.

<!-- pagebreak -->

## 3. Exploratory analysis and feature selection

### 3.1 Imbalance, drift and missingness

The final training partition has 398,840 legitimate and 14,538 fraud records, or 27.43 legitimate transactions per fraud. Always predicting legitimate would achieve about 96.48% training accuracy while detecting no fraud. The PS8 analysis of the complete labeled period found 27 weekly cohorts with fraud rates from 1.85% to 5.06%, from 2.81% in the first week to 4.32% in the last week. This motivated time-ordered validation. Within the corrected training partition, median amounts are 75.00 for fraud vs 68.95 for legitimate. There is substantial overlap; amount alone is not an adequate classifier.

Missingness remains informative. Nine of the corrected 25 features contain no missing values. D8 has 86.41% missing, DeviceInfo 77.90%, V258 75.60%, and R_emaildomain 75.07%. Missingness varies by class:

| Feature | Missing given fraud | Missing given legitimate | Gap (pp) |
|---|---:|---:|---:|
| R_emaildomain | 45.45% | 76.15% | −30.70 |
| id_31 | 45.12% | 75.11% | −30.00 |
| V258 | 50.07% | 76.53% | −26.47 |
| addr1 | 36.76% | 10.57% | +26.18 |
| D8 | 62.31% | 87.29% | −24.98 |
| dist1 | 78.16% | 61.28% | +16.88 |

These are conditional rates, not causal effects. Card6 credit records have 6.591% fraud (n=109,361) vs 2.410% for debit (n=303,147). Tiny categories cannot justify individual risk claims. DeviceInfo has 1,546 unique values and card1 has 12,242; Kaggle treats card codes as categorical, even when represented by numbers [1]. Numeric correlation/encoding of those identifiers may be misleading.

### 3.2 Corrected permutation ranking

LightGBM [3] was fitted on all 413,378 training rows; 431 predictors, 150 trees, learning rate 0.03, maximum depth 7, seed 42. Validation-category levels are aligned to training (unseen values become missing). The rank uses mean validation AP decrease after permuting each column (five repeats) [6]. The original code selected the first 25 table rows before sorting, which did not represent top importance. The corrected code sorts decreasing `importance_mean` first; it saves `feature_importance_ranked.csv` and `top_features_whitelist.json`.

| Rank | Feature | Mean AP drop | Repeat SD |
|---:|---|---:|---:|
| 1 | C1 | 0.119753 | 0.001231 |
| 2 | C14 | 0.049091 | 0.000580 |
| 3 | card6 | 0.020432 | 0.001021 |
| 4 | C13 | 0.016939 | 0.000993 |
| 5 | TransactionAmt | 0.014604 | 0.000813 |
| 6 | C11 | 0.013214 | 0.000649 |

### 3.3 Correlation and follow-through

The corrected Spark notebook tests all 171 numeric pairs among the 19 numerical whitelist features; 166 correlations are defined and 5 are undefined. Pairwise-complete observations and nonzero variances are checked before Pearson correlation. Eleven pairs exceed |r| = 0.85, all C-family counts; the strongest is C1–C11 (r=0.996929), followed by C11–C6 (r=0.993419). The full list is in `high_correlation_pairs.csv`. C1 is highly ranked despite weak direct linear correlation with the label (r=0.027449), showing why a linear association alone is insufficient. High correlations suggest redundancy but do not prove features are removable; the fold-local pruning test in Section 5 checks that empirically. The corrected percentile output places the amount 75th percentiles at 171.00 (fraud) and 125.00 (legitimate); 335.00 and 270.00 are the 90th percentiles, correcting an explanatory-note inconsistency.

<!-- pagebreak -->

## 4. Model design and final validation comparison

### 4.1 Baselines and metric choice

The final `train.ipynb` compares logistic regression (LR; max_iter=1000, seed 42) and XGBoost [2] (200 trees, depth 6, learning rate 0.05, seed 42); both are tested unweighted and with imbalance treatment. LR uses `class_weight="balanced"`. Weighted XGBoost uses `scale_pos_weight = 398840/14538 = 27.43`. The code loads serialized training-fitted preprocessors and the feature manifest from `prep.ipynb`, then only transforms validation rows. The full feature scope contains 431 raw predictors (520 transformed columns for LR; 431 for XGBoost). The 25-column whitelist scope contains 48 transformed LR columns and 25 XGBoost inputs. The train notebook confirms shapes but does not print the whitelist field names; the equality of its serialized manifest and the newly sorted whitelist must be checked in the repository before claiming the whitelist comparison used that exact revision.

Our primary metric is average precision (AP), reported as PR-AUC in notebook outputs. AP is a recall-weighted sum of threshold precisions, not trapezoidal PR area [5]. A prevalence-only baseline has AP near the positive rate (3.43% in final validation); ROC-AUC is complementary. Precision = TP/(TP+FP), recall = TP/(TP+FN), and F1 = 2PR/(P+R). Precision-recall analysis is particularly useful when positives are rare [4].

### 4.2 Final validation results

All eight configurations were trained on 413,378 rows and evaluated on the same 88,581-row validation set (3,042 positives). Precision, recall and F1 are for the fraud class at the model's default decision rule. AP and ROC-AUC use probability scores.

| Scope / model | AP | ROC-AUC | Precision | Recall | Fraud F1 |
|---|---:|---:|---:|---:|---:|
| Full LR unweighted | 0.4202 | 0.8470 | 0.7475 | 0.2452 | 0.3693 |
| Full LR weighted | 0.4129 | 0.8501 | 0.1376 | 0.7041 | 0.2303 |
| **Full XGB unweighted** | **0.5453** | **0.9017** | **0.8524** | 0.3208 | **0.4662** |
| Full XGB weighted | 0.5139 | 0.9000 | 0.2139 | 0.7114 | 0.3289 |
| Whitelist LR unweighted | 0.2539 | 0.7558 | 1.0000 | 0.0733 | 0.1366 |
| Whitelist LR weighted | 0.2363 | 0.7666 | 0.0956 | 0.6042 | 0.1651 |
| Whitelist XGB unweighted | 0.4437 | 0.8612 | 0.7945 | 0.2541 | 0.3851 |
| Whitelist XGB weighted | 0.4185 | 0.8595 | 0.1645 | 0.6723 | 0.2643 |

The larger full XGBoost feature scope has the best observed validation AP (0.5453 vs 0.4437 in the 25-feature scope). The full unweighted XGBoost outperforms full unweighted LR by 0.1251 AP on this validation period; the weighted comparison also favors XGBoost (0.5139 vs 0.4129). Weighting raises recall but lowers precision and AP for both algorithms in the full-scope comparison. This does not mean weighting is useless: it moves decisions toward catching more fraud.

| Full scope | TP | FP | FN | TN |
|---|---:|---:|---:|---:|
| LR unweighted | 746 | 252 | 2,296 | 85,287 |
| LR weighted | 2,142 | 13,421 | 900 | 72,118 |
| XGB unweighted | 976 | 169 | 2,066 | 85,370 |
| XGB weighted | 2,164 | 7,954 | 878 | 77,585 |

For example, weighting XGBoost identifies 1,188 more frauds but also generates 7,785 more false positives. A fraud department must evaluate the review queue capacity and cost of missed fraud before choosing a threshold. These are validation results, not an independent final test of selected LR/XGB models. The final notebook saves eight fitted models and `baseline_metrics.json`; a full post-revision XGB/LR held-out comparison and threshold optimization are not shown in that notebook.

<!-- pagebreak -->

## 5. Five-fold time-ordered cross-validation

### 5.1 Protocol added following presentation feedback

We added `cross_validation.ipynb` using LightGBM with the same 150-tree settings as feature ranking, all 431 predictors (31 categorical), and `TimeSeriesSplit(n_splits=5)` [7]. Unique TransactionDT values are sorted before splitting, keeping identical timestamps together. Each expanding training window precedes the next validation block; assertions enforce strict chronological order. Categories and feature-pruning rules are learned within each fold from its training rows only. The outer validation and test partitions are not used to fit the CV folds.

| Fold | Train rows | Validation rows | Fraud rate | AP | ROC-AUC |
|---:|---:|---:|---:|---:|---:|
| 1 | 69,130 | 69,611 | 2.49% | 0.5231 | 0.8965 |
| 2 | 138,741 | 68,707 | 3.92% | 0.5563 | 0.8808 |
| 3 | 207,448 | 68,446 | 4.32% | 0.5734 | 0.8839 |
| 4 | 275,894 | 68,870 | 3.58% | 0.5238 | 0.8818 |
| 5 | 344,764 | 68,614 | 4.14% | 0.5668 | 0.9008 |
| Mean ± SD | — | — | — | **0.5487 ± 0.0238** | **0.8888 ± 0.0092** |

At the 0.5 threshold, mean precision was 0.8933 ± 0.0290; recall 0.3082 ± 0.0148; macro-F1 0.7221 ± 0.0075; fraud F1 0.4579 ± 0.0153; and accuracy 0.9731 ± 0.0051. The standard deviations summarize variation over five overlapping training windows, not independent 95% confidence intervals.

### 5.2 Two follow-up tests from Explore

To determine whether the discovered patterns improve prediction, the same five folds were evaluated under three configurations:

| LightGBM experiment | Mean AP | SD | Δ AP vs A | Improved folds |
|---|---:|---:|---:|---:|
| A: All 431 features | 0.5487 | 0.0238 | — | — |
| B: Add 5 missingness flags | 0.549379 | 0.022832 | +0.000681 | 3/5 |
| C: Prune redundant C counts | 0.530108 | 0.027181 | −0.018590 | 0/5 |

B adds explicit missingness indicators for R_emaildomain, addr1, addr2, dist1 and dist2. The mean change is very small relative to the paired fold-difference SD (0.001208). This is consistent with trees already handling missing values; it is not evidence of a meaningful improvement. C drops C-family predictors greedily with |r| > 0.85, recomputing correlations on each fold's training portion. Its AP decreases in all five folds. Correlation alone is therefore not a sufficient reason to discard these features. Keep the full set for this LightGBM experiment.

### 5.3 Outer holdout check

The all-feature LightGBM configuration was fitted once on 413,378 training records, then scored on the two outer partitions:

| Period (88,581 each) | AP | ROC-AUC | Precision | Recall | Fraud F1 |
|---|---:|---:|---:|---:|---:|
| Validation (~days 120–152) | 0.5080 | 0.8848 | 0.8454 | 0.2768 | 0.4170 |
| Internal test (~days 152–182) | **0.4705** | 0.8812 | 0.8197 | 0.2832 | 0.4209 |

The latest-period AP is 0.0782 below mean CV AP. That decline is consistent with time-varying data; it does not prove a particular cause. Outer test AP remains well above its 3.4804% positive rate. The newly added CV answers the requested five-fold robustness analysis for **LightGBM**, not five-fold CV for LR or XGBoost. Results should not be contrasted as though different time periods and model protocols were identical.

<!-- pagebreak -->

## 6. UMAP structure and the p-value question

### 6.1 Method and quantitative test

UMAP (Uniform Manifold Approximation and Projection) creates a low-dimensional representation of multivariate observations [8]. The revised analysis reads the corrected 25-feature list. It deliberately retains all 14,538 fraud training transactions and randomly samples 20,000 legitimate ones (seed 42), giving 34,538 observations and 42.09% fraud. The 19 numerical inputs are median-imputed and standardized; six categorical inputs use a missing category and one-hot encoding with unseen categories ignored. The transformed sample has 812 features. UMAP uses two components, n_neighbors=15, min_dist=0.1, Euclidean distance and seed 42. This differs from the earlier PS8 nine-setting sweep on 6,000 observations.

We measure the mean fraud-neighbor purity T: for every fraud point, calculate the fraction of its 15 nearest embedding neighbors that are also fraud and average those fractions. Self-neighbors are explicitly removed. Unlike judging a scatterplot by eye, this measure gives a reproducible statistic.

**Null hypothesis (H0):** Given the sampled class counts and fixed neighbor graph, labels are exchangeable; fraud labels have no systematic neighborhood enrichment. **Alternative (H1):** fraud purity is greater than expected under randomized labels. For 10,000 shuffles, recompute T using a fixed graph, with seed 42. The one-sided Monte Carlo p-value is p = (1 + number of shuffled statistics ≥ observed T)/(10,000 + 1) [9]. Our significance level is 0.05. The plus-one correction avoids reporting an impossible p-value of zero.

| Statistic | Exploratory training sample | Held-out projection |
|---|---:|---:|
| Records (fraud / legitimate) | 34,538 (14,538 / 20,000) | 7,324 (3,083 / 4,241) |
| Fraud-neighbor purity observed | 64.9727% | 63.7215% |
| Expected purity, random labels | 42.0911% | 42.0866% |
| Maximum of 10,000 shuffles | 42.7092% | 43.2176% |
| Enrichment vs expectation | +22.88 pp | +21.63 pp |
| Monte Carlo p-value | 0.00009999 | 0.00009999 |

In both cases, no random shuffle reached the observed statistic; p = 1/10,001 ≈ 0.0001, below 0.05. Under the stated exchangeability assumption, this is evidence against random label placement. A p-value is the probability, under the null model, of observing a statistic at least as extreme as ours (estimated here by permutation). It is not the probability the null is true, model accuracy, or the probability an individual transaction is fraudulent.

### 6.2 Why we also used a held-out sample

Training purity is exploratory because feature ranking uses target labels and UMAP is fitted on the same training sample. The follow-up freezes the feature list, fitted imputer/scaler/encoder and UMAP mapping; it transforms a separately sampled internal test-period set with the same approximate fraud share. The held-out graph still shows enrichment, reducing concern that the training projection alone explains the effect.

**Interpretation and limitations.** Roughly 35% of neighbors of a training fraud point are legitimate; the clusters overlap, so UMAP is not a fraud classifier. Rebalancing to 42% fraud is for visualization and conditional comparison, not an estimate of real-world prevalence (~3.5%). Transactions from the same card/account or nearby times may be dependent, weakening label exchangeability; the very small p-values are conditional on the shuffle scheme. Group- or time-block permutations would make a stronger future test. The held-out projection is more informative than the training test but not a preregistered, independent deployment experiment. Statistical significance of UMAP enrichment is also distinct from a difference in classifier AP (Section 7).

<!-- pagebreak -->

## 7. Earlier milestones, interpretation and ethics

### 7.1 Course-project continuity

PS8 used the original data and a 70/10/20 time split: the weighted LR baseline had AP 0.37945 vs prevalence 0.03490, ROC-AUC 0.84456. The nine UMAP parameter settings were exploratory, not model tuning. Our team MP9 attempted retrieval-conditioned classification using FAISS exemplars and CPU Qwen; the recorded 50-query P@3 was 0.6533 (95% CI 0.5600–0.7400) and macro-F1 was 0.1228. At k=5 and 8, macro-F1 was 0.0. Those runs motivate reliable output parsing, not a claim that LLM retrieval improved the task. The results do not establish a manually adjudicated gold standard or complete weak-supervision requirements.

MP9 also applied the smoothing kernel [0.25, 0.5, 0.25] and adjacent differences to 10 ordered `doc_id` deciles from 50 balanced examples, not verified TransactionDT weeks. The reported mean drift was 0.0333 (95% CI −0.0056 to 0.0722). The learned 1-D kernel's test MSE was 0.0838 vs 0.0667 for last-value and 0.0474 for a simple equal-window average, on only three test targets. These results are exploratory; the ordered proxy and tiny sample cannot establish actual population drift.

### 7.2 MP10: classifier uncertainty, calibration and error slices

The individual MP10 comparison used a separate 50,000-row training sample and 20,000-row later-period advisory evaluation (3.585% fraud). Weighted LR scored AP 0.40708 (95% CI 0.36790–0.44512); XGBoost scored 0.42494 (0.38627–0.46543). The paired AP difference was **+0.01786**, 95% CI [−0.00184, 0.03770], raw p=0.0758, BH-adjusted q=0.3032 (10,000 resamples, comparison C8). At α=0.05, we do not reject equal performance. This answers the model-comparison p-value question separately from the revised UMAP test. The balanced 50-record reference set used dataset labels and is not equivalent to a natural-prevalence evaluation or independently verified human gold set. On that set, XGB macro-F1 was 0.7453 (95% CI 0.6073–0.8698); its width of 0.2625 shows substantial uncertainty. The 1,000 silver objects in MP10 were advisory.

| MP10 test slice | n | XGB AP (95% CI) | Fraud prevalence |
|---|---:|---|---:|
| Credit | 4,796 | 0.529 (0.475–0.587) | 6.59% |
| Debit / other | 15,204 | 0.345 (0.299–0.397) | 2.64% |
| Early half | 10,000 | 0.440 (0.388–0.496) | 3.31% |
| Late half | 10,000 | 0.412 (0.361–0.469) | 3.86% |

XGB's credit-vs-debit/other AP gap is 0.184; AP depends on prevalence, and these are not protected demographic groups. Isotonic calibration, fitted on validation, reduced XGB ECE (10 bins) on this natural-rate test from 0.1616 to 0.0029, but increased balanced-set ECE from 0.1671 to 0.3693. Calibration must be interpreted relative to the target population.

### 7.3 Ethics, limitations and stakeholder dashboard

PS11 provides an executed CPU dashboard using saved MP10 outputs: model AP and intervals, reliability curves, slice disparity, feature importance, and uncertainty versus sample size. The audience is a fraud-risk manager. Proposed practice: review alerts with humans, distinguish probabilities from labels, and monitor prevalence, errors and confidence over time. A score or group-level fraud rate is not an individual's culpability (ecological fallacy). Missing identity records and observed transaction selection may bias results.

Card, device, address and email-domain codes can act as quasi-identifiers. Restrict Bronze and row-level Silver, keep credentials external, and release aggregates only where permitted. A separate PS11 security test passed six synthetic parser/schema/public-field tests, but integration into the original Scrub or Qwen pipeline was not demonstrated. The project uses no Yelp/SEC or song lyrics in the audited fraud inputs. Course license_class/whitelist ID and actual retention/deletion policy remain to be confirmed; proposed retention is 30 days after grading, subject to permitted terms. No live deployment, demographic fairness certification or end-to-end LLM security is claimed.

<!-- pagebreak -->

## 8. Reproducibility, revisions and references

### 8.1 Reproduction and remaining verification

Run `obtain.ipynb` → `scrub.ipynb` → `validate.ipynb` → `features.ipynb` → `explain.ipynb` and `umap.ipynb`; rebuild `prep.ipynb` artifacts before `train.ipynb`, then run `cross_validation.ipynb`. Preserve the final splits, feature manifest, ranked CSV, model metrics, and `umap_significance.json`, `five_fold_cv_results.json` and per-fold CSVs. Seeds are 42 in the revised analysis. The six revised notebooks have saved execution outputs with no recorded error objects. The logs show local Python 3.12, LightGBM 4.7.0, UMAP 0.5.12, scikit-learn 1.9.1 and XGBoost 3.4.1 (separate Windows environment). These are observed environment details, not a unified lockfile. CPU methods are used; a digest-pinned DevContainer, MLflow run, `make verify`, CI status, serving/drift checks and 50–200-object final gold gate require repository evidence before claiming verified completion.

### 8.2 Response to presentation and proposal feedback

| Feedback / issue | Addressed in the revision |
|---|---|
| Preparation: add citations and update details | Sections 2–6 cite original source edition and method references; source table, fingerprint inventory and final row counts distinguish the full dataset from training. |
| Discussion: explain p-value | Section 6 and revised UMAP notebook include hypotheses, 10,000-shuffle p-value, effect sizes and frozen held-out test; Section 7 explains MP10's non-significant comparison. |
| Completeness: finish analysis components | Sorted top-25 selection; corrected class/missingness findings, safe 171-pair correlations and complete high-correlation list; validation notebook confirms checks. Missingness and redundancy proposals are now tested in CV. |
| Results: add five-fold CV | Section 5 and executed CV notebook show all five LightGBM folds, summary, ablations and later-period holdout. |
| Proposal: source version, taxonomy, OSEMN, validity and platform | Sections 1–4 document exact available edition, source dimensions, workflow/roles, sanity checks, label source and modeling libraries. |

The response addresses the supplied score comments and verified notebook changes; complete instructor feedback and a prior final report were not available for line-by-line comparison. GenAI assisted with draft organization and report synthesis from actual executed project artifacts; the team should include the complete prompt/response log in its GenAI audit and verify the final content. No new model result was synthesized by AI.

### References

[1] IEEE Computational Intelligence Society. *IEEE-CIS Fraud Detection*. Kaggle (2019), [competition timeline](https://www.kaggle.com/competitions/ieee-fraud-detection/overview/timeline) and [data description](https://www.kaggle.com/competitions/ieee-fraud-detection/data). Original acquisition log records the December 11, 2019 file creation dates.

[2] Chen, T., and C. Guestrin (2016). “XGBoost: A Scalable Tree Boosting System.” KDD, 785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785).

[3] Ke, G., et al. (2017). “LightGBM: A Highly Efficient Gradient Boosting Decision Tree.” NeurIPS 30. [Proceedings](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html).

[4] Saito, T., and M. Rehmsmeier (2015). “The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.” PLOS ONE 10(3), e0118432. [doi:10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432).

[5] scikit-learn. [average_precision_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html). [6] scikit-learn. [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html). [7] scikit-learn. [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).

[8] McInnes, L., J. Healy, and J. Melville (2018). “UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction.” [arXiv:1802.03426](https://arxiv.org/abs/1802.03426).

[9] Phipson, B., and G. K. Smyth (2010). “Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn.” *Statistical Applications in Genetics and Molecular Biology* 9, Article 39. [doi:10.2202/1544-6115.1585](https://doi.org/10.2202/1544-6115.1585).

**Internal evidence:** executed obtain/scrub/validate/features/explain/train/UMAP/CV notebooks; PS8 results and proposal; MP9 result JSONs; MP10 results and PS11 audit/dashboard. All final numerical tables above transcribe saved outputs (rounded as indicated).

<!-- pagebreak -->

## Appendix A. Original data fingerprints and feature ranking

The logged values below match the acquisition notebook and PS8 data card. The first digest has 62 hexadecimal characters rather than 64; it must be regenerated from the original train_transaction.csv before submission. Both identity digests were independently matched to the earlier MP9 archive. The remaining values are historic records, not a fresh hash verification of all local copies; line-ending conversions can change fingerprints.

| Original file | Recorded SHA-256 (grouped) |
|---|---|
| train_transaction.csv | 3a5c83ab6b3cc13dcabe5ffa9f522307f d5f7f7b6e6a60c32284ca6283d642 |
| train_identity.csv | b63c725d8377be90a995268d97f347c17 d456b95db45807adcf9f59cd603c37c |
| test_transaction.csv | 2a8e51f1d335a86025d2b7f45beb9b78d 0ab1edd726ef531d8b71a8a0065c011 |
| test_identity.csv | 3e5978cb13ca5e72f52babc4349ae0125 e14b87ca8bfabe952ab67bb4ff1e10b |

![Corrected validation permutation importance: top 25 features, mean AP drop with repeat standard deviation.](figures/feature_importance.png)

*Figure A1. Reconstructed from the printed ranked table in the executed features notebook. Error bars show SD over five permutations, not confidence intervals. All 25 features are sorted by decreasing mean importance.*

<!-- pagebreak -->

## Appendix B. Revised UMAP visual evidence

![Original executed UMAP projection, 34,538 training sample transactions.](figures/umap_projection.png)

*Figure B1. Corrected feature ranking, 2-D UMAP projection of 14,538 fraud and 20,000 legitimate transactions. The visualization is intentionally resampled and retains substantial class overlap. The relevant quantitative test is in Section 6.*

![Held-out UMAP permutation histogram showing observed purity and shuffled distribution.](figures/umap_heldout_permutation.png)

*Figure B2. The saved held-out permutation histogram demonstrates the separation between observed and shuffled neighborhood purity, not classifier accuracy.*

<!-- pagebreak -->

## Appendix C. Cross-validation supporting figures

![Five-fold chronological LightGBM cross-validation from the executed notebook.](figures/five_fold_cv.png)

*Figure C1. Five temporally ordered folds using only the training partition. AP stays well above the fold fraud rate; points are fold-specific measurements.*

![Measured AP for the three feature experiments across the same five folds.](figures/cv_ablation.png)

*Figure C2. Reconstructed from the printed fold results: missingness flags barely change AP, while pruning correlated C-family features reduces AP in every fold. All comparisons use identical fold boundaries.*
