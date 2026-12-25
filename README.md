# Iranian Real Estate Market Analysis

An applied machine learning and statistics project using historical Divar real-estate listings. The original team project investigates market patterns, geographic segmentation, and the estimation of listed selling prices and rental-equivalent deposits.

This is an official fork of [MAKhodayari/QB12-AI-P01](https://github.com/MAKhodayari/QB12-AI-P01). The original coursework, authorship, and commit history are retained. The portfolio extension adds a reusable, tested analysis pipeline for Mobin's statistics contribution; it does not replace the team's notebook implementations.

## Project overview

| Workstream | Methods | Original files |
| --- | --- | --- |
| Exploratory statistics | Distributions, monthly rental trends, correlations, geographic visualizations, hypothesis tests | [Statistics](01.%20Statistics/) |
| Market segmentation | UTM-based geographic features, K-means clustering, inertia and silhouette-based K selection | [Clustering](02.%20Clustering/PT0102.ipynb) |
| Listing price estimation | Persian numeric normalization, categorical encoding, KNN imputation, Random Forest regression | [Prediction](03.%20Prediction/Completed.ipynb) |

![K-means inertia and silhouette diagnostics](02.%20Clustering/R_PT02_inertia_silhouette.png)

*Original team output: diagnostics for choosing the number of K-means clusters.*

## My contribution — Mobin Ghorbani

- Analyzed recorded construction years, including normalization of Persian numerals and exclusion of ambiguous year bands.
- Analyzed monthly residential rental listings using a transformed-rent target, outlier filtering, aggregation, and calendar-aware visualization. [Original statistics contribution](https://github.com/MAKhodayari/QB12-AI-P01/commit/e4fd93658979d0b9abcc0971941dcfc4d8b05200)
- Collaborated with Mohammad Ali Khodayari on K-means experiments and cluster-count selection using inertia and silhouette scores. [Original joint contribution](https://github.com/MAKhodayari/QB12-AI-P01/commit/43919e2651fc6442d905dc384bbed2f787724c4c)

The new command-line analysis is a portfolio extension of the construction-year and rental-trend work, developed with AI assistance. It separates data loading, numeric cleaning, aggregation, visualization, and testing. It reports both untrimmed and filtered results, and includes counts and cutoff metadata to keep filtering decisions transparent.

## Run the market-trend analysis

Python 3.10+ recommended. The source CSV is not included in the repository; obtain it through the authorized course dataset access or your existing local copy. Place `Divar.csv` in `00. Datasets/`. The script reads only the five columns needed for this analysis, rather than loading every column of the large dataset.

```bash
python -m venv .venv
source .venv/bin/activate  # macOS / Linux
python -m pip install -r requirements-analysis.txt
python -m analysis.market_trends --data "00. Datasets/Divar.csv" --output outputs/market_trends
```

On Windows, activate with `.venv\\Scripts\\activate` instead. For Jalali labels, add `--calendar jalali`. Since the source records Gregorian month-level dates, these labels represent the Jalali dates of Gregorian month starts, not a new aggregation by Jalali months.

Configurable inputs:

- `--quantile-low 0.01 --quantile-high 0.90`: global transformed-rent cutoffs, matching the quantiles of the original analysis as defaults.
- `--rent-cap 800000000`: cap on the raw rent field; use `0` to disable it.
- `--min-count 10`: minimum retained observations per month for filtered trend visualization.

Outputs: construction-year counts and plot, monthly rental counts, means and medians (before and after filtering), trend plot, and a JSON summary with cutoff and sample-size information. The original notebooks are unchanged; paths inside them assume execution from their respective directories.

### Tests

```bash
python -m unittest discover -s tests -v
```

The five tests verify Persian/Arabic numeral handling, filtering, empty-input and parameter validation, date labels, and generation of all five output files using a small synthetic dataset. The full Divar dataset and optional Jalali plotting path have not been independently rerun during the portfolio extension.

## Historical prediction results

The following numbers are recorded in the team's original [prediction notebook](03.%20Prediction/Completed.ipynb); they are not results of a new benchmark.

| Task | Recorded test R² | Recorded test MAE (source units) |
| --- | ---: | ---: |
| Listing sale price | 0.618 | 1.419 billion |
| Rental-equivalent deposit (`transformable_credit`) | 0.541 | 155.7 million |

Interpretation: these are estimates of listing values, not verified sale transactions or property appraisals. The original evaluation uses a random train/test split, removes test observations above training-derived target cutoffs, and applies encoding/imputation before cross-validation. Consequently, the reported results apply to the filtered test subset; the cross-validation procedure may be optimistic. A leakage-aware pipeline with fold-local preprocessing and a temporal holdout would provide a stronger benchmark. This fork does not claim that such an evaluation has already been completed.

## Repository layout

```text
00. Datasets/               Dataset placement instructions (CSV excluded)
01. Statistics/             Original exploratory analysis and hypothesis tests
02. Clustering/             Original K-means notebook and diagnostic output
03. Prediction/             Original Random Forest regression notebook
analysis/                   Reusable construction-year and rental-trend pipeline
tests/                      Synthetic-data unit and output tests
requirements-analysis.txt   Dependencies for the new pipeline
```

## Credits and data

Original project: Quera AI Bootcamp, Project 1 (team coursework).

Team members named in the upstream commit history: Mohammad Ali Khodayari, Mobin Ghorbani, Artin Rokni, and Ali Navidi. The [upstream repository](https://github.com/MAKhodayari/QB12-AI-P01) retains the full original history and detailed attribution.

The course dataset contains historical Divar listings. No raw CSV, listing text, or generated listing-level data is distributed by this extension. Follow the applicable dataset access and usage terms. The upstream project does not declare a software license; this fork does not add one or imply independent ownership of the team code.
