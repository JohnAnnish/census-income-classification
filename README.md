# Census Income Classification

[![Pipeline](https://github.com/JohnAnnish/census-income-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/JohnAnnish/census-income-classification/actions/workflows/ci.yml) · [Evaluation report](reports/metrics.json) · [Training code](train_model.py) · [Streamlit app](app.py)

Can five census fields help identify records with annual income above **US$50,000**? This project compares classifiers on the 1994 UCI Adult dataset and lets you explore their errors in Streamlit.

The selected gradient boosting model achieved **0.836 ROC AUC** and **0.611 average precision** on **16,281 held-out records**. Only 23.6% of those records were above the threshold, so a classifier that always predicts the lower band would already achieve 76.4% accuracy.

![Training comparison. Average precision rose from 0.533 with three inputs to 0.573 with five, then to 0.627 with gradient boosting.](reports/benchmark.svg)

## Run the demo

Use Python 3.11. The repository includes the checksum-verified public UCI archive so the demo can run offline after installation.

```bash
git clone https://github.com/JohnAnnish/census-income-classification.git
cd census-income-classification
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Change education or occupation and watch the score and weekly-hours curve update. Open **Evaluate the model** to inspect errors and download the report.

The app reads the selected model and threshold from the committed report, fits once on the verified training split and caches the fitted pipeline in memory. If the bundled archive is missing, the loader attempts to download the same version from UCI. No uploaded model or private dataset is required.

## What improved the model?

| Training experiment | Average precision | ROC AUC |
| --- | ---: | ---: |
| Training class frequency | 0.241 | 0.500 |
| Logistic regression with age, education and weekly hours | 0.533 | 0.799 |
| Logistic regression adding employment type and occupation | 0.573 | 0.820 |
| Gradient boosting with all five inputs | **0.627** | **0.841** |

Adding employment information improved average precision by 0.040 with the classifier held fixed. Switching to gradient boosting added another 0.054. The three-input comparison refits logistic regression on the original features. All rows use pooled out-of-fold scores from the same training folds.

## What does the decision threshold cost?

The pipeline chooses the threshold that maximizes training out-of-fold F1. The table shows what happened on the official test split after that choice was fixed.

| Threshold | Precision | Recall | F1 | False positives | Missed positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default 0.500 | 63.6% | 42.5% | 0.509 | 937 | 2,212 |
| Selected 0.321 | 50.8% | 69.4% | 0.587 | 2,588 | 1,175 |

Lowering the threshold identified **1,037 additional positive records** and introduced **1,651 additional false positives**. The choice makes the tradeoff visible. A different cost for each error would justify a different threshold.

## Reproduce the experiment

```bash
python train_model.py
python -m unittest discover -s tests -v
```

1. [Data loading](income.py) verifies the archive SHA-256, normalizes test labels, checks numeric ranges and keeps missing employment categories as `Unknown`.
2. [Training](train_model.py) uses five stratified folds on 32,561 training records with seed 42. Each fold fits its own scaling and one-hot encoding. The encoder tolerates unseen categories.
3. Average precision selects between the two five-input classifiers. The pipeline fixes the F1 threshold, refits on the full training split and evaluates on the separate UCI test split.
4. Training writes the [metrics](reports/metrics.json), regenerates the chart and saves the fitted pipeline and report in `artifacts/model.joblib`. Only load trusted Joblib files.
5. [GitHub Actions](.github/workflows/ci.yml) checks formatting, retrains, runs [tests](tests/test_pipeline.py) including a Streamlit interaction, and uploads the evaluation report.

## Limitations and error audit

The target is a historical annual income band. The dataset cannot establish a current salary, a rupee equivalent or the causal effect of changing jobs or hours. Metrics are unweighted and describe this sample. Model scores have no separate calibration guarantee.

Sex and race are excluded from prediction. At the selected threshold, recall was **61.4%** for records labeled female and **70.9%** for those labeled male. False positive rates were **17.2%** and **23.1%**, respectively. Other inputs can reflect historical inequalities. The source records only two sex categories, and this comparison is a limited audit. **Do not use this demo for hiring, compensation or lending.**

## Data and license

Barry Becker and Ronny Kohavi, [Adult](https://doi.org/10.24432/C5XW20), UCI Machine Learning Repository (1996), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [original archive](https://archive.ics.uci.edu/static/public/2/adult.zip) is redistributed unchanged under that license. During processing this project selects five predictors, normalizes labels and missing values, and publishes aggregate results. Code is available under the [MIT License](LICENSE).

Built by [John Annish Colin](https://github.com/JohnAnnish).
