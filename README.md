# NewsForecastingAI

> Forecasting news events before they make headlines.

## Overview

Can we predict which events will receive widespread media coverage before they become major news stories?

Journalists, public authorities and other investigators could benefit from identifying emerging news early. This project uses machine learning to predict how many new media sources will report on an event within the next six hours, based on the event itself and its coverage so far.

## Data

The project uses [GDELT 2.0](https://www.gdeltproject.org/data.html), which provides event and mention data updated every 15 minutes. The current dataset covers January–March 2025 and contains approximately 11 million event records and 29 million mentions in the extracted experiment data.

## Method

The data pipeline constructs historical prediction scenarios and their targets:

1. **Preprocessing:** clean and convert the GDELT data to Parquet.
2. **Source index:** identify when each media source first mentioned an event.
3. **Training index:** generate hourly prediction points and count new sources over the following six hours.
4. **Experiment sampling and extraction:** define chronological data splits and retrieve the relevant event and mention histories.
5. **Feature construction:** sample prediction points and construct features using only information available before each prediction.

The model uses 54 features describing event characteristics, cumulative source and mention counts at logarithmically spaced time intervals, and the first, middle and latest observed mentions.

Predictions are made using [TabICLv2](https://github.com/soda-inria/tabicl), a pretrained tabular foundation model, through in-context learning without fine-tuning.

## Results

The initial experiment uses 10,000 context observations and 5,000 validation observations.

| Metric | Baseline | TabICLv2 |
| --- | ---: | ---: |
| RMSE (zero prediction baseline) | 0.8892 | 0.7895 |
| Average Precision (recent source growth) | 0.2177 | 0.3459 |
| ROC AUC (recent source growth) | 0.6772 | 0.9346 |

Eight of the ten highest-ranked validation observations gained at least one new source within six hours. Inference took 23 seconds on an RTX 4060 Laptop GPU.

These are preliminary validation results. Performance on events younger than three hours is considerably weaker, and predicting any source growth is not the same as predicting a major news story.

## Limitations and Future Work

- Approximately 98% of prediction targets are zero.
- Missing numerical values are mean-imputed by TabICL, and some categorical features have high cardinality.
- The current dataset covers only one continuous 90-day period.
- Future experiments will focus on young events, larger growth thresholds and data from different time periods.

## Getting Started

Install the required Python packages:

```bash
pip install jupyter numpy pandas pyarrow duckdb torch scikit-learn tabicl
```

Open the TabICL experiment notebook in `notebooks/` and configure the experiment in the global configuration cell. Run the data preparation stages if the dataset has not already been constructed, then run feature construction, prediction and evaluation. A CUDA-enabled PyTorch installation is recommended for GPU inference.
