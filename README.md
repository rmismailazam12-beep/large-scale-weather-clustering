# Large-Scale Weather Data Clustering

An educational unsupervised machine learning study of weather observations using **K-Means, K-Means++ initialization, elbow and silhouette analysis, and Ward hierarchical clustering**.

**Academic project:** Raees Muhammad Ismail · BS Computer Science, University of Central Punjab  
**Portfolio revision:** AI-assisted refactoring, reproducible experiments, visualization and automated tests.

## What this project does

- Processes the original HPWREN Minute Weather dataset.
- Converts three cyclic wind-direction measurements to sine/cosine features, avoiding the artificial gap between 359° and 1°.
- Standardizes 14 encoded numeric features and investigates weather regimes on deliberate, computationally bounded random samples.
- Compares random and K-Means++ initialization at identical k and sample sizes.
- Searches K=1–100 and computes silhouette scores for selected candidates.
- Compares Ward and K-Means++ on identical sampled observations using adjusted Rand index (ARI).
- Exports aggregate cluster profiles, metrics, plots and run metadata, without uploading huge raw or processed CSV files.

## Verified dataset and results

| Dataset overview | Value |
|---|---:|
| Original observations | 1,587,257 |
| Retained observations | 1,586,823 |
| Removed incomplete rows | 434 (0.027%) |
| Encoded features | 14 |
| Main K-Means sample | 50,000 |
| K sweep sample | 8,000 |
| Silhouette evaluation sample (each model) | 3,000 |
| Ward sample | 3,000 |

### Fair comparison on the same 50,000-record sample

| K | Initialization | Inertia | Silhouette | Smallest cluster |
|---:|---|---:|---:|---:|
| 4 | random | 785,349.02 | 0.2459 | 3,994 |
| 4 | k-means++ | 352,224.92 | 0.2404 | 1 |
| 8 | random | 688,813.04 | 0.2214 | 3,639 |
| 8 | k-means++ | 217,593.74 | 0.2359 | 1 |

The highest silhouette among the **eight evaluated search candidates** was **0.3110 at K=2** (8,000 fitted observations, 3,000 scored). Refitting that K on the main sample yielded cluster sizes **49,999 and 1**, so its silhouette could not be calculated on the evaluation sample that omitted the singleton (stored as null).

K=5 was retained as an **exploratory** choice, not a mathematically optimal value. Its main-sample silhouette was **0.2457**, and it still included a singleton. That cluster contains an extreme rainfall observation, not a validated sensor fault. Four larger clusters show calmer and windier patterns with differing pressure and humidity. No outliers were silently removed from fitting or scoring. In the PCA graphic the second panel refits the projection without singleton clusters purely for visual clarity; the original labels remain unchanged.

Ward versus K-Means++ at K=4 on 3,000 identical observations yielded **ARI 0.4691**. This shows partial agreement, not a ground-truth accuracy score.

A hypothetical dense full-dataset float64 distance matrix would require about 18.3 TiB of storage, versus 68.66 MiB on the 3,000-record sample. Actual Ward memory use differs; this comparison explains why bounded hierarchical sampling matters.

The revised numbers are from the real uploaded dataset and differ from the original coursework because sampling and sweep settings changed. [Experiment notes](docs/EXPERIMENT_NOTES.md) explain the methodological differences.

### K search and silhouette

![Elbow sweep for K=1–100](results/elbow.png)

![Silhouette scores for selected K](results/silhouette.png)

### Exploratory cluster profiles

![Mean standardized features by cluster](results/cluster_profiles.png)

![PCA of the exploratory K-Means++ model](results/selected_clusters.png)

### Hierarchical clustering

![Ward linkage dendrogram](results/ward_dendrogram.png)

![Ward and K-Means++ compared using a common PCA projection](results/ward_comparison.png)

Full outputs: [initialization comparison](results/initialization_comparison.csv), [K sweep](results/k_search.csv), [cluster profiles](results/cluster_profiles_standardized.csv), [Ward counts](results/ward_cluster_counts.csv), and [run metadata](results/run_metadata.json).

## Setup

Python 3.12 or 3.13. The included experiment and tests were verified on Python 3.12.16; automated CI is configured for Python 3.13. Use the actual source file from your original coursework instead of downloading a different dataset with similar columns. Raw data is not redistributed in this project.

### Windows PowerShell

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

Copy the original **minute_weather.csv** into the `data` folder (see [dataset instructions](data/README.md)). To run the full study:

    .\.venv\Scripts\python.exe -m weather_clustering.experiment --output runs/reproduction

For a quick trial:

    .\.venv\Scripts\python.exe -m weather_clustering.experiment --max-k 20 --main-size 10000 --search-size 3000 --score-size 1000 --ward-size 1000 --output runs/quick

### Linux / macOS

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m unittest discover -s tests -v
    .venv/bin/python -m weather_clustering.experiment --output runs/reproduction

The tests run with synthetic fixtures, requiring no data download. The experiment requires the original CSV but no further internet access after dependencies are installed. The CLI accepts `--data PATH` if your CSV is elsewhere. The default full sweep is more expensive than the quick mode.

## Architecture

    weather_clustering/
      preprocess.py       # Validate, clean, cyclic encoding and scaling
      experiment.py       # Sample, fit, evaluate and visualize
    results/              # Regenerated aggregate evidence from the actual dataset
    tests/                # Unit and offline integration tests
    data/                 # Local dataset placement instructions
    docs/                 # Experimental decisions and GitHub publishing guide
    .github/workflows/     # Automated test workflow
    requirements.txt
    README.md

## Dataset attribution

Original HPWREN Minute Weather dataset supplied with the academic assignment. The CSV contains 1-minute observations from a weather station in California, including pressure, temperature, humidity, wind and rainfall features. The run metadata includes a SHA-256 fingerprint so reruns can confirm the same file. Check the original data provider's terms before redistributing it.

## Limitations and next steps

- Sampling makes the algorithms practical but does not prove that clusters are stable over all observations.
- The highest silhouette score can hide small or anomalous clusters; compare group sizes, not just one metric.
- Extreme rainfall and correlated wind measurements can influence Euclidean distances.
- ARI measures agreement, not weather prediction accuracy.
- Ward linkage is computationally expensive; the dense-matrix size is a theoretical illustration, not measured memory use.
- Potential next steps are robust scaling, sensor-anomaly review, cluster stability checks, and DBSCAN/HDBSCAN.

See [experiment notes](docs/EXPERIMENT_NOTES.md) for differences from the academic submission and [GitHub upload guide](docs/GITHUB_UPLOAD.md) for publishing instructions. This is descriptive analysis, not an operational forecasting service.
