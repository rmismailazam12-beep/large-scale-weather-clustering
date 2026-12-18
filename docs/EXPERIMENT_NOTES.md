# Experimental design and revision notes

The academic assignment's original workflow was split among several scripts and duplicated source data. This portfolio revision consolidates the analysis into one configurable CLI, separates code from results, and does not redistribute raw measurements or the student report. The original submission was not changed.

## Original experiment vs revised experiment

The coursework used 50,000 observations for K-Means experiments, 20,000 for an elbow sweep (K=1–100, n_init=5), 5,000 for selected silhouette evaluations, and 3,000 for hierarchical clustering. It reported K=2 as the highest silhouette candidate (0.31243), K=5 as a practical interpretive choice, and Ward vs K-Means++ ARI 0.50406. Its final scripts also used K=8, so that model was not consistently the same as the report's K=5.

The revised workflow preserves the four experiment types but changes the sampling generator, bounds the elbow-search sample to 8,000, and uses three starts and 100 maximum iterations for that sweep. The main comparisons use 50,000 and ten starts, silhouette evaluation up to 3,000, and Ward uses 3,000 and exact cut-tree membership. As a consequence metrics differ from the old assignment. Historical values are not presented as newly reproduced values.

The original report's comparison of K=8 random vs K-Means++ reported nearly identical inertia. The revised run produces materially different inertia on its main sample, illustrating the sensitivity of K-Means to initialization and extreme values. A fair comparison uses the same observations, k, and restart count. An isolated tiny cluster may artificially improve distance-based metrics; investigate that rather than simply deleting data.

The full dataset is standardized because this is descriptive unsupervised analysis, not a supervised train/test prediction experiment. Silhouette values are internal metrics on subsamples of fitted observations, not predictive-accuracy scores. The search silhouette maximizer is not automatically the final choice. The pipeline retains K=5 as an exploratory profiling choice, explicitly distinct from the highest search silhouette; it is not proven optimal.

## Memory

A hypothetical dense float64 N×N matrix requires N²×8 bytes. This illustrates the quadratic scale of hierarchical clustering but is not an exact memory measurement of SciPy Ward, which uses a condensed representation and other working memory. Cluster colors in the PCA comparison are independent numeric labels, not matched identities; ARI compares partitions invariant to label permutations.

## Limitations

All random samples use fixed seeds. Different versions or machines can still produce different assignments/centers. Rainfall extremes and correlated wind features can dominate distances after scaling; PCA is only a 2D projection, and similarity in that view does not validate clusters. No timestamps are modeled, so this is descriptive pattern discovery, not a forecast. Future work could apply robust scaling, sensitivity analysis, anomaly validation, and time-aware validation of stable weather patterns.

The bundled tests include a synthetic fixture only for checking code flow. The portfolio result files were generated from the actual uploaded weather dataset. Windows setup and the GitHub Actions workflow still need verification on the user's machine/repository.
