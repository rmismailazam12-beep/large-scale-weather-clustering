"""Benchmark K-Means and Ward linkage with bounded sample sizes."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.cluster.hierarchy import linkage, cut_tree, dendrogram
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

from .preprocess import load_weather, standardize, sample_indices


def fit_kmeans(x, k, seed, init="k-means++", n_init=10, max_iter=300):
    return KMeans(n_clusters=k, init=init, n_init=n_init,
                  max_iter=max_iter, random_state=seed).fit(x)


def score_on(x, labels):
    n_labels = len(np.unique(labels))
    return float(silhouette_score(x, labels)) if 2 <= n_labels < len(x) else None


def ward_clusters(x, k):
    if not 2 <= k < len(x):
        raise ValueError("Ward k must be between 2 and sample size minus 1.")
    tree = linkage(x, method="ward")
    labels = cut_tree(tree, n_clusters=k).ravel()
    n = len(x)
    height = float((tree[n-k-1, 2] + tree[n-k, 2]) / 2)
    return tree, labels, height


def save_plots(out, search, x_main, main_labels, x_ward, ward_labels, kmeans_ward,
               tree, counts, profiles, height, chosen_k, best_k):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(search.k, search.inertia, color="#18768C", linewidth=2)
    ax.scatter([best_k], search.loc[search.k == best_k, "inertia"], color="#D97706",
               label=f"Highest sampled silhouette: K={best_k}", zorder=3)
    if chosen_k != best_k:
        ax.scatter([chosen_k], search.loc[search.k == chosen_k, "inertia"], color="#2563EB",
                   label=f"Exploratory profiling: K={chosen_k}", zorder=3)
    ax.set(title="K-Means++ | elbow search", xlabel="Number of clusters (K)", ylabel="Inertia")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "elbow.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    scored = search.dropna(subset=["silhouette"])
    ax.plot(scored.k, scored.silhouette, "o-", color="#18768C")
    if best_k in scored.k.values:
        ax.scatter([best_k], scored.loc[scored.k == best_k, "silhouette"], color="#D97706", zorder=3)
    ax.set(title="Silhouette across selected K values", xlabel="Number of clusters (K)", ylabel="Silhouette score")
    fig.tight_layout(); fig.savefig(out / "silhouette.png", dpi=160); plt.close(fig)

    # Show the extreme observation and the remaining structure separately.
    # The second projection is refitted only for visualization, not clustering.
    non_singleton = np.asarray([counts[c] > 1 for c in main_labels])
    has_singleton = not non_singleton.all() and non_singleton.sum() >= 2
    fig, axes = plt.subplots(1, 2 if has_singleton else 1, figsize=(11 if has_singleton else 8.5, 4.8), squeeze=False)
    panels = [(axes[0, 0], PCA(n_components=2).fit_transform(x_main), main_labels, "All observations")]
    if has_singleton:
        panels.append((axes[0, 1], PCA(n_components=2).fit_transform(x_main[non_singleton]),
                       main_labels[non_singleton], "PCA refit without singleton clusters"))
    palette = plt.colormaps["tab10"]
    for ax, coords, labels, title in panels:
        for c in np.unique(labels):
            mask = labels == c
            ax.scatter(coords[mask, 0], coords[mask, 1], s=5 if mask.sum() > 1 else 30,
                       alpha=.55 if mask.sum() > 1 else 1, color=palette(int(c) % 10), label=f"Cluster {c}")
        ax.set(title=title, xlabel="PC 1", ylabel="PC 2")
        ax.legend(markerscale=2, fontsize=8)
    fig.suptitle(f"Exploratory K-Means++ profiles | K={chosen_k}")
    fig.tight_layout(); fig.savefig(out / "selected_clusters.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.3))
    dendrogram(tree, ax=ax, truncate_mode="lastp", p=30, show_leaf_counts=True)
    ax.axhline(height, color="#B45309", linestyle="--", label=f"Cut height {height:.2f}")
    ax.set(title="Ward hierarchical clustering | truncated dendrogram", xlabel="Leaf / merged observations", ylabel="Ward distance")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "ward_dendrogram.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    coords = PCA(n_components=2).fit_transform(x_ward)
    for ax, labels, label in zip(axes, [ward_labels, kmeans_ward], ["Ward linkage", "K-Means++"]):
        ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=7, alpha=.65)
        ax.set(title=label, xlabel="PC 1")
    axes[0].set_ylabel("PC 2")
    fig.suptitle("Same observations and PCA projection; label colors are independent")
    fig.tight_layout(); fig.savefig(out / "ward_comparison.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, max(3.1, .5 * len(profiles) + 1.8)))
    values = profiles.to_numpy()
    limit = max(1., min(4., float(np.abs(values).max())))
    ax.grid(False)
    im = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(profiles.columns)), profiles.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(profiles)), [f"Cluster {i} (n={counts[i]:,})" for i in profiles.index])
    ax.set_title("Selected cluster profiles | mean standardized features")
    fig.colorbar(im, ax=ax, label="Standardized mean (color clipped at limits)", extend="both")
    fig.tight_layout(); fig.savefig(out / "cluster_profiles.png", dpi=160); plt.close(fig)


def run(data, output="results", seed=42, main_size=50000, search_size=8000,
        score_size=3000, ward_size=3000, max_k=100):
    if min(main_size, search_size, score_size, ward_size) < 10 or max_k < 2:
        raise ValueError("All sample sizes must be >=10 and max_k >=2.")
    features, meta = load_weather(data)
    if len(features) < 10:
        raise ValueError("At least 10 complete rows are required.")
    x, scaler = standardize(features)
    del features
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    n = len(x)
    main = x[sample_indices(n, main_size, seed)]
    search = x[sample_indices(n, search_size, seed + 1)]
    ward = x[sample_indices(n, ward_size, seed + 2)]
    max_k = min(max_k, len(search) - 1, len(main) - 1)
    search_eval = sample_indices(len(search), score_size, seed + 3)
    main_eval = sample_indices(len(main), score_size, seed + 3)
    records = []; ksearch = []

    with threadpool_limits(limits=2):
        for k, init in [(4, "random"), (4, "k-means++"), (8, "random"), (8, "k-means++")]:
            model = fit_kmeans(main, k, seed, init)
            records.append(dict(k=k, initialization=init, sample_size=len(main), evaluation_size=len(main_eval),
                                inertia=model.inertia_, silhouette=score_on(main[main_eval], model.labels_[main_eval]),
                                min_cluster_size=int(np.bincount(model.labels_, minlength=k).min())))
        tested = {k for k in [2, 3, 4, 5, 8, 10, 15, 20] if k <= max_k} | {2}
        for k in range(1, max_k + 1):
            model = fit_kmeans(search, k, seed, n_init=3, max_iter=100)
            score = score_on(search[search_eval], model.labels_[search_eval]) if k in tested else None
            ksearch.append(dict(k=k, inertia=model.inertia_, silhouette=score))
            if k % 20 == 0 or k == max_k:
                print(f"K search: {k}/{max_k}", flush=True)
        search_results = pd.DataFrame(ksearch)
        valid = search_results.dropna(subset=["silhouette"])
        if valid.empty:
            raise ValueError("No meaningful silhouette scores; check the dataset and sample sizes.")
        best_k = int(valid.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0].k)
        best_refit = fit_kmeans(main, best_k, seed)
        best_refit_counts = pd.Series(best_refit.labels_).value_counts().sort_index()
        best_refit_score = score_on(main[main_eval], best_refit.labels_[main_eval])
        # Retain the coursework's K=5 as a separate descriptive experiment,
        # not as an allegedly optimal cluster count.
        chosen = min(5, max_k)
        selected = fit_kmeans(main, chosen, seed)
        ward_tree, ward_labels, height = ward_clusters(ward, 4)
        ward_kmeans = fit_kmeans(ward, 4, seed)
        ari = adjusted_rand_score(ward_labels, ward_kmeans.labels_)
        selected_score = score_on(main[main_eval], selected.labels_[main_eval])
    counts = pd.Series(selected.labels_).value_counts().sort_index()
    profiles = pd.DataFrame(main, columns=scaler.feature_names_in_).assign(cluster=selected.labels_).groupby("cluster").mean()
    profiles.to_csv(out / "cluster_profiles_standardized.csv", float_format="%.6f")
    original_profiles = pd.DataFrame(scaler.inverse_transform(profiles), columns=profiles.columns, index=profiles.index)
    original_profiles.insert(0, "sample_count", counts)
    original_profiles.to_csv(out / "cluster_profiles_native_encoded.csv", float_format="%.6f")
    pd.DataFrame(records).to_csv(out / "initialization_comparison.csv", index=False, float_format="%.6f")
    search_results["inertia_reduction_from_previous_k"] = -search_results.inertia.diff()
    search_results.to_csv(out / "k_search.csv", index=False, float_format="%.6f")
    pd.DataFrame({"cluster": range(4), "ward_count": np.bincount(ward_labels, minlength=4),
                  "kmeans_count": np.bincount(ward_kmeans.labels_, minlength=4)}).to_csv(out / "ward_cluster_counts.csv", index=False)
    # Hash the source without retaining it in the repository.
    digest = hashlib.sha256()
    with Path(data).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    meta.update(dict(dataset_filename=Path(data).name, dataset_sha256=digest.hexdigest(), seed=seed,
                     main_sample=len(main), search_sample=len(search), main_silhouette_sample=len(main_eval),
                     search_silhouette_sample=len(search_eval), ward_sample=len(ward), max_k=max_k,
                     silhouette_candidates=sorted(tested), highest_search_silhouette_k=best_k,
                     highest_search_silhouette=float(valid.silhouette.max()),
                     highest_k_refit_counts={str(k):int(v) for k,v in best_refit_counts.items()},
                     highest_k_refit_silhouette=best_refit_score,
                     chosen_k=chosen, profiling_selection="Exploratory coursework K=5 (bounded by max_k)",
                     selected_model_inertia=float(selected.inertia_),
                     selected_model_silhouette=selected_score, ward_k=4, ward_cut_height=height,
                     ward_adjusted_rand_index=float(ari), selected_cluster_counts={str(k):int(v) for k,v in counts.items()},
                     theoretical_full_square_float64_gib=n*n*8/1024**3,
                     theoretical_ward_square_float64_mib=len(ward)**2*8/1024**2,
                     versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                                   scipy=scipy.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__)))
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    save_plots(out, search_results, main, selected.labels_, ward, ward_labels, ward_kmeans.labels_, ward_tree, counts, profiles, height, chosen, best_k)
    print(json.dumps(meta, indent=2))
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/minute_weather.csv", help="Original local weather CSV")
    p.add_argument("--output", default="results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--main-size", type=int, default=50000)
    p.add_argument("--search-size", type=int, default=8000)
    p.add_argument("--score-size", type=int, default=3000)
    p.add_argument("--ward-size", type=int, default=3000)
    p.add_argument("--max-k", type=int, default=100)
    a = p.parse_args()
    if not Path(a.data).is_file():
        p.error("Dataset missing. Copy the original minute_weather.csv to data/ or pass --data PATH.")
    run(a.data, a.output, a.seed, a.main_size, a.search_size, a.score_size, a.ward_size, a.max_k)


if __name__ == "__main__":
    main()
