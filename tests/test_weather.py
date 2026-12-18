"""Offline tests of preprocessing, sampling and clustering integration."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from weather_clustering.preprocess import FEATURES, DIRECTIONS, prepare_frame, standardize, sample_indices
from weather_clustering.experiment import fit_kmeans, score_on, ward_clusters, run


def fixture(n=80):
    rng = np.random.default_rng(8)
    frame = pd.DataFrame({name: rng.normal(10, 2, n) for name in FEATURES})
    for name in DIRECTIONS:
        frame[name] = rng.uniform(0, 360, n)
    frame["rowID"] = np.arange(n)
    frame["hpwren_timestamp"] = "2020-01-01"
    frame.loc[0, "air_temp"] = np.nan
    return frame


class WeatherTests(unittest.TestCase):
    def test_missing_required_columns(self):
        with self.assertRaises(ValueError):
            prepare_frame(fixture().drop(columns="air_temp"))

    def test_cleaning_and_feature_count(self):
        clean, stats = prepare_frame(fixture())
        self.assertEqual(clean.shape, (79, 14))
        self.assertEqual(stats["dropped_rows"], 1)
        self.assertNotIn("rowID", clean)
        self.assertNotIn("hpwren_timestamp", clean)

    def test_wraparound_encoding(self):
        raw = fixture()
        raw.loc[1, "avg_wind_direction"] = 359
        raw.loc[2, "avg_wind_direction"] = 1
        clean, _ = prepare_frame(raw)
        cols = ["avg_wind_direction_sin", "avg_wind_direction_cos"]
        self.assertLess(np.linalg.norm(clean.loc[1, cols] - clean.loc[2, cols]), 0.04)

    def test_scaling(self):
        clean, _ = prepare_frame(fixture())
        scaled, _ = standardize(clean)
        np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(scaled.std(axis=0), 1, atol=1e-10)

    def test_sampling_unique_reproducible(self):
        a = sample_indices(100, 20, 42)
        b = sample_indices(100, 20, 42)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(set(a)), 20)
        self.assertEqual(len(sample_indices(10, 50, 42)), 10)

    def test_ward_and_kmeans_clusters(self):
        x = np.array([[0,0], [0,1], [1,0], [10,10], [10,11], [11,10]], dtype=float)
        _, labels, height = ward_clusters(x, 2)
        model = fit_kmeans(x, 2, 42, n_init=2)
        self.assertEqual(len(set(labels)), 2)
        self.assertGreater(height, 0)
        self.assertGreater(score_on(x, model.labels_), .8)
        self.assertIsNone(score_on(x, np.zeros(6)))

    def test_end_to_end_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            raw = fixture()
            raw.to_csv(p / "fixture.csv", index=False)
            meta = run(p / "fixture.csv", p / "out", main_size=60, search_size=50,
                       score_size=30, ward_size=24, max_k=5)
            self.assertEqual(meta["clean_rows"], 79)
            self.assertEqual(meta["max_k"], 5)
            self.assertEqual(sum(meta["selected_cluster_counts"].values()), 60)
            self.assertEqual(len(pd.read_csv(p / "out/k_search.csv")), 5)
            for name in ["initialization_comparison.csv", "run_metadata.json", "elbow.png",
                         "silhouette.png", "ward_dendrogram.png", "selected_clusters.png",
                         "ward_comparison.png", "cluster_profiles.png"]:
                self.assertGreater((p / "out" / name).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
