"""Tests for formal support-ladder utilities."""

from __future__ import annotations

import json

import numpy as np

from phaseops.analysis.support_ladder.definitions import (
    RandomFourierDomain,
    load_frozen_support_metric,
)


def test_random_fourier_domains_are_nested() -> None:
    s0 = RandomFourierDomain(
        min_mode=(1, 4),
        max_mode=(8, 18),
        spectral_decay=(0.8, 2.0),
    )

    s1 = RandomFourierDomain(
        min_mode=(1, 6),
        max_mode=(8, 22),
        spectral_decay=(0.6, 2.0),
    )

    assert s1.contains_domain(s0)
    assert not s0.contains_domain(s1)


def test_random_fourier_domain_membership() -> None:
    domain = RandomFourierDomain(
        min_mode=(1, 10),
        max_mode=(8, 30),
        spectral_decay=(0.4, 2.0),
    )

    assert domain.contains_parameters(
        {
            "min_mode": 8,
            "max_mode": 25,
            "spectral_decay": 0.7,
        }
    )

    assert not domain.contains_parameters(
        {
            "min_mode": 11,
            "max_mode": 25,
            "spectral_decay": 0.7,
        }
    )


def test_load_frozen_support_metric(tmp_path) -> None:
    path = tmp_path / "frozen.json"

    path.write_text(
        json.dumps(
            {
                "status": "frozen",
                "primary_metric": {
                    "candidate_key": ("reduced__family__raw_knn_mean"),
                    "normalization": "none",
                    "feature_columns": [
                        "hf_ratio",
                        "gradient_l2",
                        "spectral_k95",
                        "max_abs",
                        "mean",
                    ],
                    "high_frequency_cutoff": 18,
                    "k_neighbors": 5,
                    "geometry": {
                        "name": "frozen",
                        "n_fit_rows": 20,
                        "mean": [
                            0.0,
                            1.0,
                            2.0,
                            3.0,
                            4.0,
                        ],
                        "scale": [
                            1.0,
                            2.0,
                            3.0,
                            4.0,
                            5.0,
                        ],
                        "dropped_feature_columns": [],
                        "refit_for_confirmatory_support_ladder": False,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    metric = load_frozen_support_metric(path)

    assert metric.k_neighbors == 5
    assert metric.high_frequency_cutoff == 18

    np.testing.assert_array_equal(
        metric.geometry.mean,
        np.asarray(
            [
                0.0,
                1.0,
                2.0,
                3.0,
                4.0,
            ]
        ),
    )
