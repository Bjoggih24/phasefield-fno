"""Check the read-only manuscript calculations against fixed data and tied ranks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import check_report_sensitivities as checks

ROOT = Path(__file__).resolve().parents[1]


def test_within_shell_ranks_handle_ties_and_different_offsets() -> None:
    rows = pd.DataFrame(
        {
            checks.LEVEL: "s0",
            "shell": ["a0"] * 3 + ["a1"] * 3,
            checks.DIST: [1, 2, 3, 11, 12, 13],
            checks.K95: [1, 1, 2, 3, 3, 4],
            checks.REL: [11, 12, 13, 1, 2, 3],
            "absolute": [13, 12, 11, 3, 2, 1],
        }
    ).set_index([checks.LEVEL, "shell"])
    ranks = checks.rank_summary(rows).loc["s0"]
    assert ranks.relative < 0
    assert ranks.within_rel == pytest.approx(1)
    assert ranks.within_abs == pytest.approx(-1)
    assert ranks.within_k95_rel == pytest.approx(np.sqrt(3) / 2)


def test_report_input_pairing_and_aggregation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    checks.check_ladder(ROOT)
    checks.check_coverage(ROOT)
    checks.check_conservation(ROOT)
    output = capsys.readouterr().out
    assert "A4 closer, higher terminal, both: 114 119 105" in output
    assert "S2 lowest of four: 114" in output
    assert "Largest relative error at 25" in output
    assert "Higher mean-free error by input and by seed: 49 2" in output
