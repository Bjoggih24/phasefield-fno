# Stable but Wrong?

Can a model predict the next time step accurately and still get the final
state wrong?

I trained Fourier neural operators to predict how solutions of the
one-dimensional Allen-Cahn and Cahn-Hilliard equations evolve. I compared
the models' autoregressive rollouts with numerical solutions.

[Read the research report (PDF)](report/frozen/report.pdf) ·
[Download the HTML report](report/frozen/html-report.zip) ·
[Explore the results](results/README.md)

## What I found

In one Allen-Cahn example, the prediction looked stable. It stayed bounded,
appeared smooth and lost energy at every saved step. Yet oscillations
persisted longer than in the numerical solution. The final relative error
reached **0.737**.

### Which training data helped?

I tested the Allen-Cahn models on 64 initial conditions drawn from a
different distribution than the original training data. I compared two
changes to the original dataset of 512 trajectories.

- Doubling the dataset to 1,024 trajectories using the same sampling rules
  reduced the mean final relative error by **4.40%**.
- Widening the range of initial conditions while keeping 512 trajectories
  reduced it by **97.84%**. This change also increased the error on two
  other tests.

![Final relative error for three Allen-Cahn datasets across four tests. The largest difference appears in the rightmost panel.](results/figures/report/f2_support_intervention.png)

The rightmost panel shows the 64 cases above. Each colored point represents
one trained model. Black diamonds show the mean over three models per dataset.

### Does conserving the mean improve accuracy?

The Cahn-Hilliard equation preserves the spatial average of the solution.
Restoring that average after each step lowered the baseline model's mean
final error on all four tests. A separately trained model also preserved
the average but was less accurate than the baseline when the interface
parameter ε was below the training range.

## Try it on a CPU

This small Allen-Cahn example runs in a few seconds without the scientific
archive. From the repository root on Linux with Python 3.11, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
python -m pip install -c docs/cpu311.txt -e ".[dev]"
python scripts/quickstart.py
```

The demo generates 16 trajectories, trains for two epochs and saves metrics
and plots in `quickstart-output/`. It runs separately from the experiments
in the research report.

## Reproduce the results

See the [reproduction guide](docs/reproduction.md),
[study descriptions](docs/studies.md) and [tested environments](docs/environment.md).

You can [build the report](docs/report_assets.md) from the files in this
repository. Some checks also require the datasets and trained models in
the [scientific archive](artifacts/README.md). The Zenodo DOI for the
v1.0.0 archive is [10.5281/zenodo.25378186](https://doi.org/10.5281/zenodo.25378186).

To read the HTML report, extract the ZIP and open `report/report.html`.
MathJax loads over the internet.

## Reuse

The original software is available under the [MIT License](LICENSE).
See [reuse terms](REUSE.md) for the research materials and
[third-party notices](THIRD_PARTY_NOTICES.txt) for the report assets.
