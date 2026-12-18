# Stable but Wrong?

Can a model make accurate predictions one step at a time and still give
a poor forecast when it uses its own predictions?

In this independent student research project, I trained Fourier neural
operators on the one-dimensional Allen-Cahn and Cahn-Hilliard equations.
I compared their predictions with numerical solutions, paying particular
attention to initial conditions outside the training range.

[Read the research report (PDF)](report/frozen/report.pdf) ·
[Download the HTML report](report/frozen/html-report.zip) ·
[Explore the results](results/README.md)

## What I found

- In one Allen-Cahn example, the prediction stayed smooth and its energy
  decreased at every saved step. Its final relative error still reached 0.737.
- Across 64 shifted initial conditions, doubling the training dataset within
  the original ranges reduced mean final relative error by 4.40%. Widening
  the ranges at the original dataset size reduced it by 97.84%. The wider
  dataset also gave higher errors on two other tests.
- For Cahn-Hilliard, correcting the spatial mean after each step lowered
  mean final error on all four tests. A separately trained model also
  preserved the mean but was less accurate than the baseline at low epsilon.

![Allen-Cahn final relative errors for three training datasets on four tests](results/figures/report/f2_support_intervention.png)

Each colored point represents one trained model. Black diamonds show the
mean over three models. The last panel shows the shifted initial conditions.

## Try it on a CPU

From the repository root on Linux with Python 3.11, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
python -m pip install -c docs/cpu311.txt -e ".[dev]"
python scripts/quickstart.py
```

The demo generates 16 trajectories, trains for two epochs and writes
metrics and plots to `quickstart-output/`. It takes a few seconds and
needs no archive. Its results are separate from the research report.

## Reproduce the results

See the [tested environments](docs/environment.md), [study descriptions](docs/studies.md)
and [reproduction guide](docs/reproduction.md). The [report build](docs/report_assets.md)
uses files in Git. Some checks also need the [scientific archive](artifacts/README.md).
The Zenodo archive for v1.0.0 is unpublished. Its reserved DOI is
`10.5281/zenodo.25378186`.

To read the HTML report, extract the ZIP and open `report/report.html`.
MathJax loads over the internet.

## Reuse

The original software is available under the [MIT License](LICENSE).
See [reuse terms](REUSE.md) for the research materials and
[third-party notices](THIRD_PARTY_NOTICES.txt) for the report assets.
