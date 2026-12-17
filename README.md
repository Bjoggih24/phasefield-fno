# Stable but Wrong? Support-Limited Reliability of Neural Operators for Phase-Field Dynamics

Can a model predict one step accurately and still give a poor rollout?
This study tests Fourier Neural Operators (FNOs) on the one-dimensional
periodic Allen-Cahn and Cahn-Hilliard equations. A rollout repeatedly feeds
the predicted field back into the model.

[Read the paper (PDF)](report/frozen/report.pdf) ·
[Download the HTML report and assets](report/frozen/html-report.zip) ·
[Explore the evidence](results/README.md)

## Questions and findings

1. **Can a physically plausible rollout be inaccurate?** In one Allen-Cahn
   example, energy decreases at every saved step and the prediction remains
   smooth, yet the terminal relative error reaches 0.737.
2. **Which training changes help on shifted initial conditions?** Changes
   to the objective gave limited gains on this shift. Across 64 inputs,
   doubling the data within the original ranges reduced mean terminal
   relative error by 4.40%. Widening the ranges at the original dataset
   size reduced it by 97.84%.
3. **How broad should the training range be at fixed dataset size?**
   The intermediate range S2 gave the lowest mean terminal error on the
   three outer shells. On the outermost shell, S3 had the lowest
   time-mean and maximum errors when averaged across seeds. For 105 of 128 inputs, moving from S2 to S3 reduced
   training distance but increased terminal error. Ranking inputs within
   one condition does not establish which condition works best for an input.
4. **Does preserving the mean guarantee a better Cahn-Hilliard prediction?**
   Projection with the baseline weights lowered mean terminal error on all
   four evaluations. The separately trained mean-free model preserved the
   mean but had higher error than the baseline on the low-epsilon shift.

![Mean terminal, time-mean and maximum relative errors by training condition and evaluation shell](results/figures/report/f3_support_ladder.png)

Stars mark the lowest mean in each column. These comparisons use one
matched dataset per condition and three model seeds. The results concern
the tested grids, time horizons and sampling rules.

## Explore the results

The [support ladder](results/support_geometry/allen_cahn/support_ladder/),
[intervention tables](results/tables/report/) and
[figures](results/figures/report/) need no installation. To read the HTML
report, extract the ZIP and open `report/report.html`. MathJax needs an
internet connection.

## Try a CPU example

Use Python 3.11 on Linux from the repository root. This two-epoch Allen-Cahn
demo generates its own data. It needs no archive and contributes no paper results.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
python -m pip install -c docs/cpu311.txt -e ".[dev]"
python scripts/quickstart.py
python scripts/artifacts.py verify --scope git --hash
```

See the [tested environments and verification commands](docs/environment.md).
The [report guide](docs/report_assets.md) explains how to rebuild figures
and tables from saved results. The [artifact guide](artifacts/README.md)
covers restoring the larger datasets and checkpoints for reanalysis.
A public scientific archive is planned. No deposit is available yet.
The [reproduction guide](docs/reproduction.md) covers the original
generation, training and evaluation commands.

## Repository guide

| Directory | Contents |
|---|---|
| [report](report/) | Paper, Quarto sources and frozen downloads |
| [results](results/) | Analyses, comparisons and report assets |
| [artifacts](artifacts/) | Inventory, checksums, model records and rollout diagnostics |
| [configs](configs/) | Study definitions and run settings |
| [src](src/phaseops/) | Solvers, models, training and analysis code |
| [scripts](scripts/) | Command-line tools |
| [tests](tests/) | Numerical, storage and reporting checks |
| [docs](docs/) | [Studies](docs/studies.md), [verification](docs/environment.md) and [provenance](docs/reproduction.md) |
