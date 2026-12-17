# Installation and verification

The minimum Python version is 3.11. The two tested environments used
Ubuntu 24.04.2 LTS, x86-64, under WSL2. Commands assume Bash, Git and
an active virtual environment at the repository root.

## CPU installation

Use the [README](../README.md) commands with Python 3.11.18. The
[CPU constraints](cpu311.txt) pin the scientific and test packages,
including PyTorch 2.15.0+cpu. CUDA and the archive are optional.
These Linux wheel pins may need changes on macOS or ARM. Use the
platform's PyTorch build and install the project with its dev extra.
Exact versions here describe the tested packages, not a lock of all
transitive dependencies.

Run `python scripts/quickstart.py` to generate 16 trajectories of 50
solver steps each, train a small residual FNO for two epochs and roll
it out on three test trajectories. Data and training seeds are 3001
and 5101. Each invocation creates a new ignored `quickstart-output/demo-*`
directory with YAML settings, data, weights, plots and
`rollout/rollout_metrics.csv`. On the research machine the CPU demo
took 7.3 seconds on Python 3.12 and 8.2 seconds on Python 3.11. Both printed
mean terminal relative L2 error
4.982560. This short run tests the software only. Timings and floating
point results can vary.

## Research and rendering environment

I verified the research report with Python 3.12.3. The [research constraints](research312.txt)
include the plotting dependencies. The tested GPU environment had PyTorch
2.5.1+cu121, CUDA 12.1, cuDNN 9.1, driver 572.16 and a GeForce GTX 1070 Ti.
The verification commands do not train research models.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1+cu121
python -m pip install -c docs/research312.txt -e ".[dev]"
```

Use Quarto 1.8.27 and LuaHBTeX 1.24.0 (TeX Live 2026) for the research report.
For the strict TikZ workflow figure, the command line used latexmk 4.83,
pdfTeX 1.40.25 (TeX Live 2023/Debian) with standalone and TikZ, and
pdftocairo 24.02.0. See the [report guide](report_assets.md).
For byte comparisons match the rendering tools, packages and fonts.
The HTML math requires network access.

## Git checkout

```bash
python -m pytest -q
ruff check src tests scripts
black --check src tests scripts
python scripts/artifacts.py verify --scope git --hash
```

## Public evidence

After [restoration](../artifacts/README.md), require the public payloads,
check the inputs for Appendices D and E and run the Appendix H comparisons.

```bash
python scripts/artifacts.py verify --scope public --hash
python -m pytest -q tests/public_checks.py
python scripts/check_report_sensitivities.py
```

Use the research environment for exact printed decimals. The
[reproduction guide](reproduction.md) explains the study plans and
migration index.

## Historical verification

This separate check requires the original private Git repository with
its frozen working files. Set `PHASEOPS_HISTORY` to that repository's
absolute path. Run in a disposable candidate checkout.

```bash
python scripts/artifacts.py restore "$PHASEOPS_HISTORY" --include-private
python scripts/artifacts.py verify --scope all --hash
python -m pytest -q tests/historical_checks.py
```
