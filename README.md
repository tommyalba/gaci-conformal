# Group-Conditional Adaptive Conformal Inference (GACI)

Reproduction and manuscript project: marginal adaptive conformal coverage
can conceal severe subgroup undercoverage; GACI restores per-group
coverage at essentially unchanged mean width (width is
reallocated toward the groups that need it), where groups differ in
conditional difficulty.

- `experiments/` — e1..e13 experiment scripts + ci_analysis.py + figures.py
- `results/` — metrics JSONs (incl. ci_metrics.json), per-step series NPZ, figures
- `notebooks/exploration.ipynb` — interactive exploration of saved artifacts (no retraining)
- `src/` — ACI/GACI implementation
- `WORKSHOP.md` — workshop-version manuscript (the paper)
- `THEORY.md` — claim boundaries and honest limitations

## Reproduce

```bash
conda activate credit-risk_VENV         # or: conda run -n credit-risk_VENV python ...
python -m pytest tests/ -q              # 20 unit tests for src/aci.py
python experiments/e4_group_aci.py      # headline experiment
python experiments/e9_unseen_groups.py  # unseen-group fallback (E9)
python experiments/figures.py           # regenerate figures
```

Datasets (not committed) — two domains by design: Lending Club carries
the subgroup-fairness motivation (grade-conditional coverage gaps),
UCI electricity is the domain-generality replication (calendar-group
gaps with no fairness framing):

- **Lending Club** — `loan_data_2007_2014.csv` (240 MB, 466,285 loans,
  75 columns, no FICO fields) from the public
  [Kaggle loan-data-2007-2014](https://www.kaggle.com/datasets/devanshi23/loan-data-2007-2014)
  extract. SHA-256 `43ecf2dcf074c87215078f33019c1282d9edb0d3569ce052d5ad6a597004c545`
  — verify after download. A mirror is also hosted via Git LFS in
  [Credit_Risk_Model_LoanDefaults](https://github.com/shawn-y-sun/Credit_Risk_Model_LoanDefaults).
  The canonical local copy is DVC-tracked in the sibling repo
  [credit_risk_idx-partners](https://github.com/tommyalba/credit_risk_idx-partners)
  at `data/raw/loan_data_2007_2014.csv` (~240 MB, too large for git).
  Experiments expect it at
  `~/projects/credit_risk_modeling/data/raw/loan_data_2007_2014.csv`;
  override `RAW` in `experiments/e9_unseen_groups.py` for other layouts.
  Prep = `prep()` there: chronological `issue_d` sort, `linspace`
  thin-slice to 200k rows, grades A–G.
- **UCI household electric power** — download
  [household_power_consumption.zip](https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip)
  (UCI ML Repository id 235) and place the extracted
  `household_power_consumption.txt` in `data/`.

Environment pins: `requirements.txt`.

Note on determinism: E1 uses an explicit seed; E2-E12 perform no random
operations (closed-form ridge, deterministic pandas reads), so reruns
reproduce `results/` bit-for-bit apart from floating-point noise. E13
uses a fixed seed (20261215) for its alternative-slice draw. E8's
LightGBM sets `seed=42` but multi-threaded histogram building can vary
slightly between runs.
