# EpiTA

EpiTA grades security incidents for a newly onboarded organization using the first few incidents its analysts have labeled. It combines a cross-fitted LightGBM base model, support-label counts at four levels and a prior from organizations with similar alert profiles. This repository includes the support-matching rule, CatBoost and LightGBM baselines, TabPFN evaluation, ablations and the run outputs used to calculate the reported results.

## Verify the published experiment outputs

Use Python 3.11 in a virtual environment. From the repository root:

```sh
python -m pip install -r requirements-check.txt
python code/analysis/reproduce_main_numbers.py
```

The check uses the bundled results and ends with `all checks passed`. It checks the locked and development scores, confidence intervals, operating points and counts-only ablation. With ten labels, the organization-validation model averaged 84.14% macro-F1 on 313 locked organizations, compared with 80.59% for hierarchical support matching. The first evaluation, using row-level early stopping, averaged 84.83%.

## Rebuild the incident features

Install the experiment dependencies with `python -m pip install -r requirements.txt`. Download the Microsoft GUIDE training CSV, create a directory named `data` at the repository root, and place the file at `data/GUIDE_Train.csv`. Run the following once in a fresh checkout:

```sh
python run_experiments.py prepare
```

This converts evidence rows to Parquet, aggregates graded incidents, recreates the seeded split in `data/org_split.json`, and writes the reconstructed organization assignments to `work/org_groups.csv`. Compare them with the distributed `org_groups.csv`. The split script protects an existing split file. [Microsoft GUIDE dataset](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction)

## Run the experiments

The GUIDE training file supplies all incidents. The 1,237 organizations with at least 50 graded incidents comprise 611 organizations used in the feasibility analysis, 313 additional development organizations and 313 locked organizations. Smaller organizations supply training incidents. Incidents within each newly onboarded organization are ordered by first timestamp. The first half supplies the profile and first available labels, and the second half is evaluated. Development uses partitions A and B with seeds 0–2. The locked evaluation uses seeds 0–4.

| Command | Output |
| --- | --- |
| `python run_experiments.py development` | Initial development baselines, ablations and early-stopping comparison |
| `python run_experiments.py initial` | First locked evaluation using episode-row validation |
| `python run_experiments.py adapt` | Development evaluation of the organization-validation adapter, five ablations including counts only, and development operating-point selection |
| `python run_experiments.py tabpfn` | Development results of the in-context TabPFN-3.5 baseline |
| `python run_experiments.py locked` | Five-seed locked re-evaluation with organization-level early stopping |

For one training run use `python code/revision/epita.py --newset dev --partition A --seed 0`. Add `--variant counts_only` for the stacker restricted to support counts. The default LightGBM configuration uses 16 CPU threads. The original CatBoost experiments use a GPU; its individual baseline scripts accept `--catboost_device CPU` for a CPU run. Use the original devices, packages and thread count for numeric comparisons.

TabPFN runs in a separate environment with pandas, NumPy, scikit-learn, `tabpfn==10.2.0` and a CUDA-enabled PyTorch installation (experiment build `2.13.0+cu129`, NVIDIA RTX 4090). Download the licensed checkpoint to `weights/tabpfn-v3.5-20260909.safetensors`. Its SHA-256 is `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`. Finish the GPU stage before measuring locked CPU timings. [TabPFN checkpoint and license](https://huggingface.co/Prior-Labs/tabpfn_3_5)

## Results and figures

- `results/` contains the archived metrics and predictions. Class order is benign positive, false positive, true positive. Budgets are 0, 5, 10, 20 and 50 labels. New runs write to `work/results/`; repeated runs with the same arguments replace the corresponding working outputs.
- `python code/analysis/make_figures_rev.py` creates the revised budget, confusion, organization, coverage and operating-point plots in `work/figures/` from the bundled summary.
- After feature preparation, `python code/analysis/make_revision_numbers.py` rebuilds the summary from the archived runs, writing `work/analysis/revision_numbers.json`. To aggregate your own runs, set `EPITA_RESULTS` to the absolute path of `work/results` after completing all stages. Training times depend on hardware.
- The primary operating point uses the smallest TP probability multiplier that reaches support matching’s pooled development TP recall. The separate fixed-target analysis uses 80.3% as its development target. The locked-group curve is descriptive.

## Citation and terms

Author names and software version are in [CITATION.cff](CITATION.cff). The project code is distributed under the [MIT License](LICENSE). GUIDE-sourced identifiers and evaluation labels accompanying the predictions retain the [Community Data License Agreement – Permissive 2.0](licenses/CDLA-Permissive-2.0.txt). Raw GUIDE records and TabPFN model weights are obtained separately from their respective providers.
