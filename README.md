# Forecast-refinement experiments

This archive contains the code, frozen inputs, protocols, and recorded outputs needed to reproduce the experiments for *Which Forecasts Should an Agent Refine? Value Supervision and Decision Interfaces*.

The repository holds experimental artifacts only.

## Layout

- `experiments/` — G3 reader comparisons, location/content controls, objective and tail audits, confirmation fits, and archived outputs
- `experiments/inputs/G3/` — frozen train/validation/test packs and the test-data manifest
- `experiments/diagnostic_inputs/` — reachable-action arrays and tail trajectories
- `paired_intent/` — three-agent hidden-intent simulator, confirmation runs, and scene-level outputs
- `figures/` — plotting scripts, measured-case coordinates, and generated figures
- `protocols/` — hypotheses, seed ranges, and analysis rules fixed before each run

## Environment

Python 3.12 with NumPy 1.26.4 and scikit-learn 1.5.1. Matplotlib is required for figures.

## Reproduce

From `experiments/`:

```text
python -s g3.py
python -s controls.py
python -s contracts_tail.py
python -s confirmation.py
python -s confirmation_figures.py
python -s figures.py
python -s open_reader.py
```

`g3.py reference` regenerates the complementary-stream comparison after `restore_stream_input.py` has placed `inputs/G3/test_outcomes.tar`. The archived `stream_pairs.npz` already stores that comparison. The raw response archive is the only optional external input.

From `paired_intent/`, follow that directory's README.

From `figures/`:

```text
python figure1.py
python interventions.py
```

Archived outputs are included, so the reported numbers can be inspected without rerunning every script.

## Citation

Please cite the paper together with this archive:

```bibtex
@misc{forecast_refinement_experiments,
  title        = {Which Forecasts Should an Agent Refine? Value Supervision and Decision Interfaces: experiment archive},
  year         = {2026},
  howpublished = {\url{https://github.com/StanleyBo/forecast-refinement-experiments}}
}
```
