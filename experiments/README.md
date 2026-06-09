# Experiments

Historical code for the experiment families summarized in the root README.

These scripts were copied from the working research directory and lightly
cleaned so paths point at this repository. They are not a stable package API.
Most scripts write generated files under `results/`, which is ignored by git.

## Layout

- `prototypes/`: compact standalone experiments for developmental plasticity,
  plasticity-gate search, channel balance, expression-derived gap coupling, and
  eligibility-derived contact.
- `gap_junctions/`: recurrent network code and the direct electrical-coupling
  evolution experiment.
- `sweeps/`: later stress tests, ablations, robustness checks, and adversarial
  baselines for the plasticity-gate work.

## Notes

The most reusable starting point is:

```bash
python experiments/prototypes/run_plasticity_gate_search.py
```

The larger sweep scripts assume that earlier result JSON files are already
available under `results/`. When they are missing, most scripts fall back to
embedded default gate weights or require rerunning the upstream prototype first.
