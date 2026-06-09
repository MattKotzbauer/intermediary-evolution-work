# Intermediary Evolutionary Methods

Research notes and prototypes on evolutionary systems that operate above raw
weight search but below fully open-ended artificial life.

The central question is whether agents can inherit compact codes that shape
memory, learning, communication, and social behavior. Earlier experiments tested
electrical coupling, expression-derived contact rules, channel balance, and
spatial plasticity gates. The current direction is to move toward transferable
genomes: small programs that can mutate, recombine, and move between organisms.

## Experiments So Far

### Electrical Coupling

Sparse gap-junction-style coupling improved moderate-delay memory and produced
strong oscillatory activity in recurrent networks. The result was real, but the
direct edge genome was not a useful genetic code. Random coupling and global
channel tuning explained much of the effect, and the advantage did not transfer
cleanly to N-back sequence comparison.

### Expression-Derived Contact

Compact expression rules generated receptor, ligand, type, and locality values
for each cell, then formed electrical contacts from compatibility scores. In the
tested delayed-memory setting, these rules did not beat no-gap, same-degree
random, radius-only, or coordinate-based controls.

### Channel Balance

A few scalar parameters for electrical conductance, leak, and chemical recurrence
could tune a reservoir into a useful oscillatory regime. This weakened the case
that detailed evolved edge topology was the main mechanism.

### Spatial Plasticity Gates

Compact rules assigned per-neuron plasticity gates from spatial and expression
features. These gates improved fast-memory representations and low-data readout
efficiency. The limitation is that optimized smooth positional baselines matched
the expression gates on peak accuracy, so the result supports spatially allocated
plasticity rather than a unique role for morphogen semantics.

### Binding Extensions

Binding and query-key tasks produced mixed results. Some variants favored
expression gates, but trace-only mechanisms were often nearly identical, so the
experiments did not establish a richer binding or routing mechanism.

## Why The Earlier Direction Stalled

- Several tasks were aligned with the hand-designed developmental fields.
- Peak accuracy saturated, hiding differences between mechanisms.
- Optimized smooth positional controls were stronger than expected.
- Electrical results were partly explained by global dynamical regime tuning.
- Direct matrices and scalar parameters did not behave like portable inherited
  codes.
- Expression-derived contact was tested in a task that did not require spatial
  development.

## Next Direction

The next target is a small population simulation where agents inherit compact
programs rather than direct weights or matrices.

Main goals:

1. Emergent language: agents invent and reuse symbols under social and task
   pressure.
2. Behavioral specialization: agents develop distinct interaction patterns, such
   as introversion and extroversion, from resource, memory, and reproduction
   pressures.
3. Horizontal transfer: useful program fragments can move between organisms and
   remain functional in new hosts.

The implementation should stay accelerator-friendly. Genomes should compile to
batched tensor operations, not arbitrary host-language code.

## Files

- `experiments/`: historical scripts for the prototype experiments, sweeps, and
  ablations.
- `requirements.txt`: Python dependencies used by the historical scripts.
- `docs/result-diagnosis.md`: why the previous results did not support the
  stronger claim.
- `docs/next-experiments.md`: concrete experiment directions.
- `docs/related-work.md`: adjacent research areas and framing notes.
