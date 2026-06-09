# Intermediary Evolutionary Methods

Work in progress on evolutionary systems that sit between hand-designed neural
architectures and open-ended artificial life. The current thread asks whether
compact inherited mechanisms can shape learning, memory, communication, and
behavior without directly specifying every parameter of an agent.

The previous experiments were useful, but they did not yet support the stronger
version of the hypothesis. The clearest lesson is that compact spatial or
developmental mechanisms can help, especially for fast memory under low readout
data, but many early results were explained by easier alternatives: smooth
positional gates, global dynamical tuning, or task layouts that already aligned
with the hand-designed fields.

## Main Experiments

### Evolved Electrical Coupling

The first line of work evolved sparse gap-junction-style electrical coupling in
recurrent networks on delayed match-to-sample tasks. The strongest signal was
dynamical: evolved coupling produced high-frequency oscillatory activity,
delay-lag autocorrelation, and moderate-delay memory improvements. The result
was much weaker as a claim about evolved biological structure. Random coupling
and low-dimensional channel-balance tuning were already strong, and the effect
did not carry over cleanly to N-back-style sequence comparison.

Takeaway: electrical coupling can move a reservoir into a useful oscillatory
memory regime, but the direct edge genome was too low-level to count as an
interesting developmental or organism-level mechanism.

### Expression-Derived Gap Contact

A follow-up tried to replace direct edge genomes with compact expression rules:
cells emitted receptor, ligand, type, and locality variables, then contacts were
formed by compatibility and spatial constraints. This was closer to the desired
genotype-to-phenotype story, but the task did not reward it. Expression-derived
contact failed to beat no-gap, same-degree random graphs, radius-only graphs, or
coordinate-based CPPN-style controls.

Takeaway: expression-derived electrical contact is still conceptually appealing,
but the tested environment did not make receptor-ligand structure useful. It
needs a spatial task where local contact and patterned development are causally
relevant, not just a delayed-memory readout task.

### Channel Balance

Another experiment asked whether the main effect came from topology or from the
global balance between electrical conductance, chemical recurrence, and leak.
Only a few scalar genes could produce large gains in oscillatory power and DMTS
accuracy in the reservoir setting.

Takeaway: this weakened the claim that detailed evolved edge structure was the
important discovery. A small number of dynamical regime parameters explained a
large fraction of the useful behavior.

### Expression-Derived Plasticity Gates

The strongest positive line searched compact rules that assign per-neuron
plasticity gates from spatial/expression features. On stressed delayed-memory
tasks, heterogeneous gates beat homogeneous, shuffled, random-expression,
random-gate, and no-plasticity controls. They created more separable memory
representations and improved low-data readout efficiency.

The limitation is important: strong optimized smooth or positional baselines
matched expression gates on peak accuracy. The mechanism was also mostly gated
fast trace memory, not a full Hebbian fast-weight matrix.

Takeaway: compact developmental gates are useful inductive biases, but the
evidence supports "spatially allocated plasticity can help" rather than
"morphogen semantics are uniquely necessary."

### Binding and Generalization Extensions

Binding-style tasks gave mixed results. One query-key generalization variant
showed an expression-gate advantage over controls, but the trace-only variant was
almost identical, so the result did not establish a richer binding or routing
mechanism. Layout and regime transfer also showed small positives, but not a
decisive advantage over smooth positional structure.

Takeaway: the current system can expose boundary cases, but it is not yet an
open-ended agent architecture.

## Why The Results Were Not Working

The experiments were not simply broken; they were overframed. Several measured
effects were real, but the stronger interpretation failed under controls.

- The tasks were too aligned with the developmental fields, so expression gates
  sometimes solved an engineered layout rather than discovering a generally
  useful organism-level mechanism.
- Peak accuracy saturated, which made many variants look equivalent and pushed
  the meaningful signal into representation quality and low-data readout curves.
- Smooth positional baselines were stronger than expected. Once optimized, they
  matched expression-derived gates on raw accuracy.
- The electrical-coupling story was partly a dynamical-regime story. Global
  conductance, leak, and recurrent scale explained much of the benefit.
- Direct edge genomes were not a satisfying genetic code. They evolved useful
  matrices, but they did not transfer, compose, or resemble portable inherited
  programs.
- The richer biological mechanisms were tested in tasks that did not require
  them. Expression-derived contact formation needs an environment where spatial
  development matters.

## Current Direction

The next version should focus less on optimizing a single delayed-memory task
and more on organisms that inherit compact, transferable codes.

Two near-term goals stand out:

1. Agents that develop their own communication system. The important object is
   not a fixed message vocabulary, but a population-level pressure that rewards
   agents for inventing, transmitting, and reusing compact symbols.
2. Agents that display distinct evolved behavioral patterns, such as
   introversion versus extroversion. These should emerge from interaction costs,
   resource exchange, memory, and reproductive success rather than being assigned
   as labels.

A useful next experiment would give agents a shared interpreter for small
portable programs. Those programs could control communication, memory updates,
plasticity gates, or interaction policies. Evolution would then act not just on
weights, but on transferable intermediate codes that can move between organisms,
mutate locally, and become useful in different hosts.

## Repository Status

This repository is a clean starting point for consolidating these ideas. It does
not yet contain runnable experiments. The first implementation target should be a
small simulation with:

- a population of simple agents;
- inherited compact programs;
- local mutation and recombination;
- optional horizontal transfer between agents;
- tasks that reward communication and social strategy;
- metrics for language emergence, behavioral specialization, and cross-host
  usefulness of transferred code.

