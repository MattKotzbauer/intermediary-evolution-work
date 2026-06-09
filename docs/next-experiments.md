# Next Experiments

## 1. Portable Program Genomes

Create a tiny genome language whose instructions operate on agent state rather
than directly encoding neural weights.

Possible instructions:

- read internal state;
- write memory slots;
- emit a symbol;
- attend to another agent's symbol;
- update a plasticity gate;
- move toward or away from other agents;
- exchange or copy a genome fragment.

The key test is whether a fragment that evolved in one lineage remains useful
after moving into another lineage.

## 2. Emergent Communication

Build a population task where agents must coordinate under partial information.
The environment should reward compact symbol systems without prescribing the
symbols.

Useful measurements:

- vocabulary size;
- symbol entropy;
- mutual information between symbols and hidden world state;
- compositional reuse across contexts;
- transfer of communication fragments between lineages;
- performance after partner swaps.

## 3. Behavioral Specialization

Create social pressures where different interaction patterns can be adaptive.
Introversion and extroversion should be operationalized behaviorally, not as
labels.

Example measurements:

- interaction frequency;
- average distance from other agents;
- willingness to exchange memory or genome fragments;
- dependence on private memory versus social signals;
- reproductive success under crowding, scarcity, and changing environments.

## 4. Horizontal Transfer

Allow agents to copy bounded genome fragments across lineage boundaries. This is
where the "genetic code that can move between organisms" idea becomes testable.

Controls:

- no transfer;
- random transfer;
- transfer only between close relatives;
- transfer only after successful interaction;
- transfer with compatibility checks.

Measurements:

- fraction of useful transferred fragments;
- persistence time of transferred fragments;
- host-range breadth;
- whether transfer increases behavioral diversity or collapses the population
  into a monoculture.

## 5. Matmul-Compatible Substrate

Keep the interpreter implementable as batched tensor operations. The goal is not
to evolve arbitrary Python code, but to evolve compact programs that can run
inside normal accelerator-friendly infrastructure.

This suggests a design where each genome is a short sequence of op IDs and
parameters, and the whole population is evaluated as tensors.

