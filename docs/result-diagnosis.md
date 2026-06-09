# Result Diagnosis

This note summarizes why the previous experiments did not yet make the desired
case for high-plasticity evolutionary agents.

## What Actually Worked

The positive signals were strongest when the claim was narrow.

- Electrical coupling improved moderate-delay memory and produced oscillatory
  activity.
- A few global channel-balance parameters could tune reservoirs into strong
  oscillatory regimes.
- Compact spatial plasticity gates improved delayed-memory representations,
  especially when readout data was scarce.
- Heterogeneous gates reliably beat homogeneous, shuffled, random-expression,
  random-gate, and no-plasticity controls in the stressed toy setup.

## What Failed Under Stronger Controls

The broader evolutionary-developmental interpretation failed in several places.

- Direct evolved gap matrices were not a good "genetic code." They were useful
  low-level parameters, but not portable or compositional inherited structure.
- Expression-derived electrical contact failed to outperform coordinate or
  locality baselines in the tested task.
- Smooth positional gates matched expression gates on peak accuracy once they
  were optimized with enough budget.
- Hyperparameter robustness was mixed: expression gates beat weak controls, but
  rarely beat the strongest non-expression control across model-dynamics regimes.
- Binding/routing tasks did not establish that full Hebbian fast weights were
  the key mechanism; trace-only variants were often just as good.

## Main Methodological Problems

### Task-Mechanism Mismatch

Several proposed mechanisms were biologically rich, but the task only required a
small amount of linearly recoverable delayed information. This rewarded simple
spatial gating and oscillatory persistence more than development, contact
formation, communication, or reusable codes.

### Saturation

Default readout accuracy saturated. Once most plastic variants reached near
perfect performance, raw accuracy stopped distinguishing mechanisms. The more
informative measurements were low-data readout efficiency, separation, retention,
and failure under misaligned layouts.

### Baseline Strength

Early baselines were too weak. Homogeneous and shuffled controls were useful, but
optimized coordinate, smooth random, spline, low-rank, and CPPN-style baselines
were the decisive tests. Those baselines narrowed or erased the apparent
expression-specific advantage.

### Low-Level Genomes

Direct matrices and scalar channel parameters are evolvable, but they are not
the kind of inherited intermediate language this project is aiming for. They do
not naturally transfer between organisms or compose into higher-level behavior.

## Better Interpretation

The old work supports this conservative claim:

> Compact spatial mechanisms can allocate plasticity and tune dynamics in ways
> that improve fast-memory representations under some task regimes.

It does not yet support this stronger claim:

> Evolved developmental genetic codes produce portable organism-level behavior.

The next experiments should therefore move the phenotype closer to organism
behavior and make transfer, communication, and social specialization first-class
measurements.

