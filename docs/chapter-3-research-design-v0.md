# Chapter 3 Research Design: From Readout to Intervention

Status: exploratory draft. This note separates concepts and proposes validation steps; it does not select a final claim or assert that any candidate metric is causal.

## 1. The question before the claim

The useful intuition is not yet "causal use predicts OOD better." A more careful starting question is:

> When a task-relevant factor is present in a frozen representation, can we distinguish information that is merely recoverable from information that is consistently reusable or functionally consequential for a decision, and which of these properties relates to performance under a specified shift?

This leaves room for the evidence to say that the properties coincide, differ, or matter only under particular shifts.

## 2. Four levels that should not be collapsed

| Level | Candidate quantity | What it answers | What it does not establish |
|---|---|---|---|
| Information availability | Decodability `D`: held-out performance of a specified probe on frozen features | Can this probe class recover the concept from the representation in this domain? | That the deployed model uses the concept; that the concept is uniquely represented |
| Readout portability | Transfer matrix `R[a,b]`: performance on domain b of a readout fitted on domain a; report raw transfer and a target-domain reference | Does a particular readout generalize across domains? | Causal influence on the model's prediction; a representation-intrinsic property independent of the readout |
| Geometric correspondence | Direction/subspace similarity `A[a,b]`, with basis, scaling, and probe-equivalence controls | Do fitted readouts occupy similar coordinates or subspaces? | Functional equivalence or causal necessity; different coordinates can implement equivalent functions |
| Decision-level intervention | Intervention effect `I`: change in target output under a specified activation intervention, with counterfactual and specificity controls | Does modifying the chosen representation component change this model pipeline's decision in the tested setting? | The unique true mechanism; causal structure of the external world; effects outside the tested intervention distribution |

Keep `D`, `R`, `A`, and `I` as separate measurements initially. In particular, cosine similarity is geometric correspondence, while cross-domain probe transfer is portability. Neither should be named causal use by itself.

## 3. What "causal use" could mean here

The user's intuition is useful: identify an internal direction or feature that drives a decision. To make that testable, distinguish two meanings:

1. **Operational causal effect in a model pipeline.** Intervene on an activation component while holding the input and other measured conditions fixed, and measure the change in a target output. Use necessity-like removal, sufficiency-like insertion/replacement where meaningful, and specificity controls. This is a protocol-relative claim about the tested representation-plus-head pipeline.
2. **Causal factor in the data-generating process.** Change a known generative factor and observe the resulting image/label relation. This requires a defensible structural causal model or designed intervention, not merely domain labels or correlations.

On Shapes3D, one can intervene on renderer factors and form paired counterfactual images. This validates sensitivity and measurement behavior for known controllable factors. Since the factors are independently sampled, it does not validate causal relations between factors. An activation intervention on a trained probe demonstrates an effect on the probe pipeline, not necessarily that a generic pretrained backbone itself used that factor in its pretraining objective.

## 4. The role of a controlled protocol validation

"Controlled validation" means checking that the measurement procedure behaves sensibly in a setting where the relevant factors and interventions are known. It is a measurement check, not a substantive confirmation of the main hypothesis.

For example, in Shapes3D:

- define one concept to decode (such as object shape) and a separate factor to define domains (such as azimuth bins);
- balance concept labels across domains and use paired renders differing in only one chosen generative factor where possible;
- test that a probe can recover a factor when the representation contains accessible information;
- test that a readout fitted in one domain transfers when the concept-relevant encoding is stable, and degrades in deliberately constructed controls where it is not;
- intervene on an identified representation direction and check target-specific output changes against random-direction, unrelated-concept, and matched-magnitude controls.

These are candidate checks, not guaranteed outcomes. A failed check may reveal a bad metric, an unsuitable backbone, insufficient data, or a mismatch between the intended concept and the probe.

## 5. Candidate first experiment

### Aim

Establish whether `D`, `R`, `A`, and `I` can be measured distinctly and reproducibly on one controlled dataset and one frozen backbone before comparing which quantity predicts OOD gaps.

### Data and model

- Start with Shapes3D only if it is available under a compatible license and has adequate support for the selected factor combinations. Otherwise compare dSprites or Causal3DIdent based on the exact intervention and domain design needed.
- Choose a single pretrained backbone for engineering feasibility, but treat the result as a protocol pilot, not a model-general conclusion.
- Train a declared downstream prediction head for the target concept. If the head is a linear probe, all decision-level intervention claims concern the backbone-plus-probe pipeline.

### Split design

- Choose a target concept and domain factor separately; do not use the same factor as both.
- Prefer held-out factor ranges or a designed collection of domains over arbitrary bins alone. If using azimuth bins, quantify adjacency and dependence; 15 bins are not automatically 15 independent observations.
- Fix train/validation/test splits before fitting probes or choosing hyperparameters. Keep images from paired counterfactual settings grouped to prevent leakage.
- Ensure every domain has sufficient, balanced examples for the target concept. Report class counts and factor coverage.

### Measurements

- `D`: domain-specific probe performance on held-out examples, with probe capacity and tuning budget fixed.
- `R`: complete directed cross-domain readout-transfer matrix, including the raw numerator, target-domain reference, and uncertainty. Treat ratios as one summary only; inspect instability when the reference performance is low.
- `A`: cosine or subspace similarity as descriptive geometry only, with centering/whitening choices pre-registered and sensitivity reported.
- `I`: activation intervention effects on the declared downstream head, evaluated on paired counterfactuals and reported as dose-response curves. Include random-direction, unrelated-factor, and matched-norm controls; distinguish removal from insertion/replacement.
- Performance gap: define precisely which model, training split, and evaluation distribution produce ID and OOD performance. Do not assume a factor-bin probe gap equals deployment OOD risk.

### Analysis

First ask whether the quantities are empirically distinguishable and reliable across seeds and split choices. Only then ask whether any quantity predicts per-domain or per-shift performance gaps. For a small number of correlated domains, avoid treating nominal bins as independent samples; use grouped resampling or repeated generative splits, and report uncertainty rather than relying on a single Spearman correlation.

## 6. Claim ladder

Do not jump straight to the strongest interpretation. Possible claims, from narrower to stronger:

1. **Measurement claim:** specified readout and intervention metrics are reproducible in a controlled factorized setting.
2. **Functional claim:** intervention on a specified feature/direction has a target-specific effect on the declared model pipeline.
3. **Predictive claim:** one or more measurements predict performance under a specified domain shift, beyond baseline readout accuracy and domain difficulty.
4. **Mechanistic claim:** the measured component is part of a stable internal mechanism. This requires stronger tests across interventions, contexts, and alternative parameterizations.
5. **World-causal claim:** the feature corresponds to a causal variable in the external data-generating process. This requires explicit assumptions and evidence about that process.

The first paper can make a strong contribution at levels 1-3 without claiming levels 4-5.

## 7. Important design risks to resolve

- **D/R mathematical coupling:** if the transfer score is normalized by the target-domain probe accuracy, then `D` appears in the denominator. Keep raw transfer, target reference, absolute transfer gap, and any normalized score visible; do not interpret a D-vs-R comparison without analyzing this dependence.
- **Probe dependence:** decodability depends on probe family, regularization, sample size, and representation coordinates. Include a fixed linear probe as the primary operational definition and a small robustness check (for example, regularized linear variants); do not silently equate it with all information in the representation.
- **Head dependence of intervention:** the probe can create a direction of use that was not part of the backbone's original task. State whether the object of study is the backbone, a pretrained task model, or a frozen-backbone-plus-trained-head pipeline.
- **Intervention validity:** arbitrary vector edits may leave the activation manifold. Prefer paired activation replacement or renderer-grounded counterfactuals where feasible, and include magnitude-matched controls.
- **Domain count and dependence:** correlated bins from one generative factor do not provide independent evidence. Use multiple shift constructions or datasets before broad claims.
- **Label semantics:** a renderer factor is known by construction, but a downstream semantic concept and its relation to deployment tasks still require justification.

## 8. Decisions for the next discussion

1. What exact prediction is the model making in the pilot: a Shapes3D factor, or a meaningful downstream visual task?
2. Is the primary object the pretrained backbone, a pretrained task model, or a frozen backbone with a trained head?
3. Which intervention should define the first functional effect: removal, paired counterfactual activation replacement, or both?
4. Which factor is the target concept, and which independent factor defines the shift?
5. Is the first paper primarily a measurement/protocol paper, or does it already make a predictive claim about OOD gaps?

Until these are settled, retain the existing experiment skeleton as historical context and do not freeze a C metric or a causal-use claim.

