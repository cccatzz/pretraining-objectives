# Representation Diagnostics

Research code and experiment notes for studying what frozen visual representations make readable, reusable, and causally consequential for downstream decisions.

## Current research question

Do information availability, cross-domain readout portability, and interventionally measured feature effects provide distinct signals about out-of-distribution performance?

The terms `decodability`, `portability`, and `causal use` are kept separate until their operational definitions and validation tests are fixed. A probe's success alone is not evidence that the backbone itself uses the probed feature.

## Status

This repository starts as a research-design scaffold. No benchmark result or causal claim is implied yet. See [the Chapter 3 design note](docs/chapter-3-research-design-v0.md) for candidate definitions, risks, and an initial controlled experiment.

## Planned structure

- `docs/`: research question, protocol, decisions, and experiment records
- `src/`: reusable feature extraction and metric code, added after the protocol is agreed
- `tests/`: unit tests and synthetic sanity checks
- `configs/`: versioned experiment configurations
- `data/`, `outputs/`, and model weights: kept out of Git

## Reproducibility principles

- Freeze and evaluate the backbone consistently; record preprocessing and model versions.
- Split by generative factors or domains before fitting probes.
- Keep concept labels distinct from domain labels.
- Report full cross-domain transfer matrices, not only a single aggregate score.
- Validate intervention metrics with positive, negative, and specificity controls.
- Preserve seeds, configs, checkpoints' identifiers, and per-example predictions for every result.

