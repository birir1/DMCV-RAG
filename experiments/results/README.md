# DMCV-RAG Results

This directory contains numerical results and configuration details
transcribed from the submitted manuscript.

## Results files

| File | Contents |
|---|---|
| main_comparison.csv | Baseline comparison across DMCV-v1 and DMCV-v2 |
| partition_performance.csv | Training, validation, and test metrics with standard deviations |
| ablation_dmc_v2.csv | Component ablation results |
| latency_comparison.csv | End-to-end latency and abstention |
| comparative_evaluation.csv | Consolidated comparative evaluation |
| agent_invocation_rates.csv | Numerically reported agent invocation rates |
| controller_decision_regions.csv | Controller decision regions |
| controller_thresholds.json | Appendix B thresholds |
| implementation_configuration.json | Models, QLoRA, retrieval, hardware, and software |
| framework_specification.json | Agent responsibilities, controller actions, termination |
| results_index.json | Results inventory and provenance |

## Provenance

These are manuscript-reported results. They are not raw experimental
outputs and have not been independently reproduced by this repository.

The manuscript reports means and standard deviations over five seeds
for the main comparison and partition-level results.

## Missing source measurements

The supplied manuscript text does not provide numerical epoch-level
training-loss and validation-F1 trajectories. It also does not provide
all four agents' invocation rates. Those values must not be fabricated.

The controller decision regions in Section 4.5 and thresholds in
Appendix B.4 are preserved separately because their relationship
requires confirmation.
