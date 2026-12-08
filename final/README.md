# Final Submission

**ECE 539 · Fall 2026 · Team G02**

[project.ipynb](project.ipynb) contains the final integrated pipeline:

1. **NN1:** Predict next-hour weather from the previous three hours.
2. **NN2:** Predict rental demand using weather inputs, the previous
   hour's rental count, and target-hour calendar features.
3. **Part 3:** Convert predicted demand into Low / Medium / High
   levels and evaluate high-demand alerts.

The notebook includes training, evaluation results, visualizations,
and final findings.

## Running

Open `project.ipynb` with `final/` as the working directory.
Keep `hour.csv` in the repository root; the notebook reads
`../hour.csv`. Restart the kernel and run all cells in order.

See the [project README](../README.md) for input/output definitions,
dependencies, results, and references.
