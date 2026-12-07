Workspace for Penghui C

## `project.ipynb`: full system with Part 3 (demand alerts)

`project.ipynb` is `P1/project.ipynb` (data preparation, NN 1 and NN 2, unchanged) with **Part 3: Demand Analysis and High-Demand Alerts** added at the end. Part 3 is 9 cells, and the notebook is already run with all outputs saved.

Part 3 is the third component of the system. It is a rule, not a neural network:

- **Thresholds:** the 50th and 90th percentiles of training-period rentals, P50 = 119 and P90 = 372.
- **Levels:** NN 2's predicted rentals are labeled Low (below 119), Medium (119 up to 372) or High (372 or more). A High prediction raises an alert.
- **Evaluation:** alert precision, recall and F1 on the test set, a 3-level confusion matrix, the 2012-09-01 10:00 example, an analysis of missed alerts and average rentals by hour.

Test-set results (2,870 hours, 678 actually High):

| NN 2 weather input | Alerts raised | Correct | Precision | Recall | F1 |
|---|---|---|---|---|---|
| NN 1 residual forecast (full system) | 606 | 574 | 0.947 | 0.847 | 0.894 |
| Latest observed weather | 610 | 579 | 0.949 | 0.854 | 0.899 |

Run it from this folder (`cd P4`), because it reads `../hour.csv`. Rerunning it from the top reproduces the Part 1 and Part 2 results in `P1/project.ipynb` exactly.
