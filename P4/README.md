# P4 — Penghui Chen

**ECE 539 · Fall 2026 · Team G02**

This folder documents my contribution to the bike-demand forecasting project: Part 3, which converts NN2's predicted rental count into a demand level and a high-demand alert, and the analysis of how well those alerts work.

Implementation and experiment outputs: [project.ipynb](project.ipynb). It is P1's notebook with Part 3 added as its last nine cells. The same Part 3 cells are used in the final notebook, [final/project.ipynb](../final/project.ipynb).

## 1. Demand Levels and Alert Rule

Part 3 is a non-neural, rule-based component. It receives one predicted count per target hour and returns a demand level and a Boolean alert.

The two thresholds are percentiles of **actual training-period rental counts** (11,328 samples). Validation and test data are not used:

| Demand level | Rule | Alert |
| --- | --- | --- |
| Low | count < 119 (P50) | No |
| Medium | 119 ≤ count < 372 | No |
| High | count ≥ 372 (P90) | Yes |

A count exactly at a threshold belongs to the higher level (`pd.cut` with `right=False`). The thresholds describe demand relative to the training history: High means the hour is in the busiest 10% of training hours. They do not represent station capacity or a demonstrated bicycle shortage.

## 2. When High Demand Occurs

I summarized training-period rentals by hour of day to see where alerts are expected:

| Hour | 08:00 | 12:00 | 16:00 | 17:00 | 18:00 | 19:00 | 20:00 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Average rentals | 299.9 | 205.0 | 253.9 | 378.2 | 350.1 | 254.0 | 182.7 |
| Share of hours that are High | 0.46 | 0.10 | 0.15 | 0.52 | 0.48 | 0.21 | 0.02 |

High demand in training is concentrated in the commute peaks (08:00 and 17:00–18:00). It almost never occurs from 21:00 to 06:00. The notebook includes the full 24-hour table and a bar chart.

## 3. Evaluation Method

Each test hour's actual count is converted with the same thresholds. With High as the positive class, every hour falls into one of four outcomes: correct alert, missed alert (actual High, predicted lower), false alarm (predicted High, actual lower), or correct no alert.

- **Precision** = correct alerts / alerts raised: how often an alert is right.
- **Recall** = correct alerts / actual High hours: how many busy hours are caught.
- **F1:** the harmonic mean of precision and recall.
- **Level accuracy:** agreement of all three levels, with a 3 × 3 confusion matrix.

I evaluated both NN2 models from Part 2 (persistence weather and residual NN1 weather), using two NN2 architectures: the final `12 → 32 → 64 → 8 → 1` network and the earlier `12 → 32 → 16 → 1` network in this folder's notebook. Part 3 also traces one example hour through the whole system, breaks errors down by hour of day, and plots the first test week with the thresholds and alert outcomes.

## 4. Alert Results

The test set has **2,870 hours**, and **678** of them are actually High.

| NN2 architecture | Weather input | Level accuracy | Alerts raised | Correct alerts | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `12 → 32 → 64 → 8 → 1` (final) | Persistence | 0.904 | 602 | 566 | 0.940 | 0.835 | 0.884 |
| `12 → 32 → 64 → 8 → 1` (final) | Residual NN1 | 0.900 | 607 | 567 | 0.934 | 0.836 | 0.882 |
| `12 → 32 → 16 → 1` (this folder) | Persistence | 0.907 | 610 | 579 | 0.949 | 0.854 | 0.899 |
| `12 → 32 → 16 → 1` (this folder) | Residual NN1 | 0.903 | 606 | 574 | 0.947 | 0.847 | 0.894 |

Confusion matrix of the final system (residual NN1 → final NN2):

| Actual \ Predicted | Low | Medium | High |
| --- | ---: | ---: | ---: |
| Low | 999 | 47 | 1 |
| Medium | 90 | 1,016 | 39 |
| High | 0 | 111 | 567 |

**End-to-end example.** On Saturday, September 1, 2012, at 10:00, the final system predicted 317 rentals (this folder's network: 366.7). Both predictions are Medium, so no alert was raised, but the actual count was 417 (High): a missed alert.

## 5. Analysis

- **Alerts are reliable but miss busy hours.** About 93–95% of alerts are correct, but about one in six High hours is missed. Missed alerts outnumber false alarms: 111 vs 40 for the final system and 104 vs 32 here.
- **Misses are under-predictions, often small ones.** Every missed High hour was predicted Medium, never Low. For the final system, the median shortfall is 75 rentals, and 65 of the 111 misses (59%) were predicted within 10% below the threshold (≥ 335). This suggests NN2 reacts late to sharp rises in demand.
- **Misses cluster where High demand was rare in training.** The final system's misses peak at 20:00 (19), 12:00 (16), 19:00 (14), and 09:00 and 10:00 (11 each). At 17:00 and 18:00, where training demand was often High, it missed only 2 and 0. Demand grew in the test period: 23.6% of test hours are High, against 10% of training hours by construction. At 20:00, for example, 26 test hours are High, while only 2% of training hours at 20:00 were.
- **Forecast weather does not improve alerts.** In the final notebook, residual NN1 weather lowers NN2's test MAE by only 0.2 rentals (39.956 vs 40.158). That is far smaller than the typical 75-rental shortfall of a missed alert, so it rarely moves a prediction across the threshold. Alert F1 with residual weather is the same or slightly lower in both architectures (0.882 vs 0.884; 0.894 vs 0.899).
- **The findings do not depend on the NN2 architecture.** Changing NN2 changed F1 by about 0.01 and the example prediction by 50 rentals, but the error pattern stays the same. Since each result comes from one seeded run, differences of this size are not conclusive.

### Limitations

- The thresholds are fixed from training data and do not adapt as overall demand grows, so the test period contains many more High hours than training.
- Lowering the alert threshold would likely recover some near-threshold misses but raise more false alarms. Any tuning should use the validation set, not the test set.
- The rule uses system-wide hourly totals. It does not model station-level capacity or the cost of a missed alert versus a false alarm.
- Results come from one seeded run; repeated runs are needed to compare models that differ by about 0.01 in F1.

## 6. Running the Notebook

From the repository root, install the required packages and open the notebook:

```bash
python -m pip install numpy pandas matplotlib scikit-learn torch jupyter
cd P4
jupyter notebook project.ipynb
```

Keep `hour.csv` in the repository root and run all cells in order with `P4` as the working directory. Part 3 uses NN2's predictions, so Parts 1 and 2 must run first. The notebook uses random seed 42 and selects CUDA, MPS, or CPU automatically; results may vary across devices and package versions. To reproduce the final-system numbers above, run [final/project.ipynb](../final/project.ipynb) from `final/`.
