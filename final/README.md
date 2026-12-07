# Final integrated deliverable

The integrated system is in **[`../P4/project.ipynb`](../P4/project.ipynb)**. It extends [`../P1/project.ipynb`](../P1/project.ipynb) (NN 1 and NN 2) with Part 3 (demand alerts), and it contains all three connected components and their results:

1. **NN 1, weather forecaster:** a residual MLP. It uses the weather of the previous 3 hours to predict next-hour temperature, humidity and wind speed. It is trained, then frozen.
2. **NN 2, demand forecaster:** an MLP. It combines NN 1's forecast, the previous hour's rentals and target-hour calendar features to predict next-hour total rentals. It is trained with NN 1 frozen.
3. **Demand alerts:** a rule. It labels the predicted rentals Low, Medium or High, using the 50th and 90th percentiles of training-period rentals (119 and 372), and raises an alert for High.

Test-set summary (2,870 hours):

| Stage | Result |
|---|---|
| NN 1 (residual MLP) vs persistence, MAE | temp 0.01408 vs 0.01439 · hum 0.03783 vs 0.03870 · wind 0.05473 vs 0.05737 |
| NN 2 with NN 1 forecasts | MAE 36.660, RMSE 59.071, R² 0.926 |
| NN 2 with latest observed weather (comparison) | MAE 36.222, RMSE 58.371, R² 0.928 |
| Alerts (full system) | precision 0.947, recall 0.847, F1 0.894 |

The root [`README.md`](../README.md) has setup and run instructions, data splits, the full results and the limitations.
