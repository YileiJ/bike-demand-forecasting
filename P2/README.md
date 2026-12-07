## NN2 Width Experiments

Compared the original hidden-layer widths (32, 16) with
a wider model (64, 32) and a smaller model (16, 8).
Only NN2 widths were changed; other settings were kept unchanged.

### Validation Results

| Hidden layers | Persistence MAE | Persistence RMSE | Forecast MAE | Forecast RMSE |
|---|---:|---:|---:|---:|
| 32, 16 (original) | 35.683 | 54.398 | 36.827 | 55.622 |
| 64, 32 | 40.854 | 63.431 | 40.682 | 64.425 |
| 16, 8 | 42.118 | 63.124 | 40.899 | 61.183 |

“Forecast” refers to weather predictions from the residual NN1.

### Conclusion

Neither variant improved validation performance over the original
model in these runs, supporting retention of the original architecture.
Results are based on one seed and have not been verified across seeds.

The notebooks include saved validation outputs.
NN2 test evaluation was not run for these variants.
Run in Colab with hour.csv uploaded to /content/hour.csv.
