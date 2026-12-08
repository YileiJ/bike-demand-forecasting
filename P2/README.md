# P2 — Yuki Li

**ECE 539 · Fall 2026 · Team G02**

My contributions to the bike-demand forecasting project focused on data preparation, the persistence baseline for weather forecasting (NN1), and comparisons of different hidden-layer widths for rental-demand prediction (NN2).

## 1. Data Preparation

I contributed to preparing the hourly bike-sharing data for the forecasting pipeline. This work supported the construction of historical weather inputs, next-hour prediction targets, and rental-demand features.

The shared data pipeline uses:

- Temperature, humidity, and wind speed from the previous three consecutive hours as NN1 inputs.
- Next-hour temperature, humidity, and wind speed as NN1 targets.
- The previous hour's rental count and target-hour calendar features alongside weather inputs for NN2.
- Chronological training, validation, and test partitions, with preprocessing scalers fitted on training data only.

Correct timestamp alignment is important: all features must correspond to information available when predicting the target hour. For example, predicting 10 a.m. weather uses observations from 7–9 a.m., while the actual 10 a.m. weather is used for evaluation.

## 2. NN1 Persistence Baseline

I worked on the persistence baseline used to evaluate the neural weather-forecasting models. Persistence predicts that the next hour's weather will equal the latest observed weather:

```text
predicted temperature at t = observed temperature at t − 1
predicted humidity at t    = observed humidity at t − 1
predicted wind speed at t  = observed wind speed at t − 1
```

This method requires no model training. It provides a useful reference because weather often changes relatively little over one hour.

The baseline is compared with the standard and residual MLPs on the same forecasting samples. Comparing errors for each weather variable helps determine whether the neural models improve on simply reusing the latest observations.

Persistence also provides an interpretable starting point for the residual NN1: the residual model adds a learned correction to the latest weather observation.

## 3. NN2 Hidden-Layer Width Comparison

I also worked on comparing different hidden-layer widths for NN2, which predicts the next hour's total bike-rental count (`cnt`). The purpose of this experiment was to investigate how model capacity affects rental-demand prediction and whether a wider network provides enough improvement to justify its additional parameters.

The architectures considered are:

| Configuration | Architecture | Trainable parameters |
| --- | --- | ---: |
| Smaller network | 12 → 16 → 8 → 1 | 353 |
| Original network | 12 → 32 → 16 → 1 | 961 |
| Wider network | 12 → 64 → 32 → 1 | 2,945 |

All three architectures have two hidden layers with ReLU activations and one regression output. Parameter counts include weights and biases. This comparison changes hidden-layer width while keeping network depth and input/output dimensions unchanged.

In the shared pipeline, NN2 combines weather inputs with the previous hour's rental count and target-hour calendar features. The calendar features include sine/cosine encodings of hour, month, and weekday, plus working-day and holiday indicators.

The width comparison addresses the following questions:

- Does increasing the number of hidden units improve validation performance?
- Does a wider model reduce training error without improving validation error, suggesting overfitting?
- Can a smaller model achieve comparable performance with fewer parameters?

Validation results should guide architecture selection, with the held-out test set reserved for final evaluation. Interpreting the effect of width requires keeping the weather-input source, data partitions, preprocessing procedure, and training settings consistent across the compared models.

### Validation Results

Only NN2 hidden-layer widths were changed in these experiments. Other settings were kept unchanged.

| Hidden layers | Persistence MAE | Persistence RMSE | Forecast MAE | Forecast RMSE |
|---|---:|---:|---:|---:|
| 32, 16 (original) | 35.683 | 54.398 | 36.827 | 55.622 |
| 64, 32 | 40.854 | 63.431 | 40.682 | 64.425 |
| 16, 8 | 42.118 | 63.124 | 40.899 | 61.183 |

“Persistence” uses the latest observed weather as the next-hour weather prediction. “Forecast” uses weather predictions from the residual NN1. Both methods use NN2 to predict rental counts. Lower MAE and RMSE indicate better performance.

### Conclusion

Neither width variant improved validation performance over the original 32–16 model in these runs. These results support keeping the original architecture. Results are based on one seed and have not been checked across different seeds.

The notebooks include saved validation outputs. NN2 test evaluation was not run for these variants. To run the notebooks in Colab, upload hour.csv to /content/hour.csv.

## 4. Contribution to the Integrated System

These contributions support both stages of the forecasting pipeline. Data preparation establishes consistent inputs and targets, the persistence baseline provides a reference for NN1, and the NN2 width comparison examines the relationship between model capacity and rental-demand prediction performance.

## Additional NN2 Architecture Experiment: 32–64–8

This experiment changed NN2's hidden layers from 32–16 to 32–64–8, while keeping the other settings unchanged. Unlike the earlier width experiments, this model has three hidden layers.

Notebook: [P2_nn2_width_32_64_8.ipynb](P2_nn2_width_32_64_8.ipynb)

### Validation Results

Both methods below use the same 32–64–8 NN2 architecture, with different weather inputs.

| Weather input | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence weather (baseline) | 39.510 | 59.838 | 0.925818 |
| Residual NN1 weather forecasts | 38.157 | 58.268 | 0.929660 |

### Conclusion

With this architecture, using NN1 weather forecasts reduced validation MAE by about 3.4% and RMSE by about 2.6% compared with persistence weather. This suggests that NN1 forecasts helped rental prediction in this run.

However, this architecture did not outperform the original 32–16 model, whose forecast-based validation MAE was 36.827 and RMSE was 55.622. These results are from a single seed.

The notebook includes saved validation outputs. NN2 test evaluation was not run for this architecture experiment.
