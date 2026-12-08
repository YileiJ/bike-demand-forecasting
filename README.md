# Next-Hour Bike-Sharing Demand Forecasting and High-Demand Alerts

**ECE 539 · Fall 2026 · Team G02**

This project predicts next-hour bike-rental demand using recent weather, recent rental counts, and calendar information. It then converts the predicted count into a demand level and a high-demand alert.

**Final implementation and saved results:** [final/project.ipynb](final/project.ipynb).

Our main question is whether predicting next-hour weather improves rental-demand prediction compared with simply using the latest observed weather.

## System Overview

```text
Weather at t−3, t−2, and t−1
          ↓
NN1: next-hour weather forecasting
          ↓
Predicted weather at t + rental count at t−1 + calendar features at t
          ↓
NN2: next-hour rental-demand forecasting
          ↓
Predicted rental count at t
          ↓
Part 3: fixed demand thresholds
          ↓
Low / Medium / High demand + high-demand alert
```

Here, `t` is the hour being predicted. Actual weather and rental counts at `t` are targets for training or evaluation, not inference inputs.

## Data and Preparation

We use the [UCI Bike Sharing Dataset](https://doi.org/10.24432/C5W894), with 17,379 hourly records from 2011–2012. The input file is [`hour.csv`](hour.csv).

- Construct timestamps from `dteday` and `hr`, sort chronologically, and check for duplicate timestamps.
- Build windows containing three consecutive preceding hours; exclude windows with missing hours.
- Preserve the target timestamp throughout the pipeline.
- Fit all additional standardization parameters on training data only.
- Exclude target-hour `cnt`, `casual`, and `registered` from prediction inputs.

`cnt` is the total number of rentals during an hour, not the number of bicycles available at a station. Weather metrics below use the dataset's normalized CSV scale, not degrees Celsius or physical wind-speed units.

### Chronological Partitions

| Partition | Target timestamps | Samples |
| --- | --- | ---: |
| Training | Jan 1, 2011, 03:00 – Apr 30, 2012, 23:00 | 11,328 |
| Validation | May 1, 2012, 03:00 – Aug 31, 2012, 23:00 | 2,949 |
| Test | Sep 1, 2012, 03:00 – Dec 31, 2012, 23:00 | 2,870 |

The first three hours of the validation and test periods are excluded so their history windows stay within their respective partitions. Validation loss selects model checkpoints; the test set is used for reporting results.

## Part 1: Weather Forecasting — NN1

### Input, Target, and Output

Each sample uses the following ordered vector:

```text
X1(t) = [
  temp(t−3), hum(t−3), windspeed(t−3),
  temp(t−2), hum(t−2), windspeed(t−2),
  temp(t−1), hum(t−1), windspeed(t−1)
]

y1(t) = [temp(t), hum(t), windspeed(t)]
```

| Item | Shape | Meaning |
| --- | --- | --- |
| Input | `(N, 9)` | Three weather variables × three preceding hours |
| Training/evaluation target | `(N, 3)` | Actual weather at target hour `t` |
| Prediction | `(N, 3)` | Predicted weather at target hour `t` |

`N` denotes the number of samples or the batch size. Training arrays have shapes `(11328, 9)` and `(11328, 3)`.

### Compared Methods

| Method | Architecture / rule |
| --- | --- |
| Persistence | Copy the three observations at `t−1`; no training |
| Standard MLP | `9 → 32 → 16 → 3`, ReLU hidden activations |
| Residual MLP | `9 → 32 → 16 → 3` correction network, ReLU hidden activations, plus latest weather |

The residual model computes:

```text
predicted weather(t) = observed weather(t−1) + learned correction
```

Its correction layer is initialized to zero, so the untrained model initially reproduces persistence. The latest observation is converted into the target standardization space before adding the correction. Final predictions are inverse-transformed to the CSV scale.

The residual NN1 is selected using validation performance and remains fixed during NN2 training. Its predictions are passed forward as `pred_temp`, `pred_hum`, and `pred_windspeed`, indexed by target timestamp.

### Held-Out Weather Results

| Variable | Method | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| Temperature | Persistence | 0.01439 | 0.02285 | 0.97695 |
| Temperature | Standard MLP | 0.01501 | 0.02126 | 0.98004 |
| Temperature | Residual MLP | 0.01408 | 0.02056 | 0.98133 |
| Humidity | Persistence | 0.03870 | 0.05739 | 0.88570 |
| Humidity | Standard MLP | 0.03888 | 0.05306 | 0.90229 |
| Humidity | Residual MLP | 0.03783 | 0.05225 | 0.90525 |
| Wind speed | Persistence | 0.05737 | 0.08224 | 0.53195 |
| Wind speed | Standard MLP | 0.05476 | 0.07372 | 0.62394 |
| Wind speed | Residual MLP | 0.05473 | 0.07369 | 0.62420 |

Residual NN1 has the lowest MAE and RMSE for all three variables in this run. Its MAE improvement over persistence is approximately 2–5%.

## Part 2: Rental-Demand Forecasting — NN2

### Input, Target, and Output

The final NN2 uses this ordered input vector:

```text
X2(t) = [
  weather_temp, weather_hum, weather_windspeed,
  cnt(t−1),
  hr_sin(t), hr_cos(t),
  mnth_sin(t), mnth_cos(t),
  weekday_sin(t), weekday_cos(t),
  workingday(t), holiday(t)
]

y2(t) = [cnt(t)]
```

| Input group | Values | Time/source |
| --- | ---: | --- |
| Weather | 3 | NN1 forecast for `t`, or observations at `t−1` for the baseline |
| Recent demand | 1 | Actual rental count at `t−1` |
| Cyclic calendar features | 6 | Sine/cosine pairs for target hour, month, and weekday |
| Calendar indicators | 2 | Target-hour working-day and holiday flags |
| **Total** | **12** | |

Calendar angles are `2π × hour / 24`, `2π × (month−1) / 12`, and `2π × weekday / 7`. Sine/cosine pairs represent the cyclic relationship between adjacent times across period boundaries.

| Item | Shape | Meaning |
| --- | --- | --- |
| Input | `(N, 12)` | Weather, previous-hour demand, and target-hour calendar |
| Training/evaluation target | `(N, 1)` | Actual target-hour total rentals |
| Model output | `(N, 1)` | Standardized rental-count prediction |
| Inverse-transformed evaluation output | `(N,)` | Continuous prediction in rentals per hour |

Training inputs and targets have shapes `(11328, 12)` and `(11328, 1)`. Predictions remain continuous for regression evaluation.

### Final Architecture and Comparison

**NN2 architecture: `12 → 32 → 64 → 8 → 1`**, with ReLU after each hidden layer and a linear regression output.

We train two separate NN2 models:

1. **Persistence weather + NN2:** uses the latest observed weather.
2. **Residual weather + NN2:** uses forecasts from the fixed residual NN1.

Both use the same architecture, chronological partitions, and training settings. Each has its own fitted scalers and learned weights. This is a comparison of independently trained models, not a weather-input substitution within one fixed NN2.

NN2 is a standard MLP; “residual weather” refers to its NN1 weather inputs.

### Held-Out Rental-Demand Results

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Persistence weather + NN2 | 40.158 | 65.496 | 0.91 |
| Residual weather + NN2 | 39.956 | 65.261 | 0.91 |

Residual weather reduces MAE by approximately **0.50%** and RMSE by **0.36%**. R² is rounded to two decimal places and is not an accuracy percentage. The observed downstream improvement is small.

## Training Settings

The neural models use Adam with learning rate `0.001`, MSE on standardized targets, batch size `128`, and up to `200` epochs. Early stopping uses validation loss with patience `20`; the best validation weights are restored. The notebook uses seed `42`.

Best checkpoints are held in memory with `deepcopy(model.state_dict())`. The notebook does not export persistent model checkpoint files; a fresh kernel requires rerunning training.

## Part 3: Demand Levels and High-Demand Alerts

This is a non-neural rule-based component. It receives NN2's predicted count and produces a demand level and a Boolean alert.

### Input and Output Contract

| Item | Shape / type | Meaning |
| --- | --- | --- |
| Input | One predicted count per target timestamp; `(N,)` | NN2 output in rentals per hour |
| Demand-level output | `N` categorical labels | `Low`, `Medium`, or `High` |
| Alert output | `N` Boolean values | `True` when predicted demand is `High` |
| Evaluation reference | Actual count at each target timestamp | Converted using the same thresholds |

There is no learned target or additional neural-network training in Part 3. Thresholds are calculated from training-period actual rental counts only:

| Demand level | Rule | Alert |
| --- | --- | --- |
| Low | Count < 119 | No |
| Medium | 119 ≤ count < 372 | No |
| High | Count ≥ 372 | Yes |

The boundaries are the training P50 (**119**) and P90 (**372**). They define high demand relative to historical rentals, not station capacity or a demonstrated bicycle shortage.

### Held-Out Alert Results

There are **678 actual High-demand hours** among the 2,870 test samples.

| Model | Level accuracy | Alerts raised | Correct alerts | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence weather + NN2 | 0.904 | 602 | 566 | 0.940 | 0.835 | 0.884 |
| Residual weather + NN2 | 0.900 | 607 | 567 | 0.934 | 0.836 | 0.882 |

The residual-weather system has **111 missed alerts** and **40 false alarms**. All missed High hours were classified as Medium. Of the misses, 65 had predictions within 10% below the High threshold. The largest missed-alert counts occur at 20:00 (19), 12:00 (16), and 19:00 (14).

Slightly better rental-count MAE and RMSE did not produce better alert F1. Regression error and decisions at a fixed threshold measure different aspects of performance.

Part 3 also provides a three-level confusion matrix, an hourly alert/outcome table, a first-week visualization, and training-period hourly demand summaries.

## End-to-End Example

For **September 1, 2012, at 10:00**:

| Stage | Input | Output / reference |
| --- | --- | --- |
| NN1 | Weather at 07:00, 08:00, and 09:00; 9 values | Forecast `[0.768, 0.564, 0.211]` for temperature, humidity, and wind speed |
| Weather evaluation | NN1 forecast | Actual weather `[0.780, 0.550, 0.194]` |
| NN2 | Forecast weather + 09:00 rental count + 10:00 calendar features; 12 values | Approximately **317 rentals**, versus **417 actual rentals** |
| Part 3 | Predicted count 317 | Medium; no alert |
| Alert evaluation | Actual count 417 ≥ 372 | High; the prediction produces a **missed alert** |

## Limitations

- NN2 training weather forecasts are generated by applying NN1 to its own training inputs. These in-sample predictions may be more accurate than unseen forecasts. Rolling or out-of-fold forecasts would strengthen this setup.
- Results represent one seeded run. Multiple seeds are needed to assess whether the small differences are consistent.
- Fixed historical demand thresholds do not account for station-level capacity or operational costs. Lowering an alert threshold may improve recall but increase false alarms; any tuning should use validation data.
- The pipeline assumes the previous hour's observed weather and rental count are available. It evaluates one-hour-ahead prediction, not an autonomous multi-hour forecast.

## How to Run

From the repository root:

```bash
python -m pip install numpy pandas matplotlib scikit-learn torch jupyter
cd final
jupyter notebook project.ipynb
```

Keep `hour.csv` in the repository root. Run the notebook with `final` as the working directory because it reads `../hour.csv`. Restart the kernel and run all cells in order to reproduce the full pipeline. CUDA, MPS, or CPU is selected automatically. Exact results may vary across hardware and package versions.

## Repository Organization

| Path | Purpose |
| --- | --- |
| `final/project.ipynb` | Final integrated implementation, saved outputs, and findings |
| `hour.csv` | Hourly bike-sharing dataset |
| `P1/` | Individual workspace: data preparation, residual NN1, and forecast-based NN2 integration |
| `P2/` | Individual workspace: data preparation, persistence NN1 baseline, and NN2 width comparisons |
| `P3/` | Individual workspace containing NN1 architecture and NN2 forecasting experiments |
| `P4/` | Individual workspace containing the integrated notebook and Part 3 demand/alert analysis |

Use the final notebook and the results in this README as the reference for the final submission; individual workspaces may contain earlier experiments and outputs.

## References and Related Work

1. **Udacity — Your First Neural Network**  
   https://github.com/udacity/deep-learning/tree/master/first-neural-network

   This educational project demonstrates a NumPy-based neural network
   for bike-rental prediction, including feature preprocessing and
   evaluation. It informed our approach to rental-demand forecasting.
   Our final implementation uses PyTorch and connects next-hour weather
   forecasting with rental-demand prediction.

2. **UCI Machine Learning Repository — Bike Sharing Dataset**  
   https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

   This is the original source of the hourly bike-sharing records used
   in our project. The dataset contains rental counts and weather and
   calendar information from Capital Bikeshare during 2011–2012.
   We constructed next-hour forecasting inputs and targets from these
   records without manual annotation.

3. **He et al. — Deep Residual Learning for Image Recognition**  
   https://arxiv.org/abs/1512.03385

   This paper provides background on residual learning. Our weather
   model uses a related idea: learning a correction to the latest
   weather observation instead of predicting the next-hour values
   directly. Our model is a small residual MLP, not the ResNet
   architecture proposed in the paper.
