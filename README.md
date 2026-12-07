# Next-Hour Bike-Sharing Demand Forecasting and High-Demand Alerts

**ECE 539 (Introduction to Artificial Neural Networks), Fall 2026 · Team G02 · UW–Madison**

Bike-sharing operations planners need to know how busy the next hour will be before it starts.
This project predicts the next hour's total rentals from recent weather, recent rentals and the calendar.
It then labels the hour as Low, Medium or High demand and raises an alert for High.

The full system runs in **[`P4/project.ipynb`](P4/project.ipynb)**: data preparation, both neural networks, the alert rule and every result.
It extends [`P1/project.ipynb`](P1/project.ipynb), where NN 1 and NN 2 are developed and evaluated.

## System

The system has three connected components. Two of them are neural networks trained by the team.

```mermaid
flowchart LR
    A["Weather of the previous 3 hours<br/>temp, hum, windspeed (9 values)"] --> B["NN 1: residual MLP<br/>9 → 32 → 16 → 3"]
    B -->|"next-hour temp, hum, windspeed"| C["NN 2: MLP<br/>12 → 32 → 16 → 1"]
    D["Previous-hour rentals<br/>+ target-hour calendar"] --> C
    C -->|"predicted rentals"| E["Alert rule<br/>P50 = 119, P90 = 372"]
    E --> F["Low / Medium / High<br/>+ high-demand alert"]
```

| # | Component | Type | Input | Output | Training |
|---|---|---|---|---|---|
| 1 | Weather forecaster (NN 1) | Residual MLP: predicts the change from the latest reading and adds it back | Temperature, humidity and wind speed for the previous 3 hours | Next-hour temperature, humidity and wind speed | Adam + MSE, early stopping on validation loss; frozen afterwards |
| 2 | Demand forecaster (NN 2) | MLP, 2 hidden layers | NN 1's 3 forecasts, previous-hour rentals, 8 calendar features (hour, month and weekday as sine/cosine pairs; working-day and holiday flags) | Next-hour total rentals | Adam + MSE, early stopping on validation loss; NN 1 stays frozen |
| 3 | Demand alerts | Rule (non-neural) | NN 2's predicted rentals | Demand level and alert flag | None: thresholds are the 50th and 90th percentiles of training-period rentals |

Weather values are the dataset's normalized 0–1 values. Scalers and thresholds are fitted on training data only.

### Example: one test hour through the system

Saturday, 2012-09-01, predicting 10:00 (test set):

| Stage | Output |
|---|---|
| NN 1 input | 07:00 (0.74, 0.58, 0.1343), 08:00 (0.76, 0.58, 0.2537), 09:00 (0.76, 0.58, 0.194) |
| NN 1 forecast for 10:00 | temp 0.768, hum 0.564, windspeed 0.211 (actual: 0.78, 0.55, 0.194) |
| NN 2 prediction | 366.7 rentals (previous hour: 237; actual: 417) |
| Alert rule | Medium, no alert. The actual hour was High, so this is a missed alert. |

## Data

[UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), hourly file `hour.csv` (included in this repository).
It has 17,379 hourly records from Capital Bikeshare (Washington, D.C.) for 2011–2012. The dataset is licensed under CC BY 4.0.

Each sample needs three consecutive previous hours, which leaves 17,153 samples. We split them by time:

| Split | Target hours | Samples | Used for |
|---|---|---|---|
| Train | 2011-01-01 03:00 – 2012-04-30 23:00 | 11,328 | Fitting models, scalers and alert thresholds |
| Validation | 2012-05-01 03:00 – 2012-08-31 23:00 | 2,949 | Early stopping and model selection |
| Test | 2012-09-01 03:00 – 2012-12-31 23:00 | 2,870 | Final evaluation only |

The first three hours of the validation and test periods are dropped, so no input window crosses a split boundary.

## Results (test set)

**NN 1, weather forecast.** MAE on the normalized scale. The persistence baseline copies the last observed hour.

| Variable | Persistence | Standard MLP | Residual MLP |
|---|---|---|---|
| Temperature | 0.01439 | 0.01501 | **0.01408** |
| Humidity | 0.03870 | 0.03888 | **0.03783** |
| Wind speed | 0.05737 | 0.05476 | **0.05473** |

The residual MLP was chosen on validation error. On the test set it is the best for all three variables, but only 2–5% better than persistence.

**NN 2, rentals: does forecast weather help?** This is the controlled comparison. The two NN 2 models have the same architecture, training budget and splits, and are trained separately. Only the weather input differs.

| NN 2 weather input | MAE | RMSE | R² |
|---|---|---|---|
| Latest observed weather (persistence) | **36.222** | **58.371** | **0.928** |
| NN 1 residual forecast (full system) | 36.660 | 59.071 | 0.926 |

**Alerts.** Of the 2,870 test hours, 678 are actually High. High is the positive class.

| NN 2 weather input | Alerts raised | Correct | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Latest observed weather | 610 | 579 | 0.949 | 0.854 | 0.899 |
| NN 1 residual forecast (full system) | 606 | 574 | 0.947 | 0.847 | 0.894 |

**Main findings**

- Forecast weather does not beat the latest observed weather, either for rentals or for alerts. Weather changes little within one hour, and previous-hour rentals and the time of day carry most of the signal.
- Alerts are usually right (precision 0.95), but about 15% of High hours are missed. There are 104 missed alerts and only 32 false alarms, because NN 2 underestimates sharp rises.
- 56 of the 104 missed hours were predicted within 10% of the alert threshold. Missed alerts cluster just before and after the commute peaks (7, 9, 19 and 20 h) and at 12 h.

## How to run

Requirements: Python 3.12. The reported results were produced on an Apple-silicon Mac (PyTorch MPS) with the package versions in [`requirements.txt`](requirements.txt).

```bash
git clone https://github.com/YileiJ/bike-demand-forecasting.git
cd bike-demand-forecasting
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyterlab
cd P4
jupyter lab project.ipynb
```

Run all cells from top to bottom. The notebook reads `../hour.csv`, so start it from the `P4/` folder. A full run takes about a minute on an Apple M4 laptop.

To rerun without opening Jupyter, write the result to a new file so the saved outputs stay untouched:

```bash
cd P4
jupyter nbconvert --to notebook --execute project.ipynb --output project_rerun.ipynb
```

Notes:

- The notebook picks CUDA, then Apple MPS, then CPU, and fixes the random seed to 42. Rerunning on the same setup reproduced every reported number. Other devices may give slightly different values.
- The first code cell runs `%pip install` for the same packages. It is safe to run again, or you can skip it if `requirements.txt` is already installed.
- No trained weights are stored. Every model is retrained when the notebook runs, and all results are saved as outputs in `P4/project.ipynb`.

## Repository layout

```
.
├── hour.csv            UCI Bike Sharing Dataset, hourly records (input data)
├── requirements.txt    Package versions used for the reported results
├── P1/project.ipynb    NN 1 and NN 2: data preparation, training and evaluation
├── P4/project.ipynb    Full system: the P1 notebook plus Part 3 (demand alerts), with all results
├── P3/                 Earlier NN 1 and NN 2 experiments (superseded by P1/project.ipynb)
├── P2/                 Teammate workspace
└── final/              Final integrated deliverable (see final/README.md)
```

## Limitations

- Forecast weather gave no measurable gain over the latest observed weather.
- The model underestimates sharp rises in demand, so most alert errors are missed peaks.
- NN 2 is trained on NN 1's forecasts for training-period hours. These in-sample forecasts may be more accurate than NN 1's forecasts on new data.
- The dataset has no station inventory, so the system predicts total rentals, not where bikes should be moved.
- All results come from one random seed.

## References

- Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*. https://arxiv.org/abs/1512.03385. This is the idea behind NN 1's residual design.
- Udacity, *first-neural-network* project: an hourly bike-rental prediction example that informed NN 2. https://github.com/udacity/deep-learning/tree/master/first-neural-network
