
# P3 — Jacqueline Jiao

**ECE 539 · Fall 2026 · Team G02**

This folder documents my contributions to the bike-demand forecasting project: architecture experiments for weather forecasting (NN1), data preparation for rental-demand forecasting, and development of the initial rental-demand prediction model (NN2).

Implementation and experiment outputs:

- [nn1_architecture_experiments.ipynb](nn1_architecture_experiments.ipynb)
- [nn2_rental_forecasting.ipynb](nn2_rental_forecasting.ipynb)

## 1. Weather Forecasting Architecture Experiments — NN1

I experimented with different hidden-layer architectures for the Standard MLP and Residual MLP to investigate the effect of model capacity on next-hour weather forecasting.

Both models use nine input values from the previous three hours of temperature, humidity, and wind speed to predict three corresponding weather values for the next hour.

| Model | Original Architecture | Experimental Architecture |
| --- | --- | --- |
| Standard MLP | 9 → 32 → 16 → 3 | 9 → 64 → 32 → 3 |
| Residual MLP | 9 → 32 → 16 → 3 | 9 → 64 → 32 → 16 → 3 |

The Standard MLP directly predicts next-hour weather, while the Residual MLP learns a correction to the latest weather observation.

### Validation Results

| Model | Variable | Original MAE | Experimental MAE |
| --- | --- | ---: | ---: |
| Standard MLP | Temperature | **0.016149** | 0.016282 |
| Standard MLP | Humidity | 0.040328 | **0.039919** |
| Standard MLP | Wind speed | 0.056766 | **0.056622** |
| Residual MLP | Temperature | **0.015371** | 0.015558 |
| Residual MLP | Humidity | 0.039721 | **0.039471** |
| Residual MLP | Wind speed | 0.056927 | **0.056623** |

The experimental architectures reduced validation MAE for humidity and wind speed in both models, with improvements ranging from approximately 0.25% to 1.01%.

Temperature MAE increased slightly, suggesting that increasing model capacity does not consistently improve forecasting performance across all weather variables.

## 2. Data Preparation — NN2

I prepared the hourly records from the UCI Bike Sharing Dataset (`../hour.csv`) for rental-demand prediction:

- Constructed hourly timestamps and sorted records in chronological order.
- Created lagged weather features and previous-hour rental counts.
- Excluded records without a valid previous-hour observation.
- Selected target-hour calendar features: hour, month, weekday, working-day, and holiday.
- Implemented chronological training, validation, and test partitions.
- Standardized input features and rental-count targets using training statistics only to prevent data leakage.
- Converted the processed data into PyTorch tensors for model training.

The chronological data partitions are:

| Dataset | Period | Samples |
| --- | --- | ---: |
| Training | January 2011 – April 2012 | 11,468 |
| Validation | May – August 2012 | 2,952 |
| Test | September – December 2012 | 2,883 |

Each sample represents a target hour, with historical observations and calendar information used to predict its total rental count (`cnt`).

## 3. Rental-Demand Prediction — NN2

I implemented a standard MLP in PyTorch to predict next-hour bike rental demand.

The initial NN2 model uses **9 input features**:

| Input Category | Features | Number of Features |
| --- | --- | ---: |
| Weather | Temperature, humidity, wind speed | 3 |
| Historical demand | Previous-hour rental count | 1 |
| Calendar | Hour, month, weekday, working-day, holiday | 5 |
| **Total** | | **9** |

The model uses a **9 → 32 → 16 → 1** architecture with ReLU hidden activations and a single regression output representing the predicted rental count.

```text
Weather inputs (3)
Previous-hour rentals (1)  →  NN2 MLP  →  Predicted rental count (1)
Calendar features (5)
```

Weather persistence is used during initial development, where the previous hour's observed weather conditions serve as estimates of the target hour's weather.

For example, a rental prediction for 10 a.m. combines the weather conditions and rental count from 9 a.m. with the calendar features for 10 a.m.

This provides a persistence-based rental forecasting model for subsequent integration and comparison with NN1-generated weather forecasts.

## 4. Model Training and Evaluation — NN2

I implemented the training and validation pipeline using the following settings:

| Training Setting | Value |
| --- | --- |
| Framework | PyTorch |
| Loss function | Mean Squared Error (MSE) |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Epochs | 100 |
| Hidden activation | ReLU |

The training loop performs forward propagation, loss calculation, backpropagation, and parameter updates. Training and validation losses are recorded and visualized to monitor model performance.

Predicted rental counts are converted back to their original scale before calculating Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

### Initial Validation Results

| Metric | Value |
| --- | ---: |
| Training MSE (standardized) | 0.2880 |
| Validation MSE (standardized) | 0.7435 |
| Validation MAE | 86.29 |
| Validation RMSE | 126.48 |

Both training and validation losses decreased throughout the 100 training epochs. The notebook also displays actual and predicted rental counts for direct comparison.

## 5. Final System

The rental-demand forecasting component is part of a three-stage system:

1. **NN1 — Weather Forecasting:** predicts next-hour temperature, humidity, and wind speed.
2. **NN2 — Rental-Demand Forecasting:** predicts next-hour bike rental demand using weather inputs, historical rental counts, and calendar features.
3. **Demand Alerts:** classifies predicted rental demand and generates high-demand alerts.

The final system uses 12 NN2 input features, including sine/cosine encoding for hour, month, and weekday to preserve their cyclical structure.

The integrated system evaluates rental-demand forecasting with both persistence-based weather inputs and NN1-generated weather forecasts.

The complete implementation and final evaluation results are available in [final/project.ipynb](../final/project.ipynb).

## 6. Running the Notebooks

From the repository root, install the required packages:

```bash
python -m pip install numpy pandas matplotlib scikit-learn torch jupyter
```

Navigate to the P3 folder:

```bash
cd P3
```

To run the NN1 architecture experiments:

```bash
jupyter notebook nn1_architecture_experiments.ipynb
```

To run the NN2 rental-demand forecasting model:

```bash
jupyter notebook nn2_rental_forecasting.ipynb
```

Keep `hour.csv` in the repository root and run the notebook cells in order with `P3` as the working directory.

The notebooks include model implementations, training outputs, loss curves, and forecasting evaluation results.

