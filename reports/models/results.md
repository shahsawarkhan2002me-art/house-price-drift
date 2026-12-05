# Model results

Sample: 30,000 sales per year, 330,000 rows, seed 42, 318 local authorities.

## Overall by design

| design | model | MdAPE | MAPE | within 10% | within 20% | R² (log) | MAE (£) | RMSE (£) |
|---|---|---|---|---|---|---|---|---|
| random | XGBoost | 17.0% | 23.4% | 31.4% | 56.7% | 0.777 | 76,840 | 154,014 |
| random | LightGBM | 17.2% | 23.6% | 31.1% | 56.3% | 0.774 | 77,294 | 154,430 |
| random | Random Forest | 18.1% | 24.8% | 29.6% | 54.2% | 0.755 | 80,404 | 159,309 |
| random | Hedonic regression | 20.6% | 27.4% | 26.1% | 48.9% | 0.709 | 89,145 | 176,005 |
| random | Area median | 21.2% | 28.7% | 25.2% | 47.5% | 0.688 | 89,536 | 170,981 |
| rolling | XGBoost | 17.7% | 24.2% | 30.1% | 55.1% | 0.742 | 87,820 | 173,314 |
| rolling | LightGBM | 17.7% | 24.1% | 30.1% | 55.1% | 0.743 | 87,683 | 173,260 |
| rolling | Random Forest | 18.6% | 25.0% | 28.6% | 53.0% | 0.721 | 91,119 | 179,815 |
| rolling | Area median | 20.4% | 26.2% | 25.7% | 49.1% | 0.653 | 98,901 | 192,159 |
| rolling | Hedonic regression | 21.5% | 28.9% | 24.8% | 47.0% | 0.674 | 101,281 | 192,285 |
| spatial | LightGBM | 27.1% | 35.6% | 20.0% | 38.4% | 0.477 | 116,011 | 228,371 |
| spatial | XGBoost | 27.4% | 36.0% | 19.9% | 38.1% | 0.464 | 116,877 | 228,900 |
| spatial | Area median | 27.9% | 38.7% | 19.2% | 37.2% | 0.489 | 116,419 | 217,595 |
| spatial | Random Forest | 30.9% | 41.6% | 17.4% | 34.0% | 0.346 | 126,945 | 239,851 |
| spatial | Hedonic regression | 31.9% | 43.8% | 16.7% | 32.6% | 0.382 | 125,460 | 232,277 |
| temporal | LightGBM | 20.4% | 24.9% | 25.3% | 49.1% | 0.674 | 96,089 | 184,609 |
| temporal | XGBoost | 20.5% | 25.0% | 25.2% | 48.9% | 0.673 | 96,380 | 184,156 |
| temporal | Random Forest | 21.4% | 25.8% | 24.1% | 46.9% | 0.646 | 99,791 | 192,675 |
| temporal | Hedonic regression | 21.7% | 28.8% | 24.4% | 46.6% | 0.665 | 101,936 | 192,621 |
| temporal | Area median | 24.6% | 28.4% | 19.9% | 40.5% | 0.554 | 110,254 | 203,595 |

## Spread of MdAPE across folds

| design | model | mean | std | min | max |
|---|---|---|---|---|---|
| random | Area median | 21.2% | 0.13% | 21.1% | 21.4% |
| random | Hedonic regression | 20.6% | 0.06% | 20.5% | 20.6% |
| random | LightGBM | 17.2% | 0.09% | 17.1% | 17.3% |
| random | Random Forest | 18.1% | 0.05% | 18.0% | 18.1% |
| random | XGBoost | 17.0% | 0.09% | 16.9% | 17.1% |
| rolling | Area median | 20.4% | 1.26% | 19.3% | 22.6% |
| rolling | Hedonic regression | 21.6% | 0.71% | 20.7% | 22.7% |
| rolling | LightGBM | 17.7% | 0.51% | 17.4% | 18.7% |
| rolling | Random Forest | 18.6% | 0.45% | 18.2% | 19.3% |
| rolling | XGBoost | 17.7% | 0.46% | 17.4% | 18.6% |
| spatial | Area median | 27.8% | 0.54% | 27.2% | 28.6% |
| spatial | Hedonic regression | 32.0% | 2.12% | 29.4% | 35.0% |
| spatial | LightGBM | 27.2% | 1.42% | 25.6% | 29.0% |
| spatial | Random Forest | 30.9% | 1.67% | 29.5% | 33.2% |
| spatial | XGBoost | 27.4% | 1.47% | 25.7% | 28.9% |
| temporal | Area median | 24.6% | nan% | 24.6% | 24.6% |
| temporal | Hedonic regression | 21.7% | nan% | 21.7% | 21.7% |
| temporal | LightGBM | 20.4% | nan% | 20.4% | 20.4% |
| temporal | Random Forest | 21.4% | nan% | 21.4% | 21.4% |
| temporal | XGBoost | 20.5% | nan% | 20.5% | 20.5% |

## Paired Wilcoxon signed-rank tests on absolute log errors

Negative median difference means `a` has smaller errors than `b`.

| comparison | design | model | a | b | n | median difference | share a better | p |
|---|---|---|---|---|---|---|---|---|
| best model vs other | random |  | xgboost | area_median | 330,000 | -0.0386 | 60.4% | 0 |
| best model vs other | random |  | xgboost | hedonic | 330,000 | -0.0298 | 60.1% | 0 |
| best model vs other | random |  | xgboost | random_forest | 330,000 | -0.0085 | 55.6% | 0 |
| best model vs other | random |  | xgboost | lightgbm | 330,000 | -0.0012 | 51.2% | 2.5e-78 |
| best model vs other | rolling |  | xgboost | area_median | 180,000 | -0.0342 | 59.3% | 0 |
| best model vs other | rolling |  | xgboost | hedonic | 180,000 | -0.0298 | 59.4% | 0 |
| best model vs other | rolling |  | xgboost | random_forest | 180,000 | -0.0085 | 54.8% | 0 |
| best model vs other | rolling |  | xgboost | lightgbm | 180,000 | 0.0001 | 49.9% | 0.2 |
| best model vs other | spatial |  | lightgbm | area_median | 330,000 | -0.0050 | 50.9% | 5.5e-24 |
| best model vs other | spatial |  | lightgbm | hedonic | 330,000 | -0.0388 | 62.1% | 0 |
| best model vs other | spatial |  | lightgbm | random_forest | 330,000 | -0.0384 | 67.8% | 0 |
| best model vs other | spatial |  | lightgbm | xgboost | 330,000 | -0.0025 | 52.2% | 2.6e-267 |
| best model vs other | temporal |  | lightgbm | area_median | 180,000 | -0.0494 | 64.3% | 0 |
| best model vs other | temporal |  | lightgbm | hedonic | 180,000 | 0.0054 | 48.8% | 0.58 |
| best model vs other | temporal |  | lightgbm | random_forest | 180,000 | -0.0095 | 56.0% | 0 |
| best model vs other | temporal |  | lightgbm | xgboost | 180,000 | -0.0010 | 50.9% | 5.3e-18 |
| random vs spatial | random/spatial | Area median | random | spatial | 330,000 | -0.0539 | 61.9% | 0 |
| random vs spatial | random/spatial | Hedonic regression | random | spatial | 330,000 | -0.0987 | 65.6% | 0 |
| random vs spatial | random/spatial | Random Forest | random | spatial | 330,000 | -0.1119 | 68.6% | 0 |
| random vs spatial | random/spatial | XGBoost | random | spatial | 330,000 | -0.0903 | 67.6% | 0 |
| random vs spatial | random/spatial | LightGBM | random | spatial | 330,000 | -0.0879 | 67.2% | 0 |
| rolling vs temporal | rolling/temporal | Area median | rolling | temporal | 150,000 | -0.0521 | 67.6% | 0 |
| rolling vs temporal | rolling/temporal | Hedonic regression | rolling | temporal | 150,000 | -0.0026 | 51.6% | 1.2e-78 |
| rolling vs temporal | rolling/temporal | Random Forest | rolling | temporal | 150,000 | -0.0478 | 62.8% | 0 |
| rolling vs temporal | rolling/temporal | XGBoost | rolling | temporal | 150,000 | -0.0506 | 61.7% | 0 |
| rolling vs temporal | rolling/temporal | LightGBM | rolling | temporal | 150,000 | -0.0512 | 62.0% | 0 |

## Chosen hyperparameters

```
{
  "random_forest": {
    "n_estimators": 100,
    "min_samples_leaf": 10,
    "max_features": 0.6,
    "max_samples": 0.3
  },
  "xgboost": {
    "n_estimators": 401,
    "max_depth": 10,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10
  },
  "lightgbm": {
    "n_estimators": 471,
    "num_leaves": 127,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "min_child_samples": 50
  }
}
```
