# House Prices — Advanced Regression Techniques: Workflow Guide

A technical summary of the end-to-end, leak-free regression pipeline implemented in [`house_prices_regression.ipynb`](house_prices_regression.ipynb) for the [Kaggle House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview) competition.

---

## 1. Problem Formulation & Evaluation Metric

The task is to predict residential property `SalePrice` (USD) in Ames, Iowa from 79 explanatory variables across **1,460 training** and **1,459 test** records.

The official evaluation metric is **Root Mean Squared Logarithmic Error (RMSLE)**:

$$
\text{RMSLE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left( \log(1 + \hat{y}_i) - \log(1 + y_i) \right)^2}
$$

By modeling $z_i = \log(1 + y_i)$ directly, minimizing RMSE on $z_i$ aligns training loss with the competition metric while compressing target skewness from `1.883` to `0.121`.

---

## 2. Validation Architecture

* **Target-Stratified Cross-Validation:** `log1p(SalePrice)` is discretized into 10 quantile strata (`pd.qcut(..., q=10)`) so every fold preserves the full price tail distribution:
  * **10-fold `StratifiedKFold`** for feature ablation and baseline benchmarking.
  * **5-fold `StratifiedKFold`** for precomputed leak-free Optuna hyperparameter search.
  * **30-fold `RepeatedStratifiedKFold(n_splits=10, n_repeats=3)`** for final model and ensemble selection.
* **5-Seed Tuning Stability Gate:** Both default and Optuna-tuned models are evaluated across 5 seeds (`[0, 7, 21, 42, 99]`) to verify whether tuning gains exceed seed-to-seed variance.

---

## 3. Leak-Free Preprocessing & Feature Engineering

All stateful transformations are encapsulated inside scikit-learn `BaseEstimator, TransformerMixin` transformers (`HousePricesFeatureEngineer`, `HousePricesPreprocessor`, `DataFrameColumnEncoder`) composed into a `Pipeline`:

1. **Schema & Domain Cleaning:** Fixes the `GarageYrBlt > 2010` (`2207` $\rightarrow$ `2007`) test-set typo and casts `MSSubClass` as a nominal string category.
2. **Structural Absence Encoding:** Maps `NA` to `"None"` for absence-coded categoricals (`PoolQC`, `Alley`, `Fence`, `FireplaceQu`, `Garage*`, `Bsmt*`, `MasVnrType`) and `0` for corresponding numeric areas/counts.
3. **Missingness Indicators & Fold-Safe Imputation:** Adds `LotFrontage_is_na` and `MasVnrType_is_na` (justified by $\chi^2$ tests against `SalePrice` quartiles), imputes `LotFrontage` using training-fold `Neighborhood` medians, and imputes remaining features with training-fold medians/modes.
4. **Domain & Group Features:**
   * Composite areas & ratios: `TotalSF`, `TotalBath`, `TotalPorchSF`, `SF_per_Room`, `Bsmt_Ratio`, `LivArea_Lot_Ratio`.
   * Age & quality interactions: `HouseAge`, `RemodAge`, `IsRemodeled`, `IsNew`, `OverallScore`, `QualxSF`.
   * Cyclical seasonality: `MoSold_sin`, `MoSold_cos`.
   * Fold-safe group aggregations: `GrLivArea_diff_nbhd`, `OverallQual_diff_nbhd`, and Leave-One-Out smoothed `Neighborhood_LOO`.
5. **Skew Compression & Rare-Category Grouping:** Applies `np.log1p` to training-fold skewed numeric features (`|skew| > 0.75`), `RobustScaler` to numericals, and `OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist")` to nominal categoricals.

---

## 4. Key Results

* **Feature Engineering Ablation (10-fold CV RMSE):**
  * Raw Preprocessed: `0.12582` (`LGBMRegressor`) / `0.12929` (`Ridge`)
  * `+ Domain Features & LOO Neighborhood`: `0.12351` (`LGBMRegressor`) / `0.12688` (`Ridge`)
* **30-fold `RepeatedStratifiedKFold` Comparison:**
  * **OOF-Weighted Voting Ensemble (`0.6228 × Tuned CatBoost + 0.2359 × Tuned SVR + 0.1228 × Tuned HuberRegressor + 0.0186 × Tuned ElasticNet`):** **`0.11453`** CV RMSE (`CV_Std = 0.01867`, `CV_MAE = 0.07420`, `CV_R2 = 0.91482`)
  * **Tuned CatBoost:** `0.11753` CV RMSE
  * **Stacking Ensemble (`RidgeCV`):** `0.11788` CV RMSE
  * **Tuned XGBoost:** `0.12187` CV RMSE
  * **Tuned HuberRegressor:** `0.12455` CV RMSE
  * **Tuned SVR:** `0.12476` CV RMSE
  * **Tuned LightGBM:** `0.12516` CV RMSE
  * **Tuned ElasticNet:** `0.12654` CV RMSE
* **Final Inference:** 30-fold `RepeatedStratifiedKFold` bagged test predictions averaged in `log1p` space before `np.expm1` back-transformation.

---

## 5. Reproduction Steps

1. Place `train.csv`, `test.csv`, and `sample_submission.csv` inside `data/`.
2. Install dependencies from the repository root `requirements.txt`.
3. Execute `house_prices_regression.ipynb` top-to-bottom (or run `jupyter nbconvert --to notebook --execute --inplace house_prices_regression.ipynb`).
4. Verify `submission.csv` is generated with `1,459` rows and columns `['Id', 'SalePrice']`.
