# End-to-End Machine Learning Workflow Guide — Kaggle Titanic Challenge

This guide documents the end-to-end machine learning methodology, statistical foundations, feature engineering, validation strategy, and model selection workflow implemented in [`titanic_survival_prediction.ipynb`](titanic_survival_prediction.ipynb) for the [Kaggle Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/overview) competition.

---

## 1. Workflow Architecture

The implementation is organized into eight modular stages designed for reproducibility and clarity:

1. **Problem Overview:** Define the binary classification objective (`Survived` $\in \{0, 1\}$), dataset schema, official evaluation metric (**Classification Accuracy**), and cross-validation protocol.
2. **Data Loading & Initial Inspection:** Audit shapes (`891` training rows, `418` test rows), data types, cardinality, duplicate checks, train/test ID overlap, and missingness percentages.
3. **Exploratory Data Analysis (EDA):**
   - **Target Balance:** `38.38%` survived vs. `61.62%` did not survive.
   - **Missingness Mechanism Analysis:** Chi-square tests verify whether missingness in `Cabin` and `Age` is informative rather than Missing Completely at Random (MCAR).
   - **Univariate & Outlier Diagnostics:** Skewness analysis, Tukey's IQR ($3\times$) rule, and Modified Z-score (MAD) diagnostics.
   - **Bivariate & Multivariate Analysis:** Survival rates across `Sex × Pclass`, `Embarked`, `Age`, `Fare`, and `FamilySize`, backed by Chi-square, Cramér's V, Mann-Whitney U, and Spearman rank correlation.
4. **Data Preprocessing & Cleaning:** All stateful imputations, quantile bin edges, scaling, and encoding are encapsulated inside `TitanicFeatureEngineer(BaseEstimator, TransformerMixin)` and `ColumnTransformer`, fit strictly on training folds.
5. **Feature Engineering & Selection:** Ablation testing (raw vs. engineered features) plus Filter (`VarianceThreshold`, `mutual_info_classif`), Embedded (L1 Logistic Regression, Random Forest), and **Out-of-Fold Permutation Importance**.
6. **Model Selection & Tuning:** Benchmark 10 diverse algorithms (`DummyClassifier`, `LogisticRegression`, `SVC`, `KNeighborsClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, `XGBClassifier`, `LGBMClassifier`, `CatBoostClassifier`), tune top families with Optuna, and compare against Soft Voting and Stacking ensembles.
7. **Model Evaluation & Comparison:** Train vs. CV gap monitoring, 5-fold learning curves, out-of-fold classification report, confusion matrix, probability-based ROC curve, and SHAP `TreeExplainer` interpretability.
8. **Final Pipeline & Submission:** Fit the selected end-to-end pipeline on `100%` of `train.csv`, validate test predictions, and export `submission.csv`.

---

## 2. Mathematical Foundations

### 2.1 Evaluation Metrics
- **Classification Accuracy** (official competition metric):

$$
\text{Accuracy} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = y_i)
$$

- **Log Loss (Binary Cross-Entropy)** (evaluates probability calibration):

$$
\text{LogLoss} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right]
$$

### 2.2 Statistical Hypothesis Tests
- **Chi-Square Test ($\chi^2$) & Cramér's V** for categorical associations (where $r$ and $c$ are the contingency table dimensions):

$$
V = \sqrt{\frac{\chi^2}{N \cdot (\min(r, c) - 1)}} \in [0, 1]
$$

- **Mann-Whitney U Test** for numerical features (`Age`, `Fare`), selected because it is non-parametric and robust to skewed distributions.

### 2.3 Transformations & Group Encoding
- **Log-1p Skewness Compression** (compresses the right-skewed tail of `FarePerPerson` without discarding legitimate high-fare 1st-class tickets):

$$
x' = \log(1 + \max(x, 0))
$$
- **Leave-One-Out Woman-Child-Group (`WCG_SurvRate`) Encoding:**
  Inside `fit(X, y)` only, survival counts of women and children (`Title != 'Mr'`) are aggregated by `Ticket` and `(Surname, Pclass, Fare)`. When transforming `X_train`, each passenger's own label is subtracted via Leave-One-Out (where $G_i$ is the set of women/children in passenger $i$'s training group; validation and test rows query training-fold statistics without self-subtraction):

$$
\text{WCG\_SurvRate}_i = \begin{cases}
\frac{\sum_{j \in G_i \setminus \{i\}} y_j}{|G_i \setminus \{i\}|}, & \text{if } |G_i \setminus \{i\}| \ge 1 \\[6pt]
0.5, & \text{otherwise (neutral prior)}
\end{cases}
$$

---

## 3. Feature Engineering Decisions

| Feature | Construction | Rationale |
|---|---|---|
| `Title` | Extracted from `Name`; synonyms mapped (`Mlle`/`Ms` → `Miss`, `Mme` → `Mrs`); rare/unseen titles grouped as `Rare` | Captures social status, age group (`Master`), and handles unseen test titles (`Dona`) |
| `HasCabin` | Binary indicator `Cabin.notna()` | `Cabin` missingness strongly correlates with `Survived` ($p < 10^{-18}$) and `Pclass` |
| `FamilySize`, `IsAlone`, `FamilyType` | `SibSp + Parch + 1`; binned into `Alone` (1), `Small` (2–4), `Large` (5+) | Captures the non-linear survival curve where small families survived at higher rates than solo travelers or large families |
| `LogFarePerPerson` | `log1p(Fare / FamilySize)` | Adjusts ticket price for family size and reduces right skewness; avoids train-only ticket-count shift across shared train/test tickets |
| `Sex_Pclass` | Interaction string `Sex + "_" + Pclass` | Encodes the strong non-additive survival interaction between gender and passenger class |
| `AgeBand`, `FareBand` | Domain age intervals & training-fold quartile bins | Discretization reduces variance on small tabular data ($N = 891$) |
| `IsChild` | Binary indicator `Age < 14` | Highlights prioritization of children during evacuation |
| `WCG_SurvRate`, `WCG_Known` | Leave-One-Out survival rate of women/children in the same `Ticket` or family group, plus availability flag | Captures shared-fate group survival patterns while isolating target information strictly to training folds |

---

## 4. Validation Strategy & Overfitting Control

With `891` training rows and `418` test rows, high-capacity models can easily memorize fold-specific noise. Five safeguards are built into the workflow:

1. **Dual Cross-Validation Protocol:**
   - **10-fold `StratifiedKFold`** for fast feature ablation, initial model screening, and Optuna hyperparameter search.
   - **10-fold, 3-repeat `RepeatedStratifiedKFold` (30 folds)** for final model and ensemble selection, stabilizing accuracy estimates across random partitions.
2. **Train vs. CV Gap Monitoring:** Every candidate reports `Train Acc`, `CV Acc`, and `Overfit Gap = Train Acc - CV Acc`.
3. **Constrained Search Spaces:** Tree depths are capped (`max_depth` in `2–6`), leaf minimums are enforced (`min_samples_leaf >= 3`, `min_child_weight >= 3`), and L2 regularization (`C` in `[0.05, 2.0]` for Logistic Regression, `reg_lambda` in `[2.0, 15.0]` for gradient boosting) prevents memorization.
4. **Learning Curves:** Training vs. validation accuracy is plotted across `25%` to `100%` of the dataset to verify balanced bias-variance behavior.
5. **Out-of-Fold Feature Selection:** Permutation importance is measured on held-out validation folds rather than in-sample training data.

---

## 5. Model Results Summary

- **Selected Best Model (30-fold `RepeatedStratifiedKFold`):** `Tuned SVC` (`C = 0.5515`, `gamma = 'scale'`)
  - **30-fold RSKF CV Accuracy:** `0.8500`
  - **10-fold OOF Accuracy:** `0.8541`
  - **Train–CV Overfit Gap:** `+0.0053`
  - **Kaggle Public Leaderboard Score:** `0.79186`

---

## 6. Reproducing the Workflow

1. Place Kaggle's `train.csv` and `test.csv` inside a `data/` directory next to the notebook.
2. Install required packages from the repository root: `pip install -r requirements.txt`.
3. Run [`titanic_survival_prediction.ipynb`](titanic_survival_prediction.ipynb) top-to-bottom; `submission.csv` will be generated in the working directory.
