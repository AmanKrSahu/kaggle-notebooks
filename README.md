# Kaggle Notebooks

A curated collection of end-to-end, reproducible machine learning solutions for Kaggle competitions. Each project follows a structured workflow covering Exploratory Data Analysis, statistical testing, pipeline-based preprocessing, feature engineering, cross-validated hyperparameter tuning, model interpretability, and submission generation.

---

## Competitions

| Competition | Task Type | Key Techniques | Best CV | Public LB | Resources |
|---|---|---|---|---|---|
| [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/overview) | Binary Classification | `TitanicFeatureEngineer` pipeline, Leave-One-Out `WCG` group survival, `AgeBand`/`FareBand`, `RepeatedStratifiedKFold`, Optuna, SHAP, `Tuned SVC` | `0.8500` (30-fold RSKF) | `0.79186` | [Notebook](Titanic%20-%20Machine%20Learning%20from%20Disaster/titanic_survival_prediction.ipynb) · [Workflow Guide](Titanic%20-%20Machine%20Learning%20from%20Disaster/WORKFLOW_GUIDE.md) |

---

## Repository Structure

```text
kaggle-notebooks/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
└── Titanic - Machine Learning from Disaster/
    ├── titanic_survival_prediction.ipynb
    └── WORKFLOW_GUIDE.md
```

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/AmanKrSahu/kaggle-notebooks.git
   cd kaggle-notebooks
   ```
2. **Download competition data** from Kaggle into the respective competition's `data/` folder (ignored by `.gitignore`).
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Open and run** the competition `.ipynb` notebook top-to-bottom.
