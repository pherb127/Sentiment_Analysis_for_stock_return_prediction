The goal of this model is to predict the direction of next year cumulative returns based on the analysis of current year 10k-report MD\&A section. To ensure clarity, modularity, and reproducibility, we structured our project repository following a functional layout with clearly separated concerns.

- `src/models/`:  
  Contains the main notebook for model experimentation: `sentiment_analysis.ipynb` documents our workflow for extracting and analyzing sentiment features from 10-K reports, as well as all the results.

- `src/utils/`:  
  This folder houses reusable utility functions, grouped into two subdirectories:

  - `data_utils/`:  
    Scripts for dataset construction and identifier mapping, such as:
    - `add_tickers_rep10k.py` – Adds ticker information to 10-K reports.
    - `merge_datasets_tgt_rep.py` – Merges sentiment features with return targets.
    - `ticker_cik_map.py` – Maps tickers to CIK codes for SEC filings.

  - `model_utils/`:  
    Scripts for model training and preprocessing, including:
    - `data_smote.py`, `data_undersampling.py` – Handle class imbalance.
    - `decision_tree_classifier.py`, `random_forest_classifier.py` – Implement classic ML models.
    - `neural_networks[1-4].py` – Variants of neural networks used in model testing.
    - `sentiment_logistic_regression.py` – Logistic regression model with sentiment features.
    - `dimensionality_reduction_PCA.py`, `dimensionality_reduction_SVD.py` – Scripts for applying dimensionality reduction techniques.

- `src/utils/plots/`:  
  Dedicated to visualization utilities used across the project. It includes:
  - `class_distribution.py`, `balanced_distribution.py` – Plots showing label distributions.
  - `confusion_matrix.py` – Visualizes classifier performance.
  - `plot_decision_tree.py` – Displays the structure of decision trees.

- `EDA.ipynb`:  
  A standalone notebook for exploratory data analysis, including outlier detection, distribution analysis, and initial feature inspection. It served as the initial step for understanding both the target and the predictors.