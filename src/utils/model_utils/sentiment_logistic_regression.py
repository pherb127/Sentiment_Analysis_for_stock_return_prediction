import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import balanced_accuracy_score
import statsmodels.api as sm

def run_lasso_logistic_regression(df_features_reduced):
    feature_cols = [col for col in df_features_reduced.columns if col not in ['is_ret_pos']]
    X = df_features_reduced[feature_cols]
    y = df_features_reduced['is_ret_pos']

    X = sm.add_constant(X)

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                        test_size=0.2, 
                                                        random_state=42,
                                                        stratify=y)

    # Use cross-validation to find optimal L1 penalty
    # from sklearn.linear_model import LogisticRegression
    # Define parameter grid for L1 penalty
    param_grid = {
        'C': np.logspace(-4, 4, 20),  # inverse of regularization strength
        'class_weight': ['balanced'],
        'random_state': [42],
        'max_iter': [1000] # Increase max iterations to help convergence
    }

    # Initialize logistic regression with L1 penalty
    lasso_model = LogisticRegression(penalty='l1', solver='liblinear')

    # Perform grid search with cross validation
    grid_search = GridSearchCV(
        lasso_model, 
        param_grid, 
        cv=5, 
        scoring='balanced_accuracy',
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    print(f"\nBest L1 penalty (C): {grid_search.best_params_['C']}")

    # Get features selected by best Lasso model
    best_lasso = grid_search.best_estimator_
    selected_features = [feature for feature, coef in zip(X.columns, best_lasso.coef_[0]) if coef != 0]
    X_selected = X[selected_features]

    # Fit logistic regression on selected features
    model = sm.Logit(y_train, X_train[selected_features])
    results = model.fit()

    # Print summary statistics including p-values
    print("\nModel Summary:")
    print(results.summary())

    # Use cross-validation to find optimal classification threshold
    thresholds = np.arange(0.3, 0.7, 0.01)
    cv_scores = []

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for threshold in thresholds:
        fold_scores = []
        for train_idx, val_idx in kf.split(X_train[selected_features]):
            # Split data into fold train/validation sets
            fold_X_train = X_train[selected_features].iloc[train_idx]
            fold_y_train = y_train.iloc[train_idx]
            fold_X_val = X_train[selected_features].iloc[val_idx]
            fold_y_val = y_train.iloc[val_idx]

            # Fit model and make predictions
            fold_model = sm.Logit(fold_y_train, fold_X_train).fit(disp=0)
            y_pred_temp = fold_model.predict(fold_X_val) > threshold

            # Calculate balanced accuracy
            fold_scores.append(balanced_accuracy_score(fold_y_val, y_pred_temp))

        cv_scores.append(np.mean(fold_scores))

    # Get optimal threshold
    best_threshold = thresholds[np.argmax(cv_scores)]
    best_balanced_accuracy = np.max(cv_scores)

    # Make predictions using best threshold
    y_pred = results.predict(X_test[selected_features]) > best_threshold

    print(f"\nBest threshold: {best_threshold:.3f}")
    print(f"Best cross-validated balanced accuracy score: {best_balanced_accuracy:.3f}")
    print(f"\nSelected features: {selected_features}")
    print("\nModel Summary:")
    print(results.summary())
    
    return {
        "y_test": y_test,
        "y_pred": y_pred
    }