# Import Random Forest Classifier and metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

def evaluate_random_forest(
    X_train, y_train, X_test, y_test,
    max_depths=range(1, 8),
    min_samples_leaf=10,
    min_samples_split=20,
    max_features='sqrt',
    random_state=42,
    plot=True
):
    """Evaluate Random Forest classifier over a range of tree depths and return the final model, optimal depth, metrics, and classification report."""
    train_roc_auc = []
    test_roc_auc = []
    train_f1 = []
    test_f1 = []
    for depth in max_depths:
        rf_model = RandomForestClassifier(
            max_depth=depth,
            random_state=random_state,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            max_features=max_features
        )
        rf_model.fit(X_train, y_train)
        train_probs = rf_model.predict_proba(X_train)[:, 1]
        test_probs = rf_model.predict_proba(X_test)[:, 1]
        train_roc_auc.append(roc_auc_score(y_train, train_probs))
        test_roc_auc.append(roc_auc_score(y_test, test_probs))
        train_preds = rf_model.predict(X_train)
        test_preds = rf_model.predict(X_test)
        train_f1.append(f1_score(y_train, train_preds))
        test_f1.append(f1_score(y_test, test_preds))
    if plot:
        plt.figure(figsize=(10, 6))
        plt.plot(max_depths, train_roc_auc, label='Train ROC AUC')
        plt.plot(max_depths, test_roc_auc, linestyle='--', label='Test ROC AUC')
        plt.plot(max_depths, train_f1, label='Train F1')
        plt.plot(max_depths, test_f1, linestyle='--', label='Test F1')
        plt.xlabel('Max Depth')
        plt.ylabel('Score')
        plt.title('Random Forest Performance Metrics vs Tree Depth')
        plt.legend()
        plt.grid(True)
        plt.show()
    optimal_depth = max_depths[np.argmax(test_roc_auc)]
    final_model = RandomForestClassifier(
        max_depth=optimal_depth,
        random_state=random_state,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        max_features=max_features
    )
    final_model.fit(X_train, y_train)
    predictions = final_model.predict(X_test)
    report = classification_report(y_test, predictions)
    metrics = {
        'max_depths': list(max_depths),
        'train_roc_auc': train_roc_auc,
        'test_roc_auc': test_roc_auc,
        'train_f1': train_f1,
        'test_f1': test_f1
    }
    
    # Print optimal parameters and metrics
    print(f"Optimal depth: {optimal_depth}")
    print(f"Train ROC AUC: {train_roc_auc[optimal_depth-1]}")
    print(f"Test ROC AUC: {test_roc_auc[optimal_depth-1]}")
    print(f"Train F1: {train_f1[optimal_depth-1]}")
    print(f"Test F1: {test_f1[optimal_depth-1]}")
    
    return {
        'model': final_model,
        'optimal_depth': optimal_depth,
        'metrics': metrics,
        'report': report,
        'predictions': predictions
    }