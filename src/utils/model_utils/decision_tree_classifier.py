def run_decision_tree_classifier(X_train, y_train, X_test, y_test, max_depths=range(1, 20), cv=5, scoring='roc_auc'):
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import classification_report

    mean_cv_scores = []

    for depth in max_depths:
        dt_model = DecisionTreeClassifier(
            max_depth=depth, 
            random_state=42,
        )
        # Use ROC-AUC as the scoring metric
        cv_scores = cross_val_score(
            dt_model, 
            X_train, 
            y_train, 
            cv=cv, 
            scoring=scoring
        )
        mean_cv_scores.append(cv_scores.mean())

    # Find optimal depth
    optimal_depth = max_depths[mean_cv_scores.index(max(mean_cv_scores))]
    print(f"\nOptimal tree depth: {optimal_depth}")

    # Train final model with optimal depth
    dt_model = DecisionTreeClassifier(
        max_depth=optimal_depth, 
        random_state=42,
    )
    dt_model.fit(X_train, y_train)

    # Make predictions
    dt_predictions = dt_model.predict(X_test)

    # Print evaluation metrics
    print("\nDecision Tree Classification Report:")
    print(classification_report(y_test, dt_predictions))

    # Print number of layers
    print("\nNumber of layers in tree:", dt_model.get_depth())

    # Plot CV scores vs tree depth
    plt.figure(figsize=(10, 6))
    plt.plot(max_depths, mean_cv_scores, marker='o')
    plt.xlabel('Maximum Tree Depth')
    plt.ylabel('Mean ROC-AUC Score')
    plt.title('Model Performance vs Tree Depth (ROC-AUC)')
    plt.grid(True)
    plt.show()

    return {
        'model': dt_model,
        'optimal_depth': optimal_depth,
        'mean_cv_scores': mean_cv_scores,
        'predictions': dt_predictions
    }