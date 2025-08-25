import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

def visualize_decision_tree(dt_model, feature_names, class_names=None, figsize=(12, 8)):
    if class_names is None:
        class_names = ['Negative Return', 'Positive Return']

    plt.figure(figsize=figsize)
    plot_tree(
        dt_model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True
    )
    plt.title('Decision Tree Visualization')
    plt.show()