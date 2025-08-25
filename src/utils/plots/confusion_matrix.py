def plot_confusion_matrix(y_test, y_pred):
    import matplotlib.pyplot as plt
    from IPython.display import display
    from sklearn.metrics import confusion_matrix

    print("\nConfusion Matrix:")
    import seaborn as sns
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()