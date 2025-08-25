import matplotlib.pyplot as plt

def plot_balanced_distribution(
    df_undersample,
    df_smote,
    target_column='is_ret_pos',
    kind='bar',
    figsize=(10, 4),
    titles=('After Undersampling', 'After SMOTE'),
    xlabel='Class',
    ylabel='Proportion'
):
    """
    Plots side-by-side class distributions for undersampled and SMOTE DataFrames.

    Parameters
    ----------
    df_undersample : pandas.DataFrame
        DataFrame balanced by undersampling.
    df_smote : pandas.DataFrame
        DataFrame balanced via SMOTE oversampling.
    target_column : str
        Name of the column to plot.
    kind : str
        Plot kind passed to pandas.Series.plot.
    figsize : tuple
        Figure size.
    titles : tuple of str
        Titles for the two subplots (undersample title, SMOTE title).
    xlabel : str
        Label for the x-axis.
    ylabel : str
        Label for the y-axis.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Plot undersampled distribution
    dist1 = df_undersample[target_column].value_counts(normalize=True)
    dist1.plot(kind=kind, ax=ax1)
    ax1.set_title(f'Class Distribution\n{titles[0]}')
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel)

    # Plot SMOTE distribution
    dist2 = df_smote[target_column].value_counts(normalize=True)
    dist2.plot(kind=kind, ax=ax2)
    ax2.set_title(f'Class Distribution\n{titles[1]}')
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel(ylabel)

    plt.tight_layout()
    plt.show()
