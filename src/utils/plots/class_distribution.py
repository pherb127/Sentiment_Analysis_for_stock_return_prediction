import matplotlib.pyplot as plt
from IPython.display import display

def plot_class_distribution(
    df,
    column='is_ret_pos',
    normalize=True,
    kind='bar',
    figsize=(8, 6),
    title='Class Distribution Before Balancing',
    xlabel='Class (0: Negative Return, 1: Positive Return)',
    ylabel='Proportion'
):
    """
    Plots the distribution of a binary class column in the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The DataFrame containing the class column.
    column : str
        Name of the column to analyze.
    normalize : bool
        Whether to normalize the counts to proportions.
    kind : str
        Plot kind (passed to pandas.Series.plot).
    figsize : tuple
        Figure size for the plot.
    title : str
        Title of the plot.
    xlabel : str
        Label for the x-axis.
    ylabel : str
        Label for the y-axis.
    """
    class_dist = df[column].value_counts(normalize=normalize)

    plt.figure(figsize=figsize)
    ax = class_dist.plot(kind=kind)
    # Annotate each bar with its value
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.2f}', 
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha='center', va='bottom')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()