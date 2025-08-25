import pandas as pd
from sklearn.utils import resample

def undersample_dataframe(
    df,
    target_column='is_ret_pos',
    positive_class=1,
    negative_class=0,
    random_state=42
):
    """
    Balances a binary classification DataFrame by downsampling the majority class.

    Parameters
    ----------
    df : pandas.DataFrame
        The input DataFrame containing the target column.
    target_column : str
        Name of the binary target column.
    positive_class : int or str
        Value in target_column representing the majority class.
    negative_class : int or str
        Value in target_column representing the minority class.
    random_state : int
        Random state for reproducibility.

    Returns
    -------
    pandas.DataFrame
        A new DataFrame balanced by downsampling the majority class.
    """
    # Separate majority and minority classes
    majority_class = df[df[target_column] == positive_class]
    minority_class = df[df[target_column] == negative_class]

    # Downsample majority class
    majority_downsampled = resample(
        majority_class,
        replace=False,
        n_samples=len(minority_class),
        random_state=random_state
    )

    # Combine minority class with downsampled majority class
    df_balanced = pd.concat([majority_downsampled, minority_class])

    return df_balanced