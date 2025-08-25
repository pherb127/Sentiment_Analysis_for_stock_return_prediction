import pandas as pd
from imblearn.over_sampling import SMOTE

def apply_smote_oversampling(
    df,
    feature_columns=None,
    target_column='is_ret_pos',
    random_state=42
):
    """
    Applies SMOTE oversampling to balance a binary classification DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input DataFrame.
    feature_columns : list of str, optional
        List of feature column names. If None, defaults to ['compound_score', 
        'positive_score', 'negative_score', 'neutral_score'].
    target_column : str
        Name of the binary target column.
    random_state : int
        Random state for reproducibility.

    Returns
    -------
    pandas.DataFrame
        A new DataFrame balanced via SMOTE oversampling.
    """
    if feature_columns is None:
        feature_columns = [
            'compound_score', 'positive_score', 
            'negative_score', 'neutral_score'
        ]

    X = df[feature_columns]
    y = df[target_column]

    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X, y)

    df_balanced = pd.concat(
        [pd.DataFrame(X_res, columns=feature_columns),
         pd.Series(y_res, name=target_column)],
        axis=1
    )
    return df_balanced