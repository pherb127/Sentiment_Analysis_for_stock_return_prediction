# Imports 
import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split


def perform_svd_dimensionality_reduction(
    df_features: pd.DataFrame,
    tfidf_df: pd.DataFrame,
    embedding_df: pd.DataFrame,
    target_column: str = 'is_ret_pos',
    target_variance: float = 0.80,
    max_tfidf_components: int = 200,
    max_w2v_components: int = 100,
    n_top_words: int = 5,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Perform Truncated SVD on TF-IDF and Word2Vec feature matrices to reduce dimensionality,
    extract top words for each component as topic names, and combine with sentiment scores
    and the target variable 'is_ret_pos'.
    """
    # Search for minimal TF-IDF components
    svd_search_tfidf = TruncatedSVD(n_components=max_tfidf_components, random_state=random_state)
    svd_search_tfidf.fit(tfidf_df)
    cumvar_tfidf = np.cumsum(svd_search_tfidf.explained_variance_ratio_)
    n_tfidf = int(np.searchsorted(cumvar_tfidf, target_variance) + 1)
    print(f"Number of TF-IDF components necessary to explain {target_variance*100}% of the variance: {n_tfidf}")

    # Search for minimal W2V components
    svd_search_w2v = TruncatedSVD(n_components=max_w2v_components, random_state=random_state)
    svd_search_w2v.fit(embedding_df)
    cumvar_w2v = np.cumsum(svd_search_w2v.explained_variance_ratio_)
    n_w2v = int(np.searchsorted(cumvar_w2v, target_variance) + 1)
    print(f"Number of W2V components necessary to explain {target_variance*100}% of the variance: {n_w2v}")
    
    # Fit final SVD models
    tfidf_svd = TruncatedSVD(n_components=n_tfidf, random_state=random_state)
    tfidf_reduced = tfidf_svd.fit_transform(tfidf_df)

    w2v_svd = TruncatedSVD(n_components=n_w2v, random_state=random_state)
    w2v_reduced = w2v_svd.fit_transform(embedding_df)

    # Generate topic names for TF-IDF
    tfidf_feature_names = tfidf_df.columns
    tfidf_topic_names = []
    for comp in tfidf_svd.components_:
        top_indices = np.argsort(comp)[-n_top_words:]
        top_words = [tfidf_feature_names[i] for i in top_indices]
        tfidf_topic_names.append(f"TFIDF_{'_'.join(top_words)}")

    # Generate topic names for W2V
    w2v_feature_names = embedding_df.columns
    w2v_topic_names = []
    for comp in w2v_svd.components_:
        top_indices = np.argsort(comp)[-n_top_words:]
        top_words = [w2v_feature_names[i] for i in top_indices]
        w2v_topic_names.append(f"W2V_{'_'.join(top_words)}")

    # Build DataFrames for reduced features
    tfidf_reduced_df = pd.DataFrame(tfidf_reduced, columns=tfidf_topic_names, index=tfidf_df.index)
    w2v_reduced_df = pd.DataFrame(w2v_reduced, columns=w2v_topic_names, index=embedding_df.index)

    # Combine all features into final DataFrame
    df_reduced = pd.concat([
        df_features[['positive_score', 'negative_score', 'neutral_score']],
        tfidf_reduced_df,
        w2v_reduced_df,
        df_features[['is_ret_pos']]
    ], axis=1)

    # Print number of features necessary to explain 80% of the variance
    print(f"Number of features necessary to explain 80% of the variance: {len(df_reduced.columns)}")

    return df_reduced