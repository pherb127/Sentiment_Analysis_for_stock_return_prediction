def reduce_dimensionality_with_pca(tfidf_df, embedding_df, df_features):
    from sklearn.decomposition import PCA
    import numpy as np
    import pandas as pd

    # Initialize PCA for TF-IDF features
    tfidf_pca = PCA(random_state=42)
    tfidf_pca.fit(tfidf_df)

    # Find number of components needed for 80% variance
    n_tfidf_80 = np.argmax(np.cumsum(tfidf_pca.explained_variance_ratio_) >= 0.8) + 1
    print(f"Number of TF-IDF components needed for 80% variance: {n_tfidf_80}")

    # Reduce to optimal components
    tfidf_pca = PCA(n_components=n_tfidf_80, random_state=42)
    tfidf_reduced = tfidf_pca.fit_transform(tfidf_df)

    # Create column names
    tfidf_topic_names = [f'TFIDF_{i+1}' for i in range(n_tfidf_80)]
    tfidf_reduced_df = pd.DataFrame(tfidf_reduced, columns=tfidf_topic_names, index=tfidf_df.index)

    # Initialize PCA for Word2Vec features
    w2v_pca = PCA(random_state=42)
    w2v_pca.fit(embedding_df)

    # Find number of components needed for 80% variance
    n_w2v_80 = np.argmax(np.cumsum(w2v_pca.explained_variance_ratio_) >= 0.8) + 1
    print(f"Number of Word2Vec components needed for 80% variance: {n_w2v_80}")

    # Reduce to optimal components
    w2v_pca = PCA(n_components=n_w2v_80, random_state=42)
    w2v_reduced = w2v_pca.fit_transform(embedding_df)

    # Create column names
    w2v_topic_names = [f'W2V_{i+1}' for i in range(n_w2v_80)]
    w2v_reduced_df = pd.DataFrame(w2v_reduced, columns=w2v_topic_names, index=embedding_df.index)

    # Combine with sentiment scores
    df_features_reduced = pd.concat([
        df_features[['positive_score', 'negative_score', 'neutral_score']],
        tfidf_reduced_df,
        w2v_reduced_df
    ], axis=1)

    print("\nReduced feature matrix shape:", df_features_reduced.shape)
    print("\nExample topic names:")
    print("TF-IDF topics:", tfidf_topic_names[:3])
    print("W2V topics:", w2v_topic_names[:3])

    return df_features_reduced, tfidf_topic_names, w2v_topic_names