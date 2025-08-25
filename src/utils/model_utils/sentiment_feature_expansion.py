import nltk
nltk.download('punkt')
# Imports 
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.utils import simple_preprocess
from gensim.models import Word2Vec


def expand_features(
    df,
    text_column='text',
    sentiment_columns=('positive_score', 'negative_score', 'neutral_score'),
    tfidf_max_features=1000,
    tfidf_ngram_range=(1, 2),
    tfidf_stop_words='english',
    w2v_vector_size=100,
    w2v_window=5,
    w2v_min_count=2,
    w2v_workers=4,
    w2v_seed=42,
    target_column='is_ret_pos'
):
    """
    Perform feature expansion by combining sentiment scores, TF-IDF vectors, and Word2Vec embeddings.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame with text and sentiment columns.
    text_column : str
        Name of the text column to process.
    sentiment_columns : tuple of str
        Columns for sentiment scores to include.
    tfidf_max_features : int
        Max features for TF-IDF.
    tfidf_ngram_range : tuple of int
        N-gram range for TF-IDF.
    tfidf_stop_words : str or list
        Stop words for TF-IDF.
    w2v_vector_size : int
        Size of Word2Vec embeddings.
    w2v_window : int
        Window size for Word2Vec.
    w2v_min_count : int
        Min count for Word2Vec.
    w2v_workers : int
        Number of workers for Word2Vec.
    w2v_seed : int
        Random seed for Word2Vec.
    target_column : str
        Name of the target column to append at the end.

    Returns
    -------
    pandas.DataFrame
        DataFrame with sentiment scores, TF-IDF features, Word2Vec embeddings, and the target.
    """
    # TF–IDF vectorization
    tfidf = TfidfVectorizer(
        max_features=tfidf_max_features,
        ngram_range=tfidf_ngram_range,
        stop_words=tfidf_stop_words
    )
    X_tfidf = tfidf.fit_transform(df[text_column])
    tfidf_df = pd.DataFrame(
        X_tfidf.toarray(),
        columns=tfidf.get_feature_names_out(),
        index=df.index
    )

    # Tokenize documents
    tokenized_docs = [
        simple_preprocess(doc, deacc=True)
        for doc in df[text_column]
    ]

    # Train Word2Vec model
    w2v_model = Word2Vec(
        sentences=tokenized_docs,
        vector_size=w2v_vector_size,
        window=w2v_window,
        min_count=w2v_min_count,
        workers=w2v_workers,
        seed=w2v_seed
    )

    # Helper to compute document embedding
    def create_document_embedding(tokens):
        vecs = [w2v_model.wv[t] for t in tokens if t in w2v_model.wv]
        if vecs:
            return np.mean(vecs, axis=0)
        return np.zeros(w2v_model.vector_size)

    # Build document embeddings DataFrame
    embeddings = np.vstack([create_document_embedding(tokens) for tokens in tokenized_docs])
    embedding_df = pd.DataFrame(
        embeddings,
        columns=[f'embedding_{i}' for i in range(w2v_vector_size)],
        index=df.index
    )

    # Combine all features
    df_features = pd.concat([
        df[list(sentiment_columns)],
        tfidf_df,
        embedding_df,
        df[target_column]
    ], axis=1)

    print("\nFeatures included:")
    print("- sentiment scores:", ['positive_score','negative_score','neutral_score'])
    print(f"- TF–IDF (1k unigrams + bigrams) → {tfidf_df.shape[1]} cols")
    print(f"- Word2Vec embeddings → {embedding_df.shape[1]} dims")

    return df_features, tfidf_df, embedding_df