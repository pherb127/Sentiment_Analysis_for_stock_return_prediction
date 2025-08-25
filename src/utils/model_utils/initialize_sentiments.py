# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import requests
from pathlib import Path

# Download necessary NLTK data
nltk.download('vader_lexicon')

def augment_vader_lexicon(lm_csv_path: str = "/Users/eddlimi/Desktop/Machine-Learning-Fund-5NNvest/data/complements/Loughran-McDonald_MasterDictionary_1993-2024.csv") -> SentimentIntensityAnalyzer:
    """
    Load the Loughran-McDonald sentiment dictionary and return a VADER SentimentIntensityAnalyzer
    augmented with those finance-specific terms.
    """
    # Load Loughran-McDonald dictionary
    mc_df = pd.read_csv(lm_csv_path, sep=",", usecols=["Word", "Negative", "Positive"], dtype={"Word": str, "Negative": float, "Positive": float})
    lm_lexicon = {}
    for _, row in mc_df.iterrows():
        word = str(row["Word"]).lower()
        if row["Negative"] > 0:
            lm_lexicon[word] = -4.0
        elif row["Positive"] > 0:
            lm_lexicon[word] = 4.0
    # Initialize and augment VADER
    sia = SentimentIntensityAnalyzer()
    sia.lexicon.update(lm_lexicon)
    return sia

def get_sentiment_dataframe(df: pd.DataFrame, sia: SentimentIntensityAnalyzer) -> pd.DataFrame:
    """
    Apply sentence-level VADER sentiment analysis to the 'text' column of df
    using the provided SentimentIntensityAnalyzer, and return df with new sentiment columns.
    """
    def compute_scores(text):
        sentences = text.split('.')
        scores = [sia.polarity_scores(sent) for sent in sentences if sent.strip()]
        if not scores:
            return pd.Series({'compound_score': 0, 'positive_score': 0, 'negative_score': 0, 'neutral_score': 0})
        avg = {
            'compound_score': sum(s['compound'] for s in scores) / len(scores),
            'positive_score': sum(s['pos'] for s in scores) / len(scores),
            'negative_score': sum(s['neg'] for s in scores) / len(scores),
            'neutral_score': sum(s['neu'] for s in scores) / len(scores),
        }
        return pd.Series(avg)
    sentiment_scores = df['text'].apply(compute_scores)
    return pd.concat([df, sentiment_scores], axis=1)

def initialize_sentiments(csv_path='/Users/eddlimi/Desktop/Machine-Learning-Fund-5NNvest/data/data_sentiment_analysis_cleaned.csv') -> pd.DataFrame:
    """
    Load cleaned sentiment analysis data from csv_path, compute VADER sentiment scores for each row's text,
    and return a DataFrame augmented with sentiment scores and a binary positive returns column.
    """
    # Load the data
    df = pd.read_csv(csv_path)

    # Add binary column for positive/negative returns
    df['is_ret_pos'] = np.where(df['YearRet'] > 0, 1, 0)

    # We drop unneccesary columns
    # In the text report we are only interested in the section Management's Discussion and Analysis of Financial Condition and Results of Operations
    df = df.drop(columns=['report_year', 'CUSIP', 'report_date', 'cik', 'company_conformed_name', 'ticker', 'year', 'Ticker', 'CIK'])

    # Augment VADER with finance-specific terms
    sia = augment_vader_lexicon()

    # Apply sentiment analysis
    df_with_sentiment = get_sentiment_dataframe(df, sia)
    return df_with_sentiment
