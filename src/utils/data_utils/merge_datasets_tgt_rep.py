import pandas as pd
import numpy as np

def load_datasets():
    """Load all required datasets"""
    # Load 10-K reports
    rep10k = pd.read_parquet('/Users/eddlimi/Desktop/Machine-Learning-Fund-5NNvest/data/predictors/mda_text_enriched_2.parquet')
    
    # Load target returns data
    tgt_yearly = pd.read_csv('/Users/eddlimi/Desktop/Machine-Learning-Fund-5NNvest/data/target/tgt_yearly.csv')
    
    # Load CIK-CUSIP mapping
    cik_cusip_map = pd.read_parquet('/Users/eddlimi/Desktop/Machine-Learning-Fund-5NNvest/data/complements/cik_cusip.pq')
    
    return rep10k, tgt_yearly, cik_cusip_map


def merge_datasets():
    """Merge datasets using the optimal strategy with fallback to ticker matching"""
    # Load datasets
    rep10k, tgt_yearly, cik_cusip_map = load_datasets()
    
    
    # Clean CIK in rep10k to match cik_cusip_map format
    rep10k['cik'] = rep10k['cik'].astype(str).str.strip().str.zfill(10)
    
    # Merge rep10k with cik_cusip_map
    # First, get the most recent CUSIP for each CIK
    cik_cusip_latest = cik_cusip_map.sort_values('CIKDATE2').groupby('CIK').last().reset_index()
    
    # Merge rep10k with cik_cusip mapping
    merged_df = pd.merge(
        rep10k,
        cik_cusip_latest[['CIK', 'CUSIP']],
        left_on='cik',
        right_on='CIK',
        how='left'
    )
    
    # Create copies of tgt_yearly with shifted years to match report years
    tgt_yearly_shifted = []
    for shift in range(1, 4):  # Look ahead 1-3 years
        shifted = tgt_yearly.copy()
        shifted['report_year'] = shifted['year'] - shift
        tgt_yearly_shifted.append(shifted)
    
    tgt_yearly_shifted = pd.concat(tgt_yearly_shifted)
    
    # Convert report_year to datetime year in rep10k
    merged_df['report_year'] = pd.to_datetime(merged_df['report_year']).dt.year
    
    # First attempt: Merge using CUSIP
    cusip_merged = pd.merge(
        merged_df,
        tgt_yearly_shifted,
        left_on=['report_year', 'CUSIP'],
        right_on=['report_year', 'CUSIP'],
        how='inner'
    )
    
    # Identify rows that didn't match on CUSIP
    unmatched_mask = ~merged_df.index.isin(cusip_merged.index)
    unmatched_df = merged_df[unmatched_mask].copy()
    
    print(unmatched_df.head())
    print(tgt_yearly_shifted.head())

    # Second attempt: Merge unmatched rows using ticker
    ticker_merged = pd.merge(
        unmatched_df,
        tgt_yearly_shifted,
        left_on=['report_year', 'ticker'],
        right_on=['report_year', 'Ticker'],
        how='inner'
    )
    
    # Combine both merged datasets
    final_df = pd.concat([cusip_merged, ticker_merged])
    
    # For each report_year and identifier (CUSIP or ticker), keep the closest future year's returns
    final_df = final_df.sort_values(['report_year', 'CUSIP', 'year'])
    final_df = final_df.groupby(['report_year', 'CUSIP']).first().reset_index()
    
    # Sort by year
    final_df = final_df.sort_values('year')
    
    # Add a column indicating the merge method used
    final_df['merge_method'] = np.where(
        final_df['CUSIP_x'].notna() & final_df['CUSIP_y'].notna(),
        'CUSIP',
        'Ticker'
    )
    
    # Drop unneccesary columns
    final_df = final_df.drop(columns= ['submission_type', 'filing_date', 'CUSIP_x', 'CUSIP_y', 'PERMNO', 'PERMCO', 'SICCD', 'NAICS', 'merge_method'])
    # Save merged dataset
    final_df.to_csv('/Users/eddlimi/Desktop/Machine-Learning-Fund-5NNvest/data/data_sentiment_analysis.csv', index=False)
    
    # Print merge statistics
    print(f"Total rows in final dataset: {len(final_df)}")
    print(f"Rows merged using CUSIP: {len(cusip_merged)}")
    print(f"Rows merged using ticker: {len(ticker_merged)}")
    print(f"Percentage of rows merged using ticker: {len(ticker_merged)/len(final_df)*100:.2f}%")
    
    return final_df

if __name__ == "__main__":
    merged_df = merge_datasets()
    print("\nSample of merged data:")
    print(merged_df.head()) 