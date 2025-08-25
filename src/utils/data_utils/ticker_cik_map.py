import requests
import pandas as pd

def get_cik_from_ticker(ticker):
    """Get CIK number for a given ticker from SEC"""
    url = "https://www.sec.gov/files/company_tickers.json"
    response = requests.get(url)
    
    if response.status_code == 200:
        data = response.json()
        # Convert to DataFrame for easier lookup
        df = pd.DataFrame.from_dict(data, orient='index')
        # Create mapping dict: ticker -> CIK
        ticker_to_cik = dict(zip(df['ticker'], df['cik'].astype(str)))
        return ticker_to_cik.get(ticker.upper())
    return None