from pytrends.request import TrendReq
from pytrends.exceptions import TooManyRequestsError
import time
import pandas as pd

pytrends = TrendReq(hl="en-US", tz=360, timeout =10, retries=2)

keywords = [
    "NVIDIA stock",
    "NVDA",
    "AI chips",
    "GPU shortage",
    "data center AI", 
    "NVDA earnings", 
    "AI growth",
    "AI demand" ,
    "GPU shortage", 
    "H100", 
    "A100",  
    "Google AI"

]

def safe_fetch_trends(keywords, start, end, retries=5):
    for attempt in range(retries):
        try:
            pytrends.build_payload(
                kw_list=keywords,
                timeframe=f"{start} {end}",
                geo=""
            )
            df = pytrends.interest_over_time()
            df.drop(columns=["isPartial"], inplace=True)
            return df

        except TooManyRequestsError:
            wait = 60 * (attempt + 1)
            print(f"429 error — waiting {wait}s before retry...")
            time.sleep(wait)

    raise RuntimeError("Google Trends blocked after retries")


trends_df = safe_fetch_trends(
    keywords,
    start="2023-01-01",
    end="2024-01-01"
)

trends_df.to_csv("nvda_trends.csv")

trends_df = trends_df / 100.0

print(trends_df.head())