import os
import requests
from datetime import datetime, timedelta
import pandas as pd

NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")  # get a key at newsapi.org
NEWS_API_URL = "https://newsapi.org/v2/everything"


def fetch_news(query="NVIDIA", days_ago=1, page_size=20):
    to_date = datetime.now().strftime('%Y-%m-%d')
    from_date = (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d')
    
    params = {
        'q': query,
        'from': from_date,
        'to': to_date,
        'sortBy': 'popularity',
        'language': 'en',
        'pageSize': page_size,
        'apiKey': NEWS_API_KEY
    }
    
    try:
        response = requests.get(NEWS_API_URL, params=params)
        response.raise_for_status()
        data = response.json()
        
        if data['status'] == 'ok':
            articles = data.get('articles', [])
            print(f"✓ Fetched {len(articles)} articles for '{query}'")
            return articles
        else:
            print(f"✗ API Error: {data.get('message', 'Unknown error')}")
            return []
            
    except requests.exceptions.RequestException as e:
        print(f"✗ Request failed: {e}")
        return []


def analyze_sentiment(text, title=""):
    full_text = f"{title} {text}".lower()
    
    positive_words = [
        'growth', 'profit', 'gain', 'surge', 'bullish', 'beat', 
        'success', 'innovation', 'breakthrough', 'record', 'high',
        'revenue', 'earnings', 'positive', 'strong', 'outperform',
        'up', 'rise', 'soar', 'boost', 'increase', 'top', 'best',
        'win', 'winning', 'improved', 'upgrade', 'buy', 'optimistic'
    ]
    
    negative_words = [
        'loss', 'decline', 'fall', 'bearish', 'miss', 'failure',
        'lawsuit', 'investigation', 'concern', 'risk', 'drop',
        'weak', 'disappointing', 'underperform', 'cut', 'layoff',
        'down', 'plunge', 'crash', 'fell', 'slump', 'worst',
        'lose', 'losing', 'warning', 'downgrade', 'sell', 'pessimistic'
    ]
    
    pos_count = sum(1 for word in positive_words if word in full_text)
    neg_count = sum(1 for word in negative_words if word in full_text)
    
    if pos_count > neg_count:
        return "Positive"
    elif neg_count > pos_count:
        return "Negative"
    else:
        return "Neutral"


def save_news_to_csv(query="Apple", days_ago=7, page_size=100):
    print(f"\n{'='*60}")
    print(f"Fetching News Articles for: {query}")
    print(f"{'='*60}\n")
    
    articles = fetch_news(query, days_ago, page_size)
    
    if not articles:
        print("No articles found.")
        return pd.DataFrame()
    
    # Process each article
    results = []
    for i, article in enumerate(articles, 1):
        print(f"Processing article {i}/{len(articles)}...", end='\r')
        
        title = article.get('title', 'No title')
        description = article.get('description', '')
        content = article.get('content', '')
        text = description or content or title
        
        # Analyze sentiment
        sentiment = analyze_sentiment(text, title)
        
        results.append({
            'date': article.get('publishedAt', ''),
            'date_only': article.get('publishedAt', '')[:10],
            'source': article.get('source', {}).get('name', 'Unknown'),
            'author': article.get('author', 'Unknown'),
            'title': title,
            'description': description,
            'content': content,
            'url': article.get('url', ''),
            'image_url': article.get('urlToImage', ''),
            'sentiment': sentiment
        })
    
    print()
    
    df = pd.DataFrame(results)
    
    print(f"\n{'='*60}")
    print("NEWS SUMMARY")
    print(f"{'='*60}")
    print(f"Total Articles: {len(df)}")
    print(f"Date Range: {df['date_only'].min()} to {df['date_only'].max()}")
    print(f"Unique Sources: {df['source'].nunique()}")
    
    print(f"\n📊 Sentiment Distribution:")
    sentiment_counts = df['sentiment'].value_counts()
    for sentiment, count in sentiment_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   {sentiment}: {count} ({percentage:.1f}%)")
    
    print(f"\nTop Sources:")
    print(df['source'].value_counts().head(5))
    
    output_file = f"{query.lower()}_news.csv"
    df.to_csv(output_file, index=False)
    print(f"\n✓ Results saved to: {output_file}")
    
    return df


if __name__ == "__main__":
    query = "Apple"
    days_ago = 30
    page_size = 100
    
    df = save_news_to_csv(query=query, days_ago=days_ago, page_size=page_size)
    
    if not df.empty:
        print(f"\n{'='*60}")
        print("SAMPLE ARTICLES (First 5)")
        print(f"{'='*60}\n")
        for idx, row in df.head(5).iterrows():
            sentiment_emoji = "📈" if row['sentiment'] == 'Positive' else "📉" if row['sentiment'] == 'Negative' else "➡️"
            print(f"{sentiment_emoji} [{row['sentiment']}] {row['title'][:70]}")
            print(f"   Source: {row['source']} | Date: {row['date_only']}")
            print(f"   {row['url']}\n")