import requests
import pandas as pd
import time
from sklearn.feature_extraction.text import CountVectorizer
import warnings
import os

# Suppress sklearn warnings
warnings.filterwarnings("ignore")

def fetch_and_analyze_game(app_id, game_name, target_reviews=200):
    """Fetches reviews, calculates churn point, and extracts top complaint."""
    print(f"Analyzing {game_name} ({app_id})...")

    reviews_data = []
    cursor = '*'
    base_url = f"https://store.steampowered.com/appreviews/{app_id}"

    # 1. Fetch Data (Optimized for Top 50)
    while len(reviews_data) < target_reviews:
        # FIX: Include purchase_type=all to capture Free-To-Play reviews
        params = {'json': 1, 'filter': 'recent', 'language': 'english', 'cursor': cursor, 'num_per_page': 100, 'purchase_type': 'all'}
        try:
            response = requests.get(base_url, params=params)
            data = response.json()
            if data['success'] != 1 or not data['reviews']: break

            for review in data['reviews']:
                author = review.get('author', {})
                reviews_data.append({
                    'voted_up': review['voted_up'],
                    'review_text': review.get('review', ''),
                    'playtime': round(author.get('playtime_at_review', 0) / 60, 1)
                })
            cursor = data['cursor']
            time.sleep(0.3) # Rate limit protection
            if len(data['reviews']) < 100: break
        except Exception: break

    df = pd.DataFrame(reviews_data)
    if df.empty: return None

    # 2. Telemetry (Sentiment & Churn Point)
    positive_df = df[df['voted_up'] == True]
    negative_df = df[df['voted_up'] == False]

    sentiment = round((len(positive_df) / len(df)) * 100, 1)
    churn_point = negative_df['playtime'].median() if not negative_df.empty else 0

    # 3. Micro-Analysis of Complaints
    top_complaint = "N/A"
    if not negative_df.empty:
        stop_words = ['game', 'play', 'played', 'just', 'like', 'get', 'the', 'and', 'to', 'of', 'a', 'in']
        stop_words.extend([word.lower() for word in game_name.split()])
        vectorizer = CountVectorizer(ngram_range=(2, 3), stop_words=stop_words, min_df=2)
        try:
            matrix = vectorizer.fit_transform(negative_df['review_text'].dropna().astype(str))
            phrases = vectorizer.get_feature_names_out()
            freqs = matrix.sum(axis=0).A1
            top_complaint = pd.DataFrame({'phrase': phrases, 'freq': freqs}).sort_values('freq', ascending=False).iloc[0]['phrase']
        except: pass

    return {
        'Game': game_name,
        'Sentiment (%)': sentiment,
        'Churn Point (Hours)': churn_point,
        'Top Complaint': top_complaint.title()
    }

if __name__ == "__main__":
    missing_games = [
        {'name': 'FiveM', 'id': 2676230},
        {'name': 'Delta Force', 'id': 2507950},
        {'name': 'Marvel Rivals', 'id': 2767030},
        {'name': 'Bongo Cat', 'id': 3419430}
    ]

    results = []
    for game in missing_games:
        data = fetch_and_analyze_game(game['id'], game['name'])
        if data:
            results.append(data)
        else:
            print(f"  FAILED to collect data for {game['name']}")

    if results:
        new_df = pd.DataFrame(results)
        csv_path = 'industry_top_50_analysis.csv'
        
        if os.path.exists(csv_path):
            existing_df = pd.read_csv(csv_path)
            # Filter out any existing entries for these games to avoid duplicates
            existing_df = existing_df[~existing_df['Game'].isin(new_df['Game'])]
            final_df = pd.concat([existing_df, new_df], ignore_index=True)
            # Re-sort to maintain consistent ordering (e.g. by churn)
            final_df = final_df.sort_values(by='Churn Point (Hours)', ascending=False)
            final_df.to_csv(csv_path, index=False)
            print(f"\nAdded {len(results)} games to {csv_path}. Total games: {len(final_df)}")
        else:
            new_df.to_csv(csv_path, index=False)
            print(f"\nCreated {csv_path} with {len(results)} games.")
