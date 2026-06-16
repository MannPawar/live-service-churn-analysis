import requests
import pandas as pd
import time
import json
import re
import warnings
from sklearn.feature_extraction.text import CountVectorizer
import plotly.graph_objects as go
from openai import OpenAI

# Suppress warnings for clean console output
warnings.filterwarnings("ignore")

# Define the Master Industry Cohort (Top 50 Steam Titles)
GAMES = [
    {'name': 'Counter-Strike 2', 'id': 730},
    {'name': 'Dota 2', 'id': 570},
    {'name': 'Crimson Desert', 'id': 3321460},
    {'name': 'FiveM', 'id': 2676230},
    {'name': 'Slay the Spire 2', 'id': 2868840},
    {'name': 'PUBG: BATTLEGROUNDS', 'id': 578080},
    {'name': 'ARC Raiders', 'id': 1808500},
    {'name': 'Rust', 'id': 252490},
    {'name': 'Bongo Cat', 'id': 3419430},
    {'name': 'Rainbow Six Siege', 'id': 359550},
    {'name': 'Apex Legends', 'id': 1172470},
    {'name': 'Marvel Rivals', 'id': 2767030},
    {'name': 'Geometry Dash', 'id': 322170},
    {'name': 'War Thunder', 'id': 236390},
    {'name': 'Grand Theft Auto V', 'id': 271590},
    {'name': 'Warframe', 'id': 230410},
    {'name': 'Stardew Valley', 'id': 413150},
    {'name': 'Overwatch 2', 'id': 2357570},
    {'name': 'Dead by Daylight', 'id': 381210},
    {'name': "Baldur's Gate 3", 'id': 1086940},
    {'name': 'House Flipper', 'id': 613100},
    {'name': 'EA SPORTS FC 25', 'id': 3405690},
    {'name': 'Wallpaper Engine', 'id': 431960},
    {'name': 'Team Fortress 2', 'id': 440},
    {'name': 'DayZ', 'id': 221100},
    {'name': 'Call of Duty', 'id': 1938090},
    {'name': 'HELLDIVERS 2', 'id': 553850},
    {'name': 'VRChat', 'id': 438100},
    {'name': 'Path of Exile', 'id': 238960},
    {'name': 'Delta Force', 'id': 2507950},
    {'name': 'Gray Zone Warfare', 'id': 2479810},
    {'name': 'Red Dead Redemption 2', 'id': 1174180},
    {'name': 'Hearts of Iron IV', 'id': 394360},
    {'name': 'Farming Simulator 25', 'id': 2300320},
    {'name': 'ELDEN RING', 'id': 1245620},
    {'name': 'Project Zomboid', 'id': 108600},
    {'name': 'Euro Truck Simulator 2', 'id': 227300},
    {'name': 'ARK: Survival Ascended', 'id': 2399830},
    {'name': 'Terraria', 'id': 105600},
    {'name': "Sid Meier's Civilization VI", 'id': 289070},
    {'name': 'Cyberpunk 2077', 'id': 1091500},
    {'name': 'The Sims 4', 'id': 1222670},
    {'name': 'Satisfactory', 'id': 526870},
    {'name': 'Rocket League', 'id': 252950},
    {'name': 'The Forest', 'id': 242760},
    {'name': 'Deep Rock Galactic', 'id': 548430},
    {'name': "No Man's Sky", 'id': 275850},
    {'name': 'Phasmophobia', 'id': 739630},
    {'name': 'Lethal Company', 'id': 1966720},
    {'name': 'Subnautica', 'id': 264710}
]

# Initialize Local LLM connection
try:
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
except Exception as e:
    print("Warning: Could not initialize DeepSeek client. Ensure Ollama is running.")
    client = None

def fetch_telemetry_and_reviews(app_id, target_reviews=200):
    """Fetches raw reviews from the Steam Web API."""
    reviews_data = []
    cursor = '*'
    base_url = f"https://store.steampowered.com/appreviews/{app_id}"

    while len(reviews_data) < target_reviews:
        params = {'json': 1, 'filter': 'recent', 'language': 'english', 'cursor': cursor, 'num_per_page': 100, 'purchase_type': 'all'}
        try:
            response = requests.get(base_url, params=params, timeout=10)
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

    return pd.DataFrame(reviews_data)

def extract_quantitative_telemetry(df, game_name):
    """Calculates weighted Churn Point and Sentiment."""
    if df.empty: return None

    positive_df = df[df['voted_up'] == True]
    negative_df = df[df['voted_up'] == False]

    sentiment = round((len(positive_df) / len(df)) * 100, 1)
    churn_point = negative_df['playtime'].median() if not negative_df.empty else 0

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

def run_deepseek_inference(df, game_name):
    """Uses DeepSeek-R1 to extract qualitative Risk Domains from churn reviews."""
    if client is None or df.empty: return []
    
    neg_vets = df[df['voted_up'] == False].sort_values(by='playtime', ascending=False)
    if neg_vets.empty: return []
    
    context_payload = "\n---\n".join(neg_vets.head(15)['review_text'].tolist())

    prompt = f"""Analyze these {game_name} reviews as a Senior AAA Producer.
    Identify the 'Silent Killers' of player retention. Focus on:
    1. Design & Progression: Systemic misalignments (e.g. complexity vs. reward), unrewarding loops.
    2. Technical Stability: Optimization debt, 'First Hour Friction' (service barriers).
    3. Genre Friction: Conflicting expectations between systems.
    
    Output ONLY a JSON array of the top 3 issues with keys: 'issue', 'category', 'context', 'developer_action'."""

    try:
        response = client.chat.completions.create(
            model="deepseek-r1:8b",
            messages=[
                {"role": "system", "content": "You are a Game Industry Analyst. Output valid JSON array ONLY."},
                {"role": "user", "content": f"Reviews:\n{context_payload}\n\n{prompt}"}
            ],
            temperature=0.3
        )
        clean_content = re.sub(r'<think>.*?</think>', '', response.choices[0].message.content, flags=re.DOTALL).strip()
        start_idx = clean_content.find("[")
        end_idx = clean_content.rfind("]") + 1
        return json.loads(clean_content[start_idx:end_idx])
    except Exception as e:
        return []

def build_industry_dashboard(df):
    """Generates the visual Studio Risk framework based on the telemetry."""
    if df.empty: return

    # Industry-Rich Taxonomy
    def classify_retention(row):
        churn = row.get('Churn Point (Hours)', 0)
        sent = row.get('Sentiment (%)', 0)
        if churn > 400: return "The Veteran Wall (Stagnation Risk)"
        if churn < 15: return "The Technical Window (Optimization Debt)"
        if sent > 85: return "Systemic Health (Deep Agency)"
        return "Mechanical Friction (Loop Mismatch)"

    df['Category'] = df.apply(classify_retention, axis=1)

    color_map = {
        "The Veteran Wall (Stagnation Risk)": "#FF3366",   # Critical Risk
        "The Technical Window (Optimization Debt)": "#B388FF", # Barrier Risk
        "Systemic Health (Deep Agency)": "#00E676",      # Optimal
        "Mechanical Friction (Loop Mismatch)": "#FF9900"  # Design Risk
    }
    df['Color'] = df['Category'].map(color_map).fillna("#757575")

    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['Sentiment (%)'],
        y=df['Churn Point (Hours)'],
        mode='markers+text',
        text=df['Game'],
        marker=dict(size=14, color=df['Color'], line=dict(width=1, color='white')),
        name="Retention Status"
    ))

    fig.add_shape(type="rect", x0=0, y0=400, x1=60, y1=3000, fillcolor="#FF3366", opacity=0.1, layer="below", line_width=0)
    fig.add_shape(type="rect", x0=0, y0=0, x1=60, y1=15, fillcolor="#B388FF", opacity=0.1, layer="below", line_width=0)

    fig.update_layout(
        title="<b>General Industry Retention & Risk Profiles (Top 50 Scale)</b>",
        template="plotly_dark", paper_bgcolor='#121212', plot_bgcolor='#121212',
        xaxis=dict(title="Sentiment Maturity (%)", range=[0, 100]),
        yaxis=dict(title="Churn Depth (Median Playtime Hours)", type='log'),
        annotations=[
            dict(x=30, y=1.2, text="<b>Critical Technical Risk</b><br>Barrier to Entry High", showarrow=False, font=dict(color="#B388FF")),
            dict(x=30, y=1000, text="<b>Critical Studio Stagnation</b><br>Veteran Trust Collapse", showarrow=False, font=dict(color="#FF3366"))
        ]
    )
    fig.write_html("industry_dashboard.html")

def main():
    print("🚀 Initializing Top 50 Steam Live-Service Intelligence Pipeline...")
    
    telemetry_results = []
    ai_insights = []

    for game in GAMES:
        print(f"📦 Scraping and Processing: {game['name']}...")
        df = fetch_telemetry_and_reviews(game['id'])
        
        if df.empty:
            print(f"  ⚠️ Failed to retrieve data for {game['name']}")
            continue
            
        # 1. Macro Telemetry
        telemetry = extract_quantitative_telemetry(df, game['name'])
        if telemetry:
            telemetry_results.append(telemetry)
            
        # 2. Deep Qualitative Inference (DeepSeek-R1)
        insights = run_deepseek_inference(df, game['name'])
        if insights:
            print(f"  ✅ Extracted {len(insights)} high-fidelity Risk Domains via LLM")
            for item in insights:
                item['game'] = game['name']
                ai_insights.append(item)

    print("\n💾 Persisting Intelligence Data to Disk...")
    # Save Quantitative Pipeline
    if telemetry_results:
        final_telemetry_df = pd.DataFrame(telemetry_results).sort_values(by='Churn Point (Hours)', ascending=False)
        final_telemetry_df.to_csv("industry_top_50_analysis.csv", index=False)
        build_industry_dashboard(final_telemetry_df)
        print("  - Generated 'industry_top_50_analysis.csv'")
        print("  - Generated 'industry_dashboard.html'")

    # Save Qualitative Pipeline
    if ai_insights:
        final_insights_df = pd.DataFrame(ai_insights)
        final_insights_df.to_csv("deepseek_industry_insights.csv", index=False)
        print("  - Generated 'deepseek_industry_insights.csv'")

    print("\n✅ Pipeline Execution Complete.")

if __name__ == "__main__":
    main()
