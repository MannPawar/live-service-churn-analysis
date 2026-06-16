import pandas as pd

df = pd.read_csv('deepseek_industry_insights.csv')

# Category distribution
print('=== CATEGORY DISTRIBUTION ===')
cats = df['category'].value_counts()
total = len(df)
for cat, count in cats.items():
    print(f'{cat}: {count} ({round(count/total*100,1)}%)')

print(f'\nTotal insights: {total}')
print(f'Total unique games: {df.game.nunique()}')

# Top 5 highest churn games
print('\n=== ANALYSIS CSV ===')
adf = pd.read_csv('industry_top_50_analysis.csv')
print('\nTop 10 HIGHEST churn (veterans leaving):')
top = adf.nlargest(10, 'Churn Point (Hours)')
for _, r in top.iterrows():
    print(f"  {r['Game']}: {r['Sentiment (%)']}% sent, {r['Churn Point (Hours)']}hr churn")

print('\nTop 10 LOWEST churn (early dropoff):')
bot = adf.nsmallest(10, 'Churn Point (Hours)')
for _, r in bot.iterrows():
    print(f"  {r['Game']}: {r['Sentiment (%)']}% sent, {r['Churn Point (Hours)']}hr churn")

print('\nLOWEST sentiment (most negative):')
neg = adf.nsmallest(8, 'Sentiment (%)')
for _, r in neg.iterrows():
    print(f"  {r['Game']}: {r['Sentiment (%)']}% sent, {r['Churn Point (Hours)']}hr churn")

print('\nHIGHEST sentiment (most positive):')
pos = adf.nlargest(8, 'Sentiment (%)')
for _, r in pos.iterrows():
    print(f"  {r['Game']}: {r['Sentiment (%)']}% sent, {r['Churn Point (Hours)']}hr churn")

# Games with Genre Friction issues
print('\n=== GENRE FRICTION GAMES ===')
gf = df[df['category']=='Genre Friction']
for _, r in gf.iterrows():
    print(f"  {r['game']}: {r['issue'][:90]}")

# median churn overall
print(f"\nMedian churn across Top 50: {adf['Churn Point (Hours)'].median()} hrs")
print(f"Mean sentiment across Top 50: {adf['Sentiment (%)'].mean():.1f}%")
