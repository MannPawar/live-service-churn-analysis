import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch, FancyBboxPatch
import pandas as pd
import numpy as np
import re

plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor': '#0f1117',
    'axes.edgecolor': '#2a2d3a',
    'axes.labelcolor': '#e0e0e0',
    'text.color': '#e0e0e0',
    'xtick.color': '#a0a0b0',
    'ytick.color': '#a0a0b0',
    'grid.color': '#1e2130',
    'grid.alpha': 0.6,
    'font.family': 'sans-serif',
    'font.size': 11,
})

adf = pd.read_csv('industry_top_50_analysis.csv')
idf = pd.read_csv('deepseek_industry_insights.csv')


# ═══════════════════════════════════════════════════════
# FIX 1: Churn Distribution — Histogram + Top/Bottom 5
# Clean, readable, shows the bimodal shape
# ═══════════════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [1.6, 1]})

# LEFT: Histogram of churn points
churn = adf['Churn Point (Hours)']

# Custom bins to show the distribution clearly
bins = [0, 10, 25, 50, 100, 200, 400, 800, 3000]
counts, edges, patches_hist = ax1.hist(churn, bins=bins, color='#6366f1', edgecolor='#0f1117', 
                                        linewidth=1.5, alpha=0.9, rwidth=0.85)

# Color the bins
bin_colors = ['#ff4d6a', '#ff6b81', '#ffa726', '#ffa726', '#42a5f5', '#42a5f5', '#ab47bc', '#ab47bc']
for patch, color in zip(patches_hist, bin_colors):
    patch.set_facecolor(color)

# Add count labels on top of bars
for count, patch in zip(counts, patches_hist):
    if count > 0:
        ax1.text(patch.get_x() + patch.get_width()/2, count + 0.3, 
                f'{int(count)}', ha='center', va='bottom', fontsize=11, 
                fontweight='bold', color='white')

ax1.set_xlabel('Churn Point (Hours)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Games', fontsize=12, fontweight='bold')
ax1.set_title('Where Players Leave: Churn Distribution', fontsize=14, fontweight='bold', color='white')
ax1.set_xscale('log')
ax1.set_xticks([5, 10, 25, 50, 100, 200, 400, 1000, 2500])
ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
ax1.set_ylim(0, max(counts) + 2)

# Zone annotations
ax1.axvline(x=10, color='#ff4d6a', linestyle='--', alpha=0.4, linewidth=1)
ax1.axvline(x=300, color='#ab47bc', linestyle='--', alpha=0.4, linewidth=1)
ax1.text(4, max(counts) + 1, '← Early Exit', fontsize=9, color='#ff4d6a', fontweight='bold')
ax1.text(500, max(counts) + 1, 'Veteran Wall →', fontsize=9, color='#ab47bc', fontweight='bold')

ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.grid(axis='y', alpha=0.15)

# RIGHT: Top 5 and Bottom 5 games as a clean comparison
top5 = adf.nlargest(5, 'Churn Point (Hours)')[['Game', 'Churn Point (Hours)', 'Sentiment (%)']].reset_index(drop=True)
bot5 = adf.nsmallest(5, 'Churn Point (Hours)')[['Game', 'Churn Point (Hours)', 'Sentiment (%)']].reset_index(drop=True)

ax2.set_xlim(0, 10)
ax2.set_ylim(0, 12)
ax2.axis('off')
ax2.set_title('Extremes of the Distribution', fontsize=13, fontweight='bold', color='white', pad=10)

# Top 5 header
ax2.text(5, 11.3, '🔥 Veteran Wall (Highest Churn)', fontsize=10, fontweight='bold', 
         ha='center', color='#ab47bc')
for i, (_, row) in enumerate(top5.iterrows()):
    y = 10.3 - i * 0.85
    hrs = f"{row['Churn Point (Hours)']:.0f}" if row['Churn Point (Hours)'] < 10000 else f"{row['Churn Point (Hours)']:.0f}"
    ax2.text(0.5, y, row['Game'], fontsize=9, fontweight='bold', color='white', va='center')
    ax2.text(7.5, y, f"{hrs} hrs", fontsize=9, color='#ab47bc', ha='right', va='center', fontweight='bold')
    ax2.text(9.5, y, f"{row['Sentiment (%)']:.0f}%", fontsize=9, color='#a0a0b0', ha='right', va='center')

# Divider
ax2.plot([0.5, 9.5], [5.7, 5.7], color='#2a2d3a', linewidth=1)

# Bottom 5 header
ax2.text(5, 5.2, '⚠️ Early Exit (Lowest Churn)', fontsize=10, fontweight='bold',
         ha='center', color='#ff4d6a')
for i, (_, row) in enumerate(bot5.iterrows()):
    y = 4.2 - i * 0.85
    ax2.text(0.5, y, row['Game'], fontsize=9, fontweight='bold', color='white', va='center')
    ax2.text(7.5, y, f"{row['Churn Point (Hours)']:.1f} hrs", fontsize=9, color='#ff4d6a', 
             ha='right', va='center', fontweight='bold')
    ax2.text(9.5, y, f"{row['Sentiment (%)']:.0f}%", fontsize=9, color='#a0a0b0', ha='right', va='center')

plt.tight_layout()
plt.savefig('chart_churn_distribution.png', dpi=200, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("✅ Chart 1: Churn Distribution (histogram + extremes) saved.")


# ═══════════════════════════════════════════════════════
# FIX 2: Silent Killers — Extract Monetization category
# Scan insights for monetization keywords to split it out
# ═══════════════════════════════════════════════════════
monetization_keywords = [
    'monetiz', 'microtransaction', 'pay-to-win', 'pay to win', 'p2w',
    'dlc', 'loot box', 'lootbox', 'premium', 'battle pass', 'battlepass',
    'pricing', 'price', 'expensive', 'cash shop', 'cash grab', 
    'money', 'wallet', 'greed', 'predatory', 'exploit',
    'free-to-play', 'free to play', 'f2p', 'packs', 'currency',
    'inflation', 'economy', 'devalue'
]

def is_monetization(row):
    text = (str(row.get('issue', '')) + ' ' + str(row.get('context', ''))).lower()
    return any(kw in text for kw in monetization_keywords)

idf_copy = idf.copy()
idf_copy['is_monetization'] = idf_copy.apply(is_monetization, axis=1)

# Reclassify
def reclassify(row):
    if row['is_monetization']:
        return 'Monetization & Economy'
    return row['category']

idf_copy['display_category'] = idf_copy.apply(reclassify, axis=1)

cats = idf_copy['display_category'].value_counts()
print("\nReclassified breakdown:")
for cat, count in cats.items():
    print(f"  {cat}: {count} ({round(count/len(idf_copy)*100,1)}%)")

fig, ax = plt.subplots(figsize=(8, 8))

labels = cats.index.tolist()
sizes = cats.values.tolist()

# Map colors: Design=Indigo, Technical=Rose, Monetization=Amber, Genre=Cyan
color_map = {
    'Design & Progression': '#6366f1',
    'Technical Stability': '#f43f5e', 
    'Monetization & Economy': '#fbbf24',
    'Genre Friction': '#22d3ee',
}
colors_donut = [color_map.get(l, '#888888') for l in labels]
explode = [0.03] * len(labels)

wedges, texts, autotexts = ax.pie(
    sizes, labels=None, autopct='%1.1f%%', startangle=140,
    colors=colors_donut, explode=explode, pctdistance=0.78,
    wedgeprops=dict(width=0.42, edgecolor='#0f1117', linewidth=2.5)
)

for t in autotexts:
    t.set_fontsize(13)
    t.set_fontweight('bold')
    t.set_color('white')

# Center text
ax.text(0, 0.06, '141', fontsize=36, fontweight='bold', ha='center', va='center', color='white')
ax.text(0, -0.1, 'AI Insights', fontsize=12, ha='center', va='center', color='#a0a0b0')

# Legend with counts
legend_labels = [f'{l}  ({s})' for l, s in zip(labels, sizes)]
ax.legend(wedges, legend_labels, loc='lower center', bbox_to_anchor=(0.5, -0.08),
          fontsize=11, facecolor='#1a1d2e', edgecolor='#2a2d3a', labelcolor='white',
          ncol=1, framealpha=0.9)

ax.set_title('The True "Silent Killers" of Player Retention', 
             fontsize=16, fontweight='bold', pad=20, color='white')

plt.tight_layout()
plt.savefig('chart_silent_killers.png', dpi=200, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("✅ Chart 2: Silent Killers (with Monetization split) saved.")


# ═══════════════════════════════════════════════════════
# FIX 3: Sentiment vs Churn — Cleaner, fewer labels
# Only label the truly important games, no quadrant text
# ═══════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 7))

x = adf['Churn Point (Hours)']
y = adf['Sentiment (%)']

# Color by sentiment tier
scatter_colors = []
for s in y:
    if s < 55:
        scatter_colors.append('#f43f5e')
    elif s < 75:
        scatter_colors.append('#fbbf24')
    elif s < 90:
        scatter_colors.append('#38bdf8')
    else:
        scatter_colors.append('#34d399')

ax.scatter(x, y, c=scatter_colors, s=90, alpha=0.85, edgecolors='white', linewidths=0.4, zorder=5)

# Label ONLY the most important games (6 key ones - no clutter)
key_labels = {
    'Dota 2': (2625.9, 68.5, 12, -15),
    'Warframe': (402.3, 91.5, 10, -12),
    'The Sims 4': (293.4, 41.0, 10, 8),
    'Overwatch 2': (31.6, 47.5, 10, -12),
    'Stardew Valley': (32.2, 98.0, 10, 8),
    'VRChat': (1.4, 83.5, 10, 8),
}

for name, (cx, cy, offx, offy) in key_labels.items():
    ax.annotate(name, (cx, cy), textcoords="offset points", xytext=(offx, offy),
                fontsize=10, color='white', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#888899', lw=1.2),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a1d2e', edgecolor='#3a3d50', alpha=0.85))

# Simple zone shading instead of text clutter
ax.axhspan(35, 75, xmin=0, xmax=1, alpha=0.04, color='#f43f5e')  # Low sentiment zone
ax.axhline(y=75, color='#3a3d50', linestyle=':', alpha=0.4, linewidth=1)

# Simple zone labels at edges
ax.text(1.2, 38, 'Danger Zone', fontsize=9, color='#f43f5e', alpha=0.6, fontstyle='italic')
ax.text(1.2, 99, 'Healthy', fontsize=9, color='#34d399', alpha=0.6, fontstyle='italic')

ax.set_xlabel('Churn Point (Hours)', fontsize=13, fontweight='bold')
ax.set_ylabel('Sentiment (%)', fontsize=13, fontweight='bold')
ax.set_title('Sentiment vs. Churn Point — Top 50 Steam Games', fontsize=15, fontweight='bold', pad=15, color='white')
ax.set_xscale('log')
ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
ax.set_xticks([1, 5, 10, 50, 100, 500, 2500])
ax.set_ylim(35, 102)
ax.grid(True, alpha=0.08)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

legend_elements = [
    Patch(facecolor='#f43f5e', label='< 55% Sentiment'),
    Patch(facecolor='#fbbf24', label='55–75%'),
    Patch(facecolor='#38bdf8', label='75–90%'),
    Patch(facecolor='#34d399', label='90%+'),
]
ax.legend(handles=legend_elements, loc='lower left', fontsize=10,
          facecolor='#1a1d2e', edgecolor='#2a2d3a', labelcolor='white')

plt.tight_layout()
plt.savefig('chart_sentiment_vs_churn.png', dpi=200, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("✅ Chart 3: Sentiment vs Churn (cleaned up) saved.")

print("\n🎉 All 3 fixed charts generated!")
