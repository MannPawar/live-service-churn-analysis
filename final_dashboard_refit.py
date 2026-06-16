import pandas as pd
import plotly.graph_objects as go
import numpy as np

def build_final_master_dashboard():
    # 1. Load Data
    try:
        df_metrics = pd.read_csv('industry_top_50_analysis.csv')
        df_insights = pd.read_csv('deepseek_industry_insights.csv')
    except Exception as e:
        print(f"Error loading CSVs: {e}")
        return

    # 2. Process Insights for Hover
    # We want a string like: "Design: [Skill Floor], Tech: [Optimization Debt], Strategic: [Loop Mismatch]"
    game_insights = {}
    for name, group in df_insights.groupby('game'):
        top_issues = group.head(3)
        insight_str = "<br>".join([f"· <b>{row['category']}</b>: {row['issue']}" for _, row in top_issues.iterrows()])
        game_insights[name] = insight_str

    df_metrics['AI_Insights'] = df_metrics['Game'].map(game_insights).fillna("No deep insights available.")

    # 3. Retention Taxonomy & Coloring
    def classify_retention(row):
        churn = row['Churn Point (Hours)']
        sent = row['Sentiment (%)']
        if churn > 500: return "Veteran Wall (Stagnation Risk)"
        if churn < 15: return "Technical Window (Entry Barrier)"
        if sent > 85: return "Systemic Health (Deep Agency)"
        return "Mechanical Friction (Loop Mismatch)"

    df_metrics['Category'] = df_metrics.apply(classify_retention, axis=1)

    color_map = {
        "Veteran Wall (Stagnation Risk)": "#FF3366",   # Critical Risk
        "Technical Window (Entry Barrier)": "#B388FF", # Barrier Risk
        "Systemic Health (Deep Agency)": "#00E676",      # Optimal
        "Mechanical Friction (Loop Mismatch)": "#FF9900"  # Design Risk
    }
    df_metrics['Color'] = df_metrics['Category'].map(color_map).fillna("#757575")

    # 4. Build Plotly Master Matrix
    fig = go.Figure()

    # Data Points
    fig.add_trace(go.Scatter(
        x=df_metrics['Sentiment (%)'],
        y=df_metrics['Churn Point (Hours)'],
        mode='markers+text',
        text=df_metrics['Game'],
        textposition="top center",
        marker=dict(size=16, color=df_metrics['Color'], line=dict(width=1.5, color='white'), symbol='hexagon'),
        customdata=df_metrics['AI_Insights'],
        hovertemplate="<b>%{text}</b><br>Sentiment: %{x}%<br>Churn Depth: %{y}h<br><br><b>'SILENT KILLER' INSIGHTS:</b><br>%{customdata}<extra></extra>",
        name="Market Performance"
    ))

    # 5. Dashboard Annotations & Visual Framework
    fig.add_shape(type="rect", x0=0, y0=500, x1=60, y1=2000, fillcolor="#FF3366", opacity=0.1, layer="below", line_width=0)
    fig.add_shape(type="rect", x0=0, y0=0, x1=60, y1=15, fillcolor="#B388FF", opacity=0.1, layer="below", line_width=0)

    fig.update_layout(
        title="<b>General Industry Retention & Risk Profiles: MASTER REPORT</b><br><sup>Top 50 Industry Study (March 2026 Cohort)</sup>",
        template="plotly_dark", 
        height=900,
        paper_bgcolor='#121212', 
        plot_bgcolor='#1A1A1A',
        xaxis=dict(title="Sentiment Maturity (%)", range=[0, 100], gridcolor='#263238'),
        yaxis=dict(title="Retention Threshold (Churn Point in Hours)", type='log', gridcolor='#263238'),
        annotations=[
            dict(x=15, y=0.5, text="<b>Critical Technical Barrier</b><br>Onboarding & Optimization Debt", showarrow=False, font=dict(color="#B388FF", size=14)),
            dict(x=15, y=1200, text="<b>Critical Studio Stagnation</b><br>Veteran Discovery Wall", showarrow=False, font=dict(color="#FF3366", size=14)),
            dict(x=90, y=100, text="<b>Systemic Health Zone</b>", showarrow=False, font=dict(color="#00E676", size=14))
        ]
    )

    fig.write_html("industry_master_report_v2.html")
    print("Master Industry Report saved as 'industry_master_report_v2.html'")

if __name__ == "__main__":
    build_final_master_dashboard()
