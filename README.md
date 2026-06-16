# Live-Service Player Churn Analysis

An exploratory data-and-LLM pipeline that asks **when** and **why** players leave Steam's top live-service titles, and argues that the usual suspect (monetization) is rarely the real driver. This is framed as market intelligence, not a validated causal study (see "Honest scope" below).

---

## Why aggregate review scores mislead

A 10-minute refund review and a 2,000-hour veteran quitting are weighted equally by Steam's headline score, which hides *when* players actually disengage. This project instead anchors every review to **playtime telemetry** and estimates a playtime-weighted "churn point": the hour count by which the core loop tends to break for each title.

## Pipeline

1. **Ingestion** (`collect_remaining_data.py`, `steam_retention_pipeline.py`): scrape Steam Web API review records and anchor sentiment to in-game playtime.
2. **Churn-point estimation** (`compute_stats.py`): weight sentiment by playtime to find the median hour at which disengagement concentrates.
3. **Theme extraction** (`analyze_remaining_insights.py`): a local DeepSeek-R1 model reads reviews and groups the structural reasons behind churn (for example "optimization debt" and "macroeconomic inflation"), going beyond surface complaints.
4. **Synthesis** (`generate_charts.py`, `final_dashboard_refit.py`): map themes into a churn-lifecycle taxonomy and a genre-friction framework.

## Directional findings

- **Monetization is usually a symptom, not the cause.** Across the surfaced themes, design/progression problems and technical stability (optimization debt) dominate the structural reasons players give for leaving.
- **Churn is not gradual, it hits walls.** Two concentration points stand out: an early technical barrier (under ~15 hours, the software resists being played) and a late "veteran wall" (400+ hours, macroeconomic stagnation or trust collapse).
- **Genre friction matters.** Mechanics that work technically but violate a genre's unspoken contract (for example punishing RNG in a "tough but fair" roguelike) drive disproportionate churn.

Figures for each of these are in `figures/`.

## Honest scope (read before citing)

This is **exploratory market intelligence**, not a measured causal result:

- The "churn point" is a **playtime-weighted review proxy**, not a direct measurement of when players actually stopped playing. It is most meaningful for live-service titles and less so for single-player or sandbox games.
- The structural themes are **LLM-labeled** (DeepSeek-R1) without inter-rater validation or ground truth, so they capture *what players say*, not a proven cause.
- Claims should be read as "associated with", not "causes".

---

## Repository layout

```
steam_retention_pipeline.py        Steam API ingestion and telemetry anchoring
collect_remaining_data.py          Data collection / backfill
compute_stats.py                   Playtime-weighted churn-point statistics
analyze_remaining_insights.py      Local DeepSeek-R1 theme extraction over reviews
generate_charts.py                 Result figures
final_dashboard_refit.py           Dashboard / summary figures
investigate_missing.py             Data-coverage diagnostics
LiveServiceLooterShooterAnalysis.ipynb   End-to-end analysis notebook
data/                              Top-50 analysis table, LLM insight labels, summary stats
figures/                          Sentiment-vs-churn, churn distribution, friction domains, etc.
```

## Running it

```bash
pip install -r requirements.txt   # pandas, matplotlib, requests; DeepSeek-R1 via a local Ollama server
python steam_retention_pipeline.py
python compute_stats.py
python generate_charts.py
```

The theme-extraction step expects a local [Ollama](https://ollama.com) server with a DeepSeek-R1 model pulled. Re-scraping the Steam Web API requires network access; the included `data/` lets you reproduce the statistics and figures without re-collecting.
