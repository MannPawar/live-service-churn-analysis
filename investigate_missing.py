import pandas as pd
import requests

games = [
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

df = pd.read_csv('industry_top_50_analysis.csv')
analyzed_games = set(df['Game'].tolist())

missing = [g for g in games if g['name'] not in analyzed_games]

print(f"Missing {len(missing)} games:")
def check_game(g):
    print(f"Checking {g['name']} (ID: {g['id']})...")
    try:
        url = f"https://store.steampowered.com/appreviews/{g['id']}?json=1"
        r = requests.get(url)
        data = r.json()
        if data.get('success') != 1:
            print(f"  Result: API Fail (Game likely unreleased, private or no review page)")
        else:
            total = data.get('query_summary', {}).get('total_reviews', 0)
            print(f"  Result: {total} reviews found.")
            if total == 0:
                print(f"  Reason: Game has no reviews yet (likely 'Coming Soon' or a playtest).")
    except Exception as e:
        print(f"  Error: {e}")

for g in missing:
    check_game(g)
    print("-" * 20)
