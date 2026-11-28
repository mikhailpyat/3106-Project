import json
from src.game import ACTIVE_DUTY_MAPS, VetoState
from src.agents import alpha_beta


def load_team_data(filepath="data/major_teams.json"):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

# Unadjusted win rate (wins / total) used as a baseline to compare against
# the smoothed model. Defaults to 0.5 if the team has 0 games on the map.
def raw_win_rate(overall):
    wins, losses = overall
    total = wins + losses
    if total == 0:
        return 0.5
    return wins / total

# Estimates a team's true map strength by handling three CS2 data issues:
# 1. Permabans: 0 games played in 3 months signals an avoided map, not a 50/50
#    coin flip, so [0, 0] records return permaban_prior (default 0.25).
# 2. Opponent quality: T1/LAN games count full (w1=1.0), while remaining
#    T2/online games are discounted (w2=0.15).
# 3. Small sample sizes: Adds virtual 50/50 games (prior_strength=4.0 -> 2W/2L)
#    so a 2-0 record doesn't look like an unbeatable 100% win rate.
def tier_weighted_win_rate(overall, t1, w1=1.0, w2=0.15, prior_strength=4.0, permaban_prior=0.25):
    ov_w, ov_l = overall
    if ov_w + ov_l == 0:
        return permaban_prior

    t1_w, t1_l = t1

    # subtract T1 from overall to get the T2/online remainder
    t2_w = max(0, ov_w - t1_w)
    t2_l = max(0, ov_l - t1_l)

    weighted_wins = (w1 * t1_w) + (w2 * t2_w)
    weighted_games = (w1 * (t1_w + t1_l)) + (w2 * (t2_w + t2_l))

    # Bayesian smoothing: pull small samples toward a 0.5 prior
    alpha = prior_strength / 2.0
    return (weighted_wins + alpha) / (weighted_games + prior_strength)

# Converts two teams' independent map win rates into a head-to-head
# probability of Team A beating Team B using the Log5 formula.
# Ref: https://en.wikipedia.org/wiki/Log5
def log5(p_a, p_b):
    # clamp to avoid division by zero on 0% or 100% raw win rates
    p_a = max(0.01, min(0.99, p_a))
    p_b = max(0.01, min(0.99, p_b))

    num = p_a - (p_a * p_b)
    den = p_a + p_b - (2.0 * p_a * p_b)
    return num / den


def get_matchup_probs(team_a_stats, team_b_stats, use_smoothing=True, w1=1.0, w2=0.15, prior_strength=4.0):
    matchup = {}
    for m in ACTIVE_DUTY_MAPS:
        a_map = team_a_stats[m]
        b_map = team_b_stats[m]

        if use_smoothing:
            p_a = tier_weighted_win_rate(a_map["overall"], a_map["t1"], w1, w2, prior_strength)
            p_b = tier_weighted_win_rate(b_map["overall"], b_map["t1"], w1, w2, prior_strength)
        else:
            p_a = raw_win_rate(a_map["overall"])
            p_b = raw_win_rate(b_map["overall"])

        matchup[m] = log5(p_a, p_b)
    return matchup


if __name__ == "__main__":
    teams = load_team_data()
    a_name, b_name = "Team Liquid", "Ninjas in Pyjamas"

    raw_probs = get_matchup_probs(teams[a_name], teams[b_name], use_smoothing=False)
    smooth_probs = get_matchup_probs(teams[a_name], teams[b_name], use_smoothing=True)

    print(f"Matchup: {a_name} vs {b_name}")
    print(f"{'Map':<10} | {'Raw Log5':<10} | {'Tier-Weighted':<13}")
    print("-" * 39)
    for m in ACTIVE_DUTY_MAPS:
        print(f"{m:<10} | {raw_probs[m]:<10.4f} | {smooth_probs[m]:<13.4f}")

    # check if smoothing changes the optimal BO3 opening ban
    r_score, r_move, _ = alpha_beta(VetoState(match_format="BO3"), raw_probs)
    s_score, s_move, _ = alpha_beta(VetoState(match_format="BO3"), smooth_probs)

    print(f"\nBO3 Opening Ban (Raw):           {r_move} (Win Prob: {r_score:.4f})")
    print(f"BO3 Opening Ban (Tier-Weighted): {s_move} (Win Prob: {s_score:.4f})")