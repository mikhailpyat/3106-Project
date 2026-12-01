from src.prob import load_team_data, get_matchup_probs
from src.sim import run_match

# Populate this list with Stage 2 (Day 2+) results.
# team_a = the team that banned first on HLTV.
STAGE2_RESULTS = [
    {
        "team_a": "1win", "team_b": "G2", "format": "BO3",
        "opening_bans": ("Nuke", "Cache"),
        "actual_maps": ("Dust2", "Inferno", "Mirage"),
        "winner": "B",
    },
    {
        "team_a": "Astralis", "team_b": "FUT", "format": "BO3",
        "opening_bans": ("Anubis", "Inferno"),
        "actual_maps": ("Dust2", "Mirage", "Ancient"),
        "winner": "B",
    },
    {
        "team_a": "Eternal Fire", "team_b": "Lynn Vision", "format": "BO3",
        "opening_bans": ("Nuke", "Mirage"),
        "actual_maps": ("Ancient", "Dust2", "Cache"),
        "winner": "A",
    },
    {
        "team_a": "PariVision", "team_b": "Imperial", "format": "BO3",
        "opening_bans": ("Nuke", "Ancient"),
        "actual_maps": ("Dust2", "Cache", "Inferno"),
        "winner": "A",
    },
    {
        "team_a": "100 Thieves", "team_b": "Nemiga", "format": "BO1",
        "opening_bans": ("Inferno", "Dust2"),
        "actual_maps": ("Nuke",),
        "winner": "B",
    },
    {
        "team_a": "mibr", "team_b": "Ninjas in Pyjamas", "format": "BO1",
        "opening_bans": ("Dust2", "Ancient"),
        "actual_maps": ("Nuke",),
        "winner": "B",
    },
    {
        "team_a": "Team Liquid", "team_b": "Na'Vi", "format": "BO1",
        "opening_bans": ("Ancient", "Cache"),
        "actual_maps": ("Mirage",),
        "winner": "B",
    },
    {
        "team_a": "FlyQuest", "team_b": "The MongolZ", "format": "BO1",
        "opening_bans": ("Ancient", "Mirage"),
        "actual_maps": ("Inferno",),
        "winner": "B",
    },
    # Paste additional Stage 2 Day 3+ matches here...
    {
        "team_a": "Nemiga",
        "team_b": "1win",
        "format": "BO3",
        "opening_bans": ("Inferno", "Nuke"),
        "actual_maps": ("Ancient", "Cache", "Dust2"),
        "winner": "B",
    },
    {
        "team_a": "The MongolZ",
        "team_b": "Astralis",
        "format": "BO3",
        "opening_bans": ("Anubis", "Mirage"),
        "actual_maps": ("Inferno", "Ancient", "Cache"),
        "winner": "B",
    },
    {
        "team_a": "Na'Vi",
        "team_b": "Ninjas in Pyjamas",
        "format": "BO3",
        "opening_bans": ("Nuke", "Anubis"),
        "actual_maps": ("Inferno", "Mirage", "Ancient"),
        "winner": "B",
    },
    {
        "team_a": "mibr",
        "team_b": "Team Liquid",
        "format": "BO3",
        "opening_bans": ("Dust2", "Ancient"),
        "actual_maps": ("Cache", "Anubis", "Mirage"),
        "winner": "A",
    },
    {
        "team_a": "Eternal Fire",
        "team_b": "FlyQuest",
        "format": "BO3",
        "opening_bans": ("Nuke", "Mirage"),
        "actual_maps": ("Ancient", "Inferno", "Anubis"),
        "winner": "B",
    },
    {
        "team_a": "PariVision",
        "team_b": "100 Thieves",
        "format": "BO3",
        "opening_bans": ("Nuke", "Ancient"),
        "actual_maps": ("Inferno", "Dust2", "Mirage"),
        "winner": "B",
    },
    {
        "team_a": "mibr",
        "team_b": "Nemiga",
        "format": "BO3",
        "opening_bans": ("Dust2", "Inferno"),
        "actual_maps": ("Anubis", "Ancient", "Cache"),
        "winner": "B",
    },
    {
        "team_a": "FlyQuest",
        "team_b": "100 Thieves",
        "format": "BO3",
        "opening_bans": ("Mirage", "Anubis"),
        "actual_maps": ("Cache", "Dust2", "Ancient"),
        "winner": "B",
    },
    {
        "team_a": "Na'Vi",
        "team_b": "The MongolZ",
        "format": "BO3",
        "opening_bans": ("Dust2", "Anubis"),
        "actual_maps": ("Cache", "Nuke", "Inferno"),
        "winner": "A",
    },
]


def evaluate_agent(teams_data, results, agent_name, temperature=0.10):
    bo3_ban_hits = bo3_ban_total = 0
    bo3_pick_exact = bo3_pick_set = bo3_pick_total = 0
    bo3_decider_hits = 0
    bo3_map_hits = bo3_map_total = 0
    bo3_exact = bo3_count = 0
    bo1_hits = bo1_count = 0
    winner_hits = 0

    for m in results:
        probs = get_matchup_probs(teams_data[m["team_a"]], teams_data[m["team_b"]], use_smoothing=True)
        win_prob, pred_maps, history = run_match(
            probs, agent_name, agent_name, match_format=m["format"], temperature=temperature
        )

        # Winner accuracy
        pred_winner = "A" if win_prob >= 0.5 else "B"
        if pred_winner == m["winner"]:
            winner_hits += 1

        if m["format"] == "BO3":
            bo3_count += 1
            pred_bans = (history[0][2], history[1][2])
            bo3_ban_hits += sum(p == a for p, a in zip(pred_bans, m["opening_bans"]))
            bo3_ban_total += 2

            # Split Picks (Turns 2-3) vs. Decider (Map 3)
            bo3_pick_exact += sum(p == a for p, a in zip(pred_maps[:2], m["actual_maps"][:2]))
            bo3_pick_set += len(set(pred_maps[:2]) & set(m["actual_maps"][:2]))
            bo3_pick_total += 2

            if pred_maps[2] == m["actual_maps"][2]:
                bo3_decider_hits += 1

            overlap = len(set(pred_maps) & set(m["actual_maps"]))
            bo3_map_hits += overlap
            bo3_map_total += 3
            if overlap == 3:
                bo3_exact += 1
        else:
            bo1_count += 1
            if pred_maps[0] == m["actual_maps"][0]:
                bo1_hits += 1

    print(f"\n=== Evaluation Summary: {agent_name} ===")
    if bo3_count:
        print(f"  BO3 Opening Bans: {bo3_ban_hits}/{bo3_ban_total} ({bo3_ban_hits/bo3_ban_total:.1%})")
        print(f"  BO3 Picked Maps:  {bo3_pick_exact}/{bo3_pick_total} exact ({bo3_pick_exact/bo3_pick_total:.1%}) | {bo3_pick_set}/{bo3_pick_total} either slot ({bo3_pick_set/bo3_pick_total:.1%})")
        print(f"  BO3 Decider Map:  {bo3_decider_hits}/{bo3_count} ({bo3_decider_hits/bo3_count:.1%})")
        print(f"  BO3 Map Overlap:  {bo3_map_hits}/{bo3_map_total} ({bo3_map_hits/bo3_map_total:.1%}) | Exact 3/3: {bo3_exact}/{bo3_count}")
    if bo1_count:
        print(f"  BO1 Exact Map:    {bo1_hits}/{bo1_count} ({bo1_hits/bo1_count:.1%})")
    print(f"  Match Winners:    {winner_hits}/{len(results)} ({winner_hits/len(results):.1%})")


if __name__ == "__main__":
    teams = load_team_data()
    for agent in ["greedy", "alpha_beta", "expectimax"]:
        evaluate_agent(teams, STAGE2_RESULTS, agent, temperature=0.10)