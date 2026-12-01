import time
import random
from src.game import VetoState, evaluate_terminal
from src.agents import greedy_move, minimax, alpha_beta
from src.prob import load_team_data, get_matchup_probs
from src.agents import softmax_move, expectimax


def run_match(team_a_probs, agent_a, agent_b, match_format="BO3", write_verbose=False, temperature=0.10):
    state = VetoState(match_format=match_format)

    while not state.is_terminal:
        active = agent_a if state.current_player == "A" else agent_b

        if active == "greedy":
            move = greedy_move(state, team_a_probs)
        elif active == "minimax":
            _, move, _ = minimax(state, team_a_probs)
        elif active == "alpha_beta":
            _, move, _ = alpha_beta(state, team_a_probs)
        elif active == "expectimax":
            _, move, _ = expectimax(
                state, team_a_probs, agent_player=state.current_player, temperature=temperature
            )
        elif active == "softmax":
            move = softmax_move(state, team_a_probs, temperature=temperature)
        else:
            raise ValueError(f"Unknown agent: {active}")

        if write_verbose:
            print(f"  Turn {state.turn}: Team {state.current_player} ({active}) {state.current_action_type}s {move}")
        state = state.apply_action(move)

    final_maps = state.get_final_maps()
    win_prob = evaluate_terminal(state, team_a_probs)
    return win_prob, final_maps


def benchmark_pruning(team_a_probs, match_format="BO3"):
    state = VetoState(match_format=match_format)

    t0 = time.perf_counter()
    mm_score, mm_move, mm_nodes = minimax(state, team_a_probs)
    mm_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    ab_score, ab_move, ab_nodes = alpha_beta(state, team_a_probs)
    ab_ms = (time.perf_counter() - t0) * 1000

    assert abs(mm_score - ab_score) < 1e-9, "Alpha-Beta score mismatch!"

    print(f"--- Pruning Benchmark ({match_format}) ---")
    print(f"Minimax:    move={mm_move}, score={mm_score:.4f}, nodes={mm_nodes}, time={mm_ms:.1f}ms")
    print(f"Alpha-Beta: move={ab_move}, score={ab_score:.4f}, nodes={ab_nodes}, time={ab_ms:.1f}ms")
    print(f"Speedup:    {mm_nodes / ab_nodes:.2f}x fewer nodes\n")

# Runs a full Alpha-Beta vs Alpha-Beta veto simulation for a real matchup
def simulate_fixture(teams_data, team_a, team_b, match_format="BO3", use_smoothing=True):
    probs = get_matchup_probs(teams_data[team_a], teams_data[team_b], use_smoothing=use_smoothing)
    label = "Tier-Weighted" if use_smoothing else "Raw"
    print(f"\n=== {match_format} ({label}): {team_a} (A) vs {team_b} (B) ===")

    win_prob, final_maps = run_match(
        probs, "alpha_beta", "alpha_beta", match_format=match_format, write_verbose=True
    )

    if match_format == "BO1":
        print(f"Final Map: {final_maps} | {team_a} Win Prob: {win_prob:.4f}")
    else:
        print(f"Final Maps: {final_maps} | {team_a} Win Prob: {win_prob:.4f}")

def compare_expectimax(team_a_probs, team_a_name, team_b_name, match_format="BO3", trials=200):
    print(f"\n=== Expectimax vs Alpha-Beta ({match_format}): {team_a_name} vs {team_b_name} ===")
    for tau in [0.02, 0.10, 0.50]:
        ab_total = sum(
            run_match(team_a_probs, "alpha_beta", "softmax", match_format, temperature=tau)[0]
            for _ in range(trials)
        ) / trials
        ex_total = sum(
            run_match(team_a_probs, "expectimax", "softmax", match_format, temperature=tau)[0]
            for _ in range(trials)
        ) / trials
        print(f"  tau={tau:<4} | Alpha-Beta avg: {ab_total:.4f} | Expectimax avg: {ex_total:.4f} | Diff: {ex_total - ab_total:+.4f}")

if __name__ == "__main__":
    even_probs = {
        "Ancient": 0.5, "Anubis": 0.5, "Cache": 0.5,
        "Dust2": 0.5, "Inferno": 0.5, "Mirage": 0.5, "Nuke": 0.5,
    }
    score, move, nodes = minimax(VetoState(), even_probs)
    print(f"50/50 check: score={score:.3f} (expected 0.500), nodes={nodes}\n")

    matchup_probs = {
        "Ancient": 0.65,
        "Anubis": 0.55,
        "Cache": 0.50,
        "Dust2": 0.72,
        "Inferno": 0.30,
        "Mirage": 0.60,
        "Nuke": 0.25,
    }

    print("BO3: Greedy vs Greedy")
    p_gg, maps_gg = run_match(matchup_probs, "greedy", "greedy", write_verbose=True)
    print(f"Final Maps: {maps_gg} | Win Prob: {p_gg:.4f}\n")

    print("BO3: Minimax vs Greedy")
    p_mg, maps_mg = run_match(matchup_probs, "minimax", "greedy", write_verbose=True)
    print(f"Final Maps: {maps_mg} | Win Prob: {p_mg:.4f}\n")

    print("BO3: Minimax vs Minimax")
    p_mm, maps_mm = run_match(matchup_probs, "minimax", "minimax", write_verbose=True)
    print(f"Final Maps: {maps_mm} | Win Prob: {p_mm:.4f}\n")

    benchmark_pruning(matchup_probs, match_format="BO3")
    benchmark_pruning(matchup_probs, match_format="BO1")

    print("BO1: Alpha-Beta vs Greedy")
   
    p_bo1, maps_bo1 = run_match(matchup_probs, "alpha_beta", "greedy", match_format="BO1", write_verbose=True)
    print(f"Final Map: {maps_bo1[0]} | Win Prob: {p_bo1:.4f}")
    teams = load_team_data()
    fixtures = [
        ("1win", "G2", "BO3"),
        ("Astralis", "FUT", "BO3"),
        ("100 Thieves", "Nemiga", "BO1"),
        ("mibr", "Ninjas in Pyjamas", "BO1"),
        ("Team Liquid", "Na'Vi", "BO1"),
        ("FlyQuest", "The MongolZ", "BO1"),
        ("Eternal Fire", "Lynn Vision", "BO3"),
        ("PariVision", "Imperial", "BO3"),
    ]

    for team_a, team_b, fmt in fixtures:
        simulate_fixture(teams, team_a, team_b, match_format=fmt, use_smoothing=True)

# --- Commit 5: Expectimax vs. Alpha-Beta ---
    random.seed(42)

    print("\nBO3: Expectimax vs Softmax (tau=0.10)")
    p_ex, maps_ex = run_match(
        matchup_probs, "expectimax", "softmax", match_format="BO3", write_verbose=True, temperature=0.10
    )
    print(f"Final Maps: {maps_ex} | Win Prob: {p_ex:.4f}")

    compare_expectimax(matchup_probs, "Team A", "Team B", match_format="BO3", trials=200)
    compare_expectimax(matchup_probs, "Team A", "Team B", match_format="BO1", trials=200)

    # Real Major matchup sensitivity tests
    ef_lv_probs = get_matchup_probs(teams["Eternal Fire"], teams["Lynn Vision"], use_smoothing=True)
    compare_expectimax(ef_lv_probs, "Eternal Fire", "Lynn Vision", match_format="BO3", trials=200)

    tl_navi_probs = get_matchup_probs(teams["Team Liquid"], teams["Na'Vi"], use_smoothing=True)
    compare_expectimax(tl_navi_probs, "Team Liquid", "Na'Vi", match_format="BO1", trials=200)