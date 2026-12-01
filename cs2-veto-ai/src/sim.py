import time
import random
from src.game import VetoState, evaluate_terminal
from src.agents import greedy_move, minimax, alpha_beta, expectimax, softmax_move
from src.prob import load_team_data, get_matchup_probs


def run_match(team_a_probs, agent_a, agent_b, match_format="BO3", write_verbose=False, temperature=0.10):
    state = VetoState(match_format=match_format)
    history = []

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

        history.append((state.current_player, state.current_action_type, move))
        if write_verbose:
            print(f"  Turn {state.turn}: Team {state.current_player} ({active}) {state.current_action_type}s {move}")
        state = state.apply_action(move)

    final_maps = state.get_final_maps()
    win_prob = evaluate_terminal(state, team_a_probs)
    return win_prob, final_maps, history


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


def simulate_fixture(teams_data, team_a, team_b, match_format="BO3", agent="alpha_beta", use_smoothing=True, temperature=0.10):
    probs = get_matchup_probs(teams_data[team_a], teams_data[team_b], use_smoothing=use_smoothing)
    label = "Tier-Weighted" if use_smoothing else "Raw"
    print(f"\n=== {match_format} ({label}, {agent}): {team_a} (A) vs {team_b} (B) ===")

    win_prob, final_maps, _ = run_match(
        probs, agent, agent, match_format=match_format, write_verbose=True, temperature=temperature
    )
    map_label = "Final Map" if match_format == "BO1" else "Final Maps"
    print(f"{map_label}: {final_maps} | {team_a} Win Prob: {win_prob:.4f}")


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
    random.seed(42)

    matchup_probs = {
        "Ancient": 0.65, "Anubis": 0.55, "Cache": 0.50,
        "Dust2": 0.72, "Inferno": 0.30, "Mirage": 0.60, "Nuke": 0.25,
    }

    benchmark_pruning(matchup_probs, match_format="BO3")
    benchmark_pruning(matchup_probs, match_format="BO1")

    compare_expectimax(matchup_probs, "Team A", "Team B", match_format="BO3", trials=200)
    compare_expectimax(matchup_probs, "Team A", "Team B", match_format="BO1", trials=200)

    teams = load_team_data()
    ef_lv_probs = get_matchup_probs(teams["Eternal Fire"], teams["Lynn Vision"], use_smoothing=True)
    compare_expectimax(ef_lv_probs, "Eternal Fire", "Lynn Vision", match_format="BO3", trials=200)

    tl_navi_probs = get_matchup_probs(teams["Team Liquid"], teams["Na'Vi"], use_smoothing=True)
    compare_expectimax(tl_navi_probs, "Team Liquid", "Na'Vi", match_format="BO1", trials=200)