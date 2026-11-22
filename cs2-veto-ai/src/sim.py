from typing import Dict, Tuple
from src.game import VetoState, bo3_win_probability
from src.agents import greedy_move, minimax


def run_match(
    team_a_probs: Dict[str, float],
    agent_a: str,
    agent_b: str,
    write_verbose: bool = False,
) -> Tuple[float, Tuple[str, str, str]]:
    """Simulate a full 6-turn veto between two agents."""
    state = VetoState()

    while not state.is_terminal:
        active = agent_a if state.current_player == "A" else agent_b

        if active == "greedy":
            move = greedy_move(state, team_a_probs)
        elif active == "minimax":
            _, move, _ = minimax(state, team_a_probs)
        else:
            raise ValueError(f"Unknown agent: {active}")

        if write_verbose:
            print(f"  Turn {state.turn}: Team {state.current_player} ({active}) {state.current_action_type}s {move}")
        state = state.apply_action(move)

    final_maps = state.get_final_maps()
    win_prob = bo3_win_probability(final_maps, team_a_probs)
    return win_prob, final_maps


if __name__ == "__main__":
    # TEST 1: All 50/50 maps -> Minimax must return 0.500
    even_probs = {
        "Ancient": 0.5, "Anubis": 0.5, "Cache": 0.5,
        "Dust2": 0.5, "Inferno": 0.5, "Mirage": 0.5, "Nuke": 0.5,
    }
    score, move, nodes = minimax(VetoState(), even_probs)
    print(f"[Test 1 - Sanity Check] Score: {score:.3f} (Expected: 0.500) | Nodes Visited: {nodes}\n")

    # TEST 2: Realistic Uneven Matchup (Greedy vs Minimax)
    matchup_probs = {
        "Ancient": 0.65,
        "Anubis": 0.55,
        "Cache": 0.50,
        "Dust2": 0.72,
        "Inferno": 0.30,
        "Mirage": 0.60,
        "Nuke": 0.25,
    }

    print("[Test 2A - Greedy A vs Greedy B]")
    p_gg, maps_gg = run_match(matchup_probs, "greedy", "greedy", write_verbose=True)
    print(f"  -> Final Maps: {maps_gg} | Team A Win Prob: {p_gg:.4f}\n")

    print("[Test 2B - Minimax A vs Greedy B]")
    p_mg, maps_mg = run_match(matchup_probs, "minimax", "greedy", write_verbose=True)
    print(f"  -> Final Maps: {maps_mg} | Team A Win Prob: {p_mg:.4f}\n")

    # TEST 3: Minimax vs Minimax (Optimal Play by Both Sides)
    print("[Test 3 - Minimax A vs Minimax B]")
    p_mm, maps_mm = run_match(matchup_probs, "minimax", "minimax", write_verbose=True)
    print(f"  -> Final Maps: {maps_mm} | Team A Win Prob: {p_mm:.4f}")