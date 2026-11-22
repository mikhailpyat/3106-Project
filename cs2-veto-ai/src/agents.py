from typing import Dict, Optional, Tuple
from src.game import VetoState, bo3_win_probability

"""
Baseline agent with zero lookahead:
- Team A picks its highest win-rate map and bans its lowest.
- Team B bans Team A's highest win-rate map and picks Team A's lowest.
"""
def greedy_move(state: VetoState, team_a_probs: Dict[str, float]) -> str:
    actions = state.get_legal_actions()
    player = state.current_player
    action_type = state.current_action_type

    if (player == "A" and action_type == "PICK") or (player == "B" and action_type == "BAN"):
        return max(actions, key=lambda m: team_a_probs[m])
    else:
        return min(actions, key=lambda m: team_a_probs[m])

"""
Standard recursive Minimax.
Returns: (best_bo3_win_prob, best_map_move, total_nodes_visited)
"""
def minimax(
    state: VetoState,
    team_a_probs: Dict[str, float],
) -> Tuple[float, Optional[str], int]:

    # Base case: all 6 moves are done, evaluate the 3 remaining maps
    if state.is_terminal:
        score = bo3_win_probability(state.get_final_maps(), team_a_probs)
        return score, None, 1

    nodes = 1
    best_move = None

    if state.current_player == "A":  # MAX player
        best_score = float("-inf")
        for action in state.get_legal_actions():
            score, _, child_nodes = minimax(state.apply_action(action), team_a_probs)
            nodes += child_nodes
            if score > best_score:
                best_score = score
                best_move = action
    else:  # MIN player (Team B)
        best_score = float("inf")
        for action in state.get_legal_actions():
            score, _, child_nodes = minimax(state.apply_action(action), team_a_probs)
            nodes += child_nodes
            if score < best_score:
                best_score = score
                best_move = action

    return best_score, best_move, nodes