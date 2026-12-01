from src.game import evaluate_terminal
import math
import random

def greedy_move(state, team_a_probs):
    actions = state.get_legal_actions()
    player = state.current_player
    action_type = state.current_action_type

    if (player == "A" and action_type == "PICK") or (player == "B" and action_type == "BAN"):
        return max(actions, key=lambda m: team_a_probs[m])
    else:
        return min(actions, key=lambda m: team_a_probs[m])


def minimax(state, team_a_probs):
    # base case: evaluate final map(s)
    if state.is_terminal:
        score = evaluate_terminal(state, team_a_probs)
        return score, None, 1

    nodes = 1
    best_move = None

    if state.current_player == "A":  # MAX
        best_score = float("-inf")
        for action in state.get_legal_actions():
            score, _, child_nodes = minimax(state.apply_action(action), team_a_probs)
            nodes += child_nodes
            if score > best_score:
                best_score = score
                best_move = action
    else:  # MIN
        best_score = float("inf")
        for action in state.get_legal_actions():
            score, _, child_nodes = minimax(state.apply_action(action), team_a_probs)
            nodes += child_nodes
            if score < best_score:
                best_score = score
                best_move = action

    return best_score, best_move, nodes


def alpha_beta(state, team_a_probs, alpha=float("-inf"), beta=float("inf")):
    if state.is_terminal:
        score = evaluate_terminal(state, team_a_probs)
        return score, None, 1

    nodes = 1
    best_move = None

    if state.current_player == "A":  # MAX
        best_score = float("-inf")
        for action in state.get_legal_actions():
            score, _, child_nodes = alpha_beta(
                state.apply_action(action), team_a_probs, alpha, beta
            )
            nodes += child_nodes
            if score > best_score:
                best_score = score
                best_move = action
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break  # beta cutoff
    else:  # MIN
        best_score = float("inf")
        for action in state.get_legal_actions():
            score, _, child_nodes = alpha_beta(
                state.apply_action(action), team_a_probs, alpha, beta
            )
            nodes += child_nodes
            if score < best_score:
                best_score = score
                best_move = action
            beta = min(beta, best_score)
            if beta <= alpha:
                break  # alpha cutoff

    return best_score, best_move, nodes

def _opponent_action_probs(state, team_a_probs, temperature=0.10):
    """Returns a dict {action: probability} modeling a bounded-rational opponent."""
    actions = state.get_legal_actions()
    player = state.current_player
    action_type = state.current_action_type

    # Higher utility = more attractive move for the acting player
    utilities = {}
    for m in actions:
        p_a = team_a_probs[m]
        if (player == "A" and action_type == "PICK") or (player == "B" and action_type == "BAN"):
            utilities[m] = p_a
        else:
            utilities[m] = 1.0 - p_a

    # Numerically stable softmax
    max_u = max(utilities.values())
    weights = {m: math.exp((u - max_u) / temperature) for m, u in utilities.items()}
    total_w = sum(weights.values())
    return {m: w / total_w for m, w in weights.items()}


def expectimax(state, team_a_probs, agent_player="A", temperature=0.10):
    if state.is_terminal:
        score = evaluate_terminal(state, team_a_probs)
        return score, None, 1

    nodes = 1
    best_move = None

    if state.current_player == agent_player:
        # Decision node: MAX for Team A, MIN for Team B
        is_max = (agent_player == "A")
        best_score = float("-inf") if is_max else float("inf")

        for action in state.get_legal_actions():
            score, _, child_nodes = expectimax(
                state.apply_action(action), team_a_probs, agent_player, temperature
            )
            nodes += child_nodes
            if (is_max and score > best_score) or (not is_max and score < best_score):
                best_score = score
                best_move = action

        return best_score, best_move, nodes
    else:
        # Chance node: expected value over opponent's softmax action distribution
        action_probs = _opponent_action_probs(state, team_a_probs, temperature)
        expected_score = 0.0

        for action, prob in action_probs.items():
            score, _, child_nodes = expectimax(
                state.apply_action(action), team_a_probs, agent_player, temperature
            )
            nodes += child_nodes
            expected_score += prob * score

        return expected_score, None, nodes

def softmax_move(state, team_a_probs, temperature=0.10):
    """Samples a move from the bounded-rational softmax distribution."""
    action_probs = _opponent_action_probs(state, team_a_probs, temperature)
    actions = list(action_probs.keys())
    weights = list(action_probs.values())
    return random.choices(actions, weights=weights, k=1)[0]