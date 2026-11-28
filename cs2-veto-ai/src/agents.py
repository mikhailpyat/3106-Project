from src.game import evaluate_terminal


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