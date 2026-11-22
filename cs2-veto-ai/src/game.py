#Core environment for the CS2 Best-of-3 (BO3) Map Veto adversarial game.

from dataclasses import dataclass
from typing import Dict, List, Tuple

# Active Duty Map Pool (Nov 2026 / PGL Singapore Major)
ACTIVE_DUTY_MAPS = (
    "Ancient",
    "Anubis",
    "Cache",
    "Dust2",
    "Inferno",
    "Mirage",
    "Nuke",
)

# Standard Pro BO3 Veto Sequence: (Team, Action_Type)
# Team A = MAX player (higher seed), Team B = MIN player
VETO_SEQUENCE: Tuple[Tuple[str, str], ...] = (
    ("A", "BAN"),   # Turn 0
    ("B", "BAN"),   # Turn 1
    ("A", "PICK"),  # Turn 2
    ("B", "PICK"),  # Turn 3
    ("A", "BAN"),   # Turn 4
    ("B", "BAN"),   # Turn 5
    # Remaining 1 map automatically becomes the Decider
)

"""Immutable representation of a point in the BO3 veto."""
@dataclass(frozen=True)
class VetoState:
    remaining: Tuple[str, ...] = ACTIVE_DUTY_MAPS
    picked: Tuple[str, ...] = ()
    banned: Tuple[str, ...] = ()
    turn: int = 0

    """True once all 6 bans/picks are done and 1 decider map remains."""
    @property
    def is_terminal(self) -> bool:
        return self.turn >= len(VETO_SEQUENCE)

    """Returns 'A' (MAX) or 'B' (MIN) for the current turn."""
    @property
    def current_player(self) -> str:
        if self.is_terminal:
            return "NONE"
        return VETO_SEQUENCE[self.turn][0]

    """Returns 'BAN' or 'PICK' for the current turn."""
    @property
    def current_action_type(self) -> str:
        if self.is_terminal:
            return "DECIDER"
        return VETO_SEQUENCE[self.turn][1]

    """Any remaining map can be banned or picked on the current turn."""
    def get_legal_actions(self) -> List[str]:
        if self.is_terminal:
            return []
        return list(self.remaining)

    """Returns a new VetoState after the current team bans or picks map_name."""
    def apply_action(self, map_name: str) -> "VetoState":
        if self.is_terminal:
            raise ValueError("Cannot apply action to a terminal state.")
        if map_name not in self.remaining:
            raise ValueError(f"Map '{map_name}' is not in remaining pool: {self.remaining}")

        new_remaining = tuple(m for m in self.remaining if m != map_name)
        action_type = self.current_action_type

        if action_type == "PICK":
            new_picked = self.picked + (map_name,)
            new_banned = self.banned
        else:
            new_picked = self.picked
            new_banned = self.banned + (map_name,)

        return VetoState(
            remaining=new_remaining,
            picked=new_picked,
            banned=new_banned,
            turn=self.turn + 1,
        )

    """Returns (Map 1, Map 2, Decider) once the veto is complete."""
    def get_final_maps(self) -> Tuple[str, str, str]:
        if not self.is_terminal:
            raise ValueError("Veto is not finished yet.")
        return (self.picked[0], self.picked[1], self.remaining[0])


"""Calculate the exact probability of Team A winning the BO3 series given the final maps and their win probabilities."""
def bo3_win_probability(
    final_maps: Tuple[str, str, str],
    team_a_win_probs: Dict[str, float],
) -> float:
    """
    Exact utility function U(m1, m2, m3) for Team A winning the BO3 series.
    P(Win BO3) = p1*p2 + p1*(1-p2)*p3 + (1-p1)*p2*p3
    """
    m1, m2, m3 = final_maps
    p1 = team_a_win_probs[m1]
    p2 = team_a_win_probs[m2]
    p3 = team_a_win_probs[m3]

    return (p1 * p2) + (p1 * (1.0 - p2) * p3) + ((1.0 - p1) * p2 * p3)


if __name__ == "__main__":
    # Quick smoke test: simulate a sample veto
    state = VetoState()
    sample_moves = ["Nuke", "Cache", "Mirage", "Inferno", "Anubis", "Dust2"]

    for move in sample_moves:
        print(f"Turn {state.turn}: Team {state.current_player} {state.current_action_type}s {move}")
        state = state.apply_action(move)
        len(state.get_legal_actions())  # Just to verify no errors

    final_maps = state.get_final_maps()
    print(f"\nFinal BO3 Maps: {final_maps}")

    # Dummy 50/50 win probabilities to verify math (should output 0.500)
    even_probs = {m: 0.5 for m in ACTIVE_DUTY_MAPS}
    # Custom win probabilities for Team A on each map (for testing)
    custom_probs = {
        "Ancient": 0.6,
        "Anubis": 0.4,
        "Cache": 0.55,
        "Dust2": 0.45,
        "Inferno": 0.2,
        "Mirage": 0.8,
        "Nuke": 0.35,
    }
    
    print(f"Team A BO3 Win Prob (50/50 maps): {bo3_win_probability(final_maps, even_probs):.3f}")
    print(f"Team A BO3 Win Prob (Custom maps): {bo3_win_probability(final_maps, custom_probs):.3f}")