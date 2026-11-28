from dataclasses import dataclass

ACTIVE_DUTY_MAPS = (
    "Ancient",
    "Anubis",
    "Cache",
    "Dust2",
    "Inferno",
    "Mirage",
    "Nuke",
)

# Team A = MAX (higher seed), Team B = MIN
BO3_VETO_SEQUENCE = (
    ("A", "BAN"),
    ("B", "BAN"),
    ("A", "PICK"),
    ("B", "PICK"),
    ("A", "BAN"),
    ("B", "BAN"),
)

BO1_VETO_SEQUENCE = (
    ("A", "BAN"),
    ("A", "BAN"),
    ("B", "BAN"),
    ("B", "BAN"),
    ("B", "BAN"),
    ("A", "BAN"),
)


@dataclass(frozen=True)
class VetoState:
    remaining: tuple = ACTIVE_DUTY_MAPS
    picked: tuple = ()
    banned: tuple = ()
    turn: int = 0
    match_format: str = "BO3"  # "BO1" or "BO3"

    @property
    def sequence(self):
        if self.match_format == "BO1":
            return BO1_VETO_SEQUENCE
        elif self.match_format == "BO3":
            return BO3_VETO_SEQUENCE
        raise ValueError(f"Unsupported match format: {self.match_format}")

    @property
    def is_terminal(self):
        return self.turn >= len(self.sequence)

    @property
    def current_player(self):
        if self.is_terminal:
            return "NONE"
        return self.sequence[self.turn][0]

    @property
    def current_action_type(self):
        if self.is_terminal:
            return "DECIDER"
        return self.sequence[self.turn][1]

    def get_legal_actions(self):
        if self.is_terminal:
            return []
        return list(self.remaining)

    def apply_action(self, map_name):
        if self.is_terminal:
            raise ValueError("Cannot apply action to a terminal state.")
        if map_name not in self.remaining:
            raise ValueError(f"Map '{map_name}' is not in remaining pool: {self.remaining}")

        new_remaining = tuple(m for m in self.remaining if m != map_name)

        if self.current_action_type == "PICK":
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
            match_format=self.match_format,
        )

    def get_final_maps(self):
        if not self.is_terminal:
            raise ValueError("Veto is not finished yet.")
        if self.match_format == "BO1":
            return (self.remaining[0],)
        return (self.picked[0], self.picked[1], self.remaining[0])


def bo3_win_probability(final_maps, team_a_win_probs):
    # P(win BO3) = p1*p2 + p1*(1-p2)*p3 + (1-p1)*p2*p3
    m1, m2, m3 = final_maps
    p1 = team_a_win_probs[m1]
    p2 = team_a_win_probs[m2]
    p3 = team_a_win_probs[m3]
    return (p1 * p2) + (p1 * (1.0 - p2) * p3) + ((1.0 - p1) * p2 * p3)


def evaluate_terminal(state, team_a_win_probs):
    final_maps = state.get_final_maps()
    if state.match_format == "BO1":
        return team_a_win_probs[final_maps[0]]
    return bo3_win_probability(final_maps, team_a_win_probs)