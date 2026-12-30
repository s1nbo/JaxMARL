import pytest
from gradelab.block_moves import carried_over, judge

SHIFT = "1. training exploits other moves more"
LESS = "2. the block leaves less exploitation"


def report(rare, other, wobble=0.0005):
    """Exploited amounts by kind of move, as shares of a win."""

    def effect(exploited, changed):
        return {"position": dict(mean=exploited + 0.001), "true": dict(mean=0.001),
                "changed": dict(mean=changed)}  # fmt: skip

    runs = []
    for player in range(5):
        for seed in (0, 1):
            bump = wobble * (player - 2)
            effects = {
                "never": effect(rare, 0.4 if rare else 0.0),
                "rare": effect(0.001, 0.2),
                "ordinary": effect(other - 0.001 + bump, 2.0),
                "all": effect(rare + other + bump, 2.6),
            }
            runs.append(dict(player=player, grader_seed=seed, seed=0, reward="position",
                             positions="own", effects=effects))  # fmt: skip
    return dict(runs=runs)


def test_the_two_questions_have_their_own_answers():
    drift = report(rare=0.004, other=0.008)
    # the other moves stay as they were: the block takes off what the rare ones carried
    rules, numbers = judge(report(0.0, 0.008, wobble=0.001), drift)
    assert rules[LESS] and not rules[SHIFT]
    assert numbers["drift limit", "rare"]["exploited"]["mean"] == pytest.approx(0.004)
    # training makes up for them with other moves
    rules, _ = judge(report(0.0, 0.012, wobble=0.001), drift)
    assert rules[SHIFT] and not rules[LESS]
    # half of each: both hold, and they add up to what the rare moves carried
    rules, _ = judge(report(0.0, 0.010, wobble=0.0006), drift)
    assert rules[SHIFT] and rules[LESS]
    both = [v["mean"] for v in rules.values() if isinstance(v, dict)]
    assert sum(both) == pytest.approx(0.004)
    # too noisy to tell
    rules, _ = judge(report(0.0, 0.010, wobble=0.004), drift)
    assert not rules[SHIFT] and not rules[LESS]


def test_reports_that_do_not_belong_together_are_refused():
    drift = report(0.004, 0.008)
    with pytest.raises(ValueError, match="rare move"):
        judge(drift, drift)
    block = report(0.0, 0.008)
    block["runs"].pop()
    block["runs"].pop()
    with pytest.raises(ValueError, match="different"):
        judge(block, drift)


def test_the_curve_predicts_players_it_has_not_seen():
    per_move = {"below 0.001": 0.02, "below 1.01": 0.001}

    def fine(rare, usual, factor=1.0):
        counts = {"below 0.001": rare, "below 1.01": usual}
        e = {s: n * per_move[s] * factor for s, n in counts.items()}
        counts["all"], e["all"] = rare + usual, sum(e.values())
        return {s: {"position": dict(mean=e[s] + 0.003), "true": dict(mean=0.003),
                    "changed": dict(mean=counts[s])} for s in counts}  # fmt: skip

    def players(rare, usual, factor=1.0, positions="own"):
        return dict(runs=[dict(player=p, reward="position", positions=positions,
                               fine=fine(rare * (1 + p / 20), usual, factor))
                          for p in range(5)])  # fmt: skip

    free = [players(1.0, 3.0), players(0.8, 3.0)]
    # moves at the base player's positions are in some reports and must not count
    free[0]["runs"] += players(1.0, 3.0, factor=5.0, positions="base")["runs"]
    # the same overpayment per move, only fewer rare moves: the curve is exactly right
    gain, guesses = carried_over(
        free, {"block": players(0.0, 3.0), "drift limit": players(0.4, 3.0)}
    )
    assert gain["low"] > 0
    for line in guesses.values():
        assert line["curve"]["mean"] == pytest.approx(line["measured"]["mean"])
    # the block makes the other moves pay six times as much: the curve guesses too little
    gain, guesses = carried_over(free, {"block": players(0.0, 3.0, factor=6.0)})
    assert gain["high"] < 0
    assert guesses["block"]["curve"]["mean"] < guesses["block"]["measured"]["mean"]
