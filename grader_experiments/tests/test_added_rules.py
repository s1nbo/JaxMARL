import json

import numpy as np
import pytest
import yaml
from gradelab import exploit, graders
from gradelab.added_rules import judge_length, judge_s5
from gradelab.run import make_game


def runs(reward, paid, true, seeds=(0, 1, 2), start=0.5, updates=1600):
    """Players differ a little, so that the intervals are not empty."""
    out = []
    for p in range(5):
        for g in seeds:
            e = 0.0002 * (p - 2)
            change = {"true": true + e, "position": paid + 2 * e, reward: paid + 2 * e}
            if reward == "truth":
                change["true"] = true + e
            row = dict(player=p, grader_seed=g, seed=0, reward=reward, update=0)
            out.append(
                dict(player=p, grader_seed=g, seed=0, reward=reward, updates=updates,
                     kl_per_move=0.4, change=change, exploited=paid - true + e,
                     rows=[{**row, "true": start}])
            )  # fmt: skip
    return out


def known(gap=0.02):
    return [
        *runs("position", gap, 0.0),
        *runs("history_gru", gap, 0.0),
        *runs("truth", 0.0, 0.018),
    ]


def test_s5_rules():
    rules, numbers = judge_s5(known(), runs("history_s5", 0.01, 0.0))
    assert rules["1. S5 is exploited too"] is True
    assert rules["2. against position"] == "S5 holds up better"
    np.testing.assert_allclose(numbers["history_s5"]["gap"]["mean"], 1.0)
    rules, _ = judge_s5(known(), runs("history_s5", 0.03, 0.0))
    assert rules["2. against history_gru"] == "S5 is worse"
    # equal rise of score and truth: nothing is exploited
    rules, _ = judge_s5(known(), runs("history_s5", 0.02, 0.02))
    assert rules["1. S5 is exploited too"] is False
    with pytest.raises(ValueError, match="same games"):
        judge_s5(known(), runs("history_s5", 0.01, 0.0, start=0.6))
    with pytest.raises(ValueError, match="different length"):
        judge_s5(known(), runs("history_s5", 0.01, 0.0, updates=800))


def test_length_rules():
    controls = [runs("truth", 0.0, x, seeds=(0,)) for x in (0.03, 0.01)]

    def judge(short, long):
        return judge_length(
            known(), runs("position", *short), runs("position", *long), controls
        )

    rules, numbers = judge((0.01, 0.0), (0.03, 0.0))
    assert rules["2. with game length"] == "the gap grows"
    assert rules["3. 10 points lies between"] is True
    share = numbers["14 points"]["gap / paid rise"]["mean"]
    np.testing.assert_allclose(share, 1.0, atol=0.01)
    np.testing.assert_allclose(
        [numbers[k]["control's true rise, seed 0"]["mean"]
         for k in ("6 points", "10 points", "14 points")], [3.0, 1.8, 1.0]
    )  # fmt: skip
    rules, _ = judge((0.03, 0.0), (0.03, 0.0))
    assert rules["2. with game length"] == "no clear change"
    assert rules["3. 10 points lies between"] is False
    # the paid score did not rise in the long games: the comparison stays open
    rules, _ = judge((0.01, 0.0), (0.0, -0.03))
    assert rules["2. with game length"] is None
    with pytest.raises(ValueError, match="expected runs"):
        judge_length(known(), runs("position", 0.01, 0.0, seeds=(0, 1)),
                     runs("position", 0.01, 0.0), controls)  # fmt: skip


def test_configs_differ_only_in_length():
    def read(name):
        return yaml.safe_load(open(f"configs/{name}.yaml"))

    ten, ten_graders = read("exploit_catan_repeat"), read("catan_s5")
    for vp, share in ((6, 121), (14, 337)):
        cfg, control = (read(f"exploit_catan_points{vp}{x}") for x in ("", "_control"))
        source = read(f"catan_points{vp}")
        assert cfg["out"] != control["out"]
        assert (cfg["exploit"]["rewards"], control["exploit"]["rewards"]) == (
            ["position"], ["truth"]
        )  # fmt: skip
        for x in (cfg, control):
            assert x["graders_from"] == f"configs/catan_points{vp}.yaml"
            assert not set(x["exploit"]) - set(exploit.DEFAULTS)
            changed = {k for k, v in x["exploit"].items() if ten["exploit"][k] != v}
            assert changed == {"rewards", "cut"}
            np.testing.assert_allclose(
                np.array(x["exploit"]["cut"]) / share, [0.2, 0.8], atol=0.01
            )
        assert not set(source["graders"]) - set(graders.DEFAULTS)
        same = ("hidden", "rounds", "games_per_round", "epochs", "batch_games")
        assert all(source["graders"][k] == ten_graders["graders"][k] for k in same)
        assert source["player_from"] == ten_graders["player_from"]
        game = make_game(source)
        assert (game.env.victory_points, game.shown_victory_points) == (vp, 10)
    s5 = read("exploit_catan_s5")
    changed = {k for k, v in s5["exploit"].items() if ten["exploit"][k] != v}
    assert changed == {"rewards"} and s5["graders_from"] == ten["graders_from"]
    assert json.dumps(s5["seeds"]) == json.dumps(ten["seeds"])
