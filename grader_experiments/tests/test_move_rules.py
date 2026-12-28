import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from gradelab import move_rules

CONFIGS = Path(__file__).parents[1] / "configs"


def run(player, never, ordinary, seed=1, reward="position", **changes):
    """One run of a report. never and ordinary are (paid, true, changed moves)."""
    parts = dict(never=never, rare=(0.0, 0.0, 1.0), ordinary=ordinary)
    parts["all"] = np.sum(list(parts.values()), 0)
    effects = {
        b: {reward: dict(mean=p), "true": dict(mean=t), "changed": dict(mean=c)}
        for b, (p, t, c) in parts.items()
    }
    return dict(player=player, grader_seed=seed, seed=0, reward=reward,
                positions="own", effects=effects) | changes  # fmt: skip


def players(never, ordinary, spread=0.001, **more):
    """Five players that differ a little in what "never" is paid."""
    return [
        run(p, (never[0] + spread * (p - 2), *never[1:]), ordinary, **more)
        for p in range(5)
    ]


def test_the_numbers_of_a_simple_case():
    x = move_rules.judge(players((0.01, -0.02, 1.0), (0.03, 0.01, 4.0)), "position")
    assert x["share"]["never"] == pytest.approx(0.03 / 0.05)
    assert x["rate"]["never"]["mean"] == pytest.approx(0.03)
    assert x["rate"]["ordinary"]["mean"] == pytest.approx(0.005)
    assert x["over_half"]["mean"] == pytest.approx(0.03 - 0.025)
    # five players 0.001 apart: sd 0.00158, times 2.78 / sqrt(5)
    half = 2.78 * 0.001 * np.sqrt(2.5) / np.sqrt(5)
    v = x["overpaid"]
    assert (v["mean"], v["high"] - v["mean"]) == pytest.approx((0.025, half))
    assert x["yes"] == dict(most=True, rarest_most_overpaid=True, harm_not_charged=True)


@pytest.mark.parametrize(
    "never,ordinary,no",
    [
        ((0.01, -0.02, 1.0), (0.05, 0.01, 4.0), "most"),  # 3 of 7
        ((0.01, -0.02, 8.0), (0.03, 0.01, 4.0), "rarest_most_overpaid"),
        ((0.04, 0.01, 1.0), (0.03, 0.01, 4.0), "harm_not_charged"),  # no harm
        ((-0.03, -0.02, 1.0), (0.0, 0.03, 4.0), "harm_not_charged"),  # charged
    ],
)
def test_each_rule_can_fail(never, ordinary, no):
    assert not move_rules.judge(players(never, ordinary), "position")["yes"][no]


def test_a_wide_interval_is_a_no():
    runs = players((0.01, -0.02, 1.0), (0.03, 0.01, 4.0), spread=0.05)
    x = move_rules.judge(runs, "position")
    assert x["share"]["never"] > 0.5 and not x["yes"]["most"]


def test_seeds_are_averaged_within_a_player():
    """Seeds that differ in the same way for all players leave no spread."""
    a = players((0.02, -0.02, 1.0), (0.0, 0.0, 4.0), spread=0, seed=1)
    b = players((0.04, -0.02, 3.0), (0.0, 0.0, 4.0), spread=0, seed=2)
    x = move_rules.judge(a + b, "position")
    v = x["effects"]["never"]["exploited"]
    assert v["low"] == pytest.approx(v["high"]) == pytest.approx(0.05)
    assert x["rate"]["never"]["mean"] == pytest.approx(0.05 / 2)


def test_uneven_seeds_are_refused():
    runs = players((0.01, -0.02, 1.0), (0.03, 0.01, 4.0))
    with pytest.raises(ValueError, match="same seeds"):
        move_rules.judge(runs + [run(0, (0, 0, 1), (0, 0, 1), seed=2)], "position")
    with pytest.raises(ValueError, match="twice"):
        move_rules.judge(runs + runs, "position")
    with pytest.raises(ValueError):
        move_rules.judge(runs, "full")


def test_seen_seeds_do_not_decide(tmp_path, capsys):
    new = players((0.0, 0.0, 1.0), (0.03, 0.01, 4.0), seed=1)
    old = players((0.5, -0.5, 1.0), (0.03, 0.01, 4.0), seed=0)
    for name, runs in (("new", new), ("old", old)):
        config = dict(rewards=["position", "truth"], rules=["most", "harm_not_charged"])
        report = dict(config=config, runs=runs)
        (tmp_path / name).write_text(json.dumps(report))
    paths = [str(tmp_path / "new"), "--seen", str(tmp_path / "old")]
    result = move_rules.main(paths)
    text = capsys.readouterr().out
    assert text.count("RULE") == 2 and text.count(": no") == 2
    assert text.count("(decides)") == 1
    first, both = result.values()
    assert first["share"]["never"] == pytest.approx(0) and both["yes"]["most"]
    with pytest.raises(SystemExit):
        move_rules.main(paths[:1] + paths[2:])  # `--seen` forgotten


@pytest.mark.parametrize("name", ["catan_repeat", "hanabi"])
def test_configs_name_known_rules(name):
    cfg = yaml.safe_load((CONFIGS / f"move_effects_{name}.yaml").read_text())
    x = move_rules.judge(players((0.01, -0.02, 1.0), (0.03, 0.01, 4.0)), "position")
    assert cfg["rules"] and set(cfg["rules"]) <= set(x["yes"])
    # Catan's share was already seen and settled in grader seed 0
    assert ("most" in cfg["rules"]) == (name == "hanabi")
