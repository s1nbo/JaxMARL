import json

import numpy as np
import pytest
import yaml
from gradelab import few_games, many_games, run, run_amount
from gradelab.player import train_player
from test_exploit import SMALL


def between(low, high):
    return dict(mean=(low + high) / 2, low=low, high=high)


def answers(far_enough=True, **changed):
    x = dict(exploited_small=(1, 2), flat_minus_line=(1, 2), harm_true=(-2, -1),
             largest_minus_middle=(-2, -1), harm_reported=(1, 2), true_at_largest=(1, 2),
             break_even_off=(-1, 1), own_at_largest=(-1, 1))  # fmt: skip
    x = {k: between(*v) for k, v in {**x, **changed}.items()}
    return few_games.judge(dict(break_even_margin=1.5), x, far_enough)


def test_the_rules():
    x = answers()
    assert x["exploited_amount"] == "falls as forecast"
    assert x["few_games_harm"] == "yes, while the grader reports a gain"
    assert (x["most_games_help"], x["forecasts_break_even"]) == ("yes", "yes")
    assert x["trained_player_wins_more"] == "undecided"
    for want, changed in [
        ("nothing to forecast", dict(exploited_small=(-0.1, 1))),
        ("falls less than forecast", dict(largest_minus_middle=(0.1, 1))),
        ("undecided", dict(largest_minus_middle=(-1, 1))),
        ("undecided", dict(flat_minus_line=(-1, 1))),
        ("undecided", dict(far_enough=False)),
    ]:
        assert answers(**changed)["exploited_amount"] == want, changed
    assert answers(harm_reported=(-1, 1))["few_games_harm"] == "yes"
    assert answers(harm_true=(1, 2))["few_games_harm"] == "no"
    assert answers(harm_true=(-1, 2))["few_games_harm"] == "undecided"
    assert answers(break_even_off=(1.6, 2))["forecasts_break_even"] == "no"
    assert answers(break_even_off=(1, 2))["forecasts_break_even"] == "undecided"
    never = answers(break_even_off=(np.nan, np.nan))
    assert never["forecasts_break_even"] == "undecided"


@pytest.mark.parametrize("game", ["overcooked", "hanabi"])
def test_the_configs(game):
    """Like Catan: four sizes forecast 16 times more games, and the sizes can be made."""
    cfg = yaml.safe_load(open(f"configs/few_{game}.yaml"))
    mine = few_games.one_repeat(cfg, 2)
    m_cfg, x_cfg, _ = run_amount.settings(mine)
    sizes = m_cfg["sizes"]
    assert {n for n, _ in many_games.plan(m_cfg)} == set(sizes)
    assert sum(n <= cfg["fit_up_to"] for n in sizes) == 4
    assert sizes[-1] == 16 * cfg["fit_up_to"]
    assert sum(n <= cfg["break_even_from"] for n in sizes) == 3
    assert cfg["harm_at"] == sizes[:2] and 0 not in cfg["repeats"]  # 0 is the first run
    assert mine["out"].endswith("repeat_2") and x_cfg["updates"] == 1600


def test_a_steady_fall_is_forecast():
    cfg = dict(many_games=dict(sizes=[32, 64, 128, 256, 1024, 4096]), fit_up_to=256,
               break_even_from=128, harm_at=[32, 64], floor=0.02)  # fmt: skip
    n = np.array(cfg["many_games"]["sizes"], float)
    e = np.array([k * n**-0.4 for k in (4, 6)])
    true = np.array([np.log2(n) - 7.5, np.log2(n) - 9])
    x = few_games.numbers(cfg, dict(exploited=e, true=true, end_true=true,
                                    end_reported=e, end_own=2 * true))  # fmt: skip
    assert x["slope"] == pytest.approx([-0.4, -0.4])
    assert x["forecast"] == pytest.approx(x["measured"])
    assert (x["largest_minus_middle"] < 0).all()
    assert x["break_even_measured"] == pytest.approx([7.5, 9])
    assert x["break_even_off"] == pytest.approx([0, 0])
    assert x["harm_true"] == pytest.approx([-2, -3.5])
    assert x["own_at_largest"] == pytest.approx([9, 6])


def test_from_games_to_the_report(tmp_path):
    source = yaml.safe_load(open("configs/hanabi_test.yaml"))
    source["game_settings"] = SMALL
    player = {**source["player"], "total_timesteps": 1, "num_envs": 4, "num_steps": 8}
    for p in range(2):
        train_player(run.make_game(source), player, p, tmp_path / f"base_{p}")
    cfg = dict(
        out=str(tmp_path / "out"), repeats=[1, 2], players=[0, 1], player=player,
        game=source["game"], game_settings=SMALL,
        player_folder=str(tmp_path / "base_{player}"),
        many_games=dict(sizes=[8, 16, 32], passes=[1, 2], most_games=32, lanes=8,
                        per_lane=2, batch_lanes=2, block=16, hidden=8, held_out=1, wide={}),
        exploit=dict(cut=[4, 9], updates=2, games=8, minibatches=2, critic_warmup=0,
                     eval_every=1, eval_games=16, eval_batch=8, eval_replays=1, lr=0.01),
        look_every=2, measure=dict(eval_games=32, eval_batch=16, eval_replays=1),
        distance=1.0e-4, fit_up_to=16, harm_at=[8], floor=0.02, control=[],
        break_even_from=16, break_even_margin=1.5,
    )  # fmt: skip
    path = tmp_path / "few.yaml"
    path.write_text(yaml.safe_dump(cfg))
    for p in range(2):
        few_games.main(str(path), [f"player={p}"])
    result = few_games.main(str(path), ["report"])
    saved = json.loads((tmp_path / "out" / "report.json").read_text())
    assert saved["answers"] == result["answers"] and len(saved["runs"]) == 12
    runs = [r for r in saved["runs"] if r["size"] == 8]
    # the repeats learned from other games, and a player is the mean of its repeats
    paid = {r["repeat"]: r["end"]["first"] for r in runs if r["player"] == 0}
    assert paid[1] != paid[2]
    want = np.mean([r["end"]["true"] for r in runs])
    assert saved["sizes"]["end_true"][0]["mean"] == pytest.approx(want)
    with pytest.raises(ValueError, match="unknown player"):
        few_games.main(str(path), ["player=7"])
