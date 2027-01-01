import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import yaml
from flax import serialization
from gradelab import exploit, many_games, run, run_dials

CFG = yaml.safe_load(open("configs/dials_catan.yaml"))
SIZES = CFG["many_games"]["sizes"]
OLD = json.loads(Path(CFG["reference"]).read_text())["runs"]


def version(games=0.0, fooled=0.0, gain=2.0, spread=0.3, players=5):
    """A version that needs 2**games times the games of the real one."""
    off = spread * np.linspace(-1, 1, players)
    x = np.log2(SIZES)
    return dict(
        players=list(range(players)),
        true=[((x - 17.8 - games - o) / 100).tolist() for o in off],
        fooled=[(2.0 ** (fooled + o / 3 - 0.42 * (x - 12)) * 0.095).tolist() for o in off],
        gain=[(gain + o) / 100 for o in off],
        noise=[0.12] * players,
        steps=[200.0] * players,
    )  # fmt: skip


def study(**changed):
    data = {k: version() for k in CFG["versions"]}
    return {**data, **{k: version(**v) for k, v in changed.items()}}


def test_the_config_says_what_the_rules_need():
    assert list(CFG["versions"]) == [
        "double_dice", "ten", "short", "long", "known_dice", "open_cards",
        "three_players"]  # fmt: skip
    script = Path("hpc/submit_dials.sh").read_text()
    assert f"versions=({' '.join(CFG['versions'])})" in script
    assert [v.get("starts_at_once", False) for v in CFG["versions"].values()] == [
        True, *[False] * 6]  # fmt: skip
    assert CFG["rule"]["comparisons"] == len(CFG["versions"])  # the others, and length
    amount = yaml.safe_load(open("configs/amount_catan.yaml"))
    for name in CFG["versions"]:
        c = run_dials.version_cfg(CFG, name)
        m_cfg, x_cfg, g_cfg = run_dials.settings(c)
        assert {n for n, _ in many_games.plan(m_cfg)} == set(SIZES)
        # measured as the real game was
        same = {k: v for k, v in amount["exploit"].items() if k != "cut"}
        assert same.items() <= x_cfg.items()
        for k in ("sizes", "passes", "most_games", "per_lane", "batch_lanes", "hidden"):
            assert m_cfg[k] == amount["many_games"][k]
        game = run.make_game(c)  # one rule differs, and the cut-off
        usual = run.make_game(amount).env.config()
        other = {k for k, v in game.env.config().items() if v != usual[k]}
        assert len(other - {"max_steps"}) == (name != "ten"), name
        assert len(g_cfg["names"]) == (0 if name == "ten" else 6)
    seeds = {run_dials.seed_of(run_dials.version_cfg(CFG, v), p, u)
             for v in CFG["versions"] for p in range(5)
             for u in ("facts", "train", "measure", "luck")}  # fmt: skip
    assert len(seeds) == 7 * 5 * 4


def test_the_real_game_is_read_as_before():
    needed = [[run_dials.games_needed(SIZES, t)[0] for t in r["true"]] for r in OLD]
    assert np.mean(needed[1]) == pytest.approx(17.9659, abs=1e-3)  # its own report
    assert np.mean(needed) == pytest.approx(17.798, abs=1e-3)


def test_games_needed_outside_the_sizes_is_only_a_bound():
    assert run_dials.games_needed(SIZES, [-3, -2, -1, 1, 2, 3]) == (17.0, False)
    assert run_dials.games_needed(SIZES, [1, 2, 3, 4, 5, 6]) == (12.0, True)
    assert run_dials.games_needed(SIZES, [-6, -5, -4, -3, -2, -1]) == (22.0, True)


def test_the_answers():
    answers, found, _ = run_dials.judge(CFG, study())
    assert answers["short"] == answers["long"] == "about the same"
    assert answers["decides most"] == "no single one"
    assert answers["longer games need"] == "undecided"
    assert found["long"]["fooled"] == "about the same"

    answers, found, _ = run_dials.judge(
        CFG, study(long=dict(games=3.0, fooled=1.0), short=dict(games=-3.0),
                   open_cards=dict(games=1.0)))  # fmt: skip
    assert (answers["long"], answers["short"]) == ("more", "fewer")
    assert answers["longer games need"] == "more"
    assert answers["open_cards"] == "undecided"  # within reach of both
    assert found["long"]["fooled"] == "more"
    assert answers["decides most"] == "no single one"  # both as far from the real game

    far = run_dials.judge(CFG, study(known_dice=dict(games=-4.0)))[0]
    assert far["decides most"] == "known_dice"


def test_the_forecast():
    """Written from the small sizes alone, and judged as in the repeat of the real game."""
    c = run_dials.version_cfg(CFG, "double_dice")
    amounts = 0.095 * (np.array(SIZES) / 4096.0) ** -0.4

    def saved(fooled, sizes):
        rise = lambda n, x: {"true": 0.01, run_dials.label("a", n): 0.01 + x}  # noqa: E731
        return {
            run_dials.label("a", n): dict(
                near=[40, 80],
                players={u: dict(kl_per_move=k, rise=rise(n, x))
                         for u, k in ((40, 0.2), (80, 0.3))},
            )
            for n, x in zip(sizes, fooled)
        }  # fmt: skip

    said = run_dials.foresee(c, saved(amounts, SIZES[:4]))
    assert said["forecast"] == pytest.approx(amounts[-1])
    assert said["without_progress"] == pytest.approx(amounts[3])

    def answer(last, reached=5, players=5):
        rows = [[*amounts[:5], last + e] for e in np.linspace(-1e-4, 1e-4, players)]
        d = dict(players=list(range(players)), fooled=rows, forecast=[said] * players,
                 reached=[i < reached for i in range(players)])  # fmt: skip
        return run_dials.forecast_holds(CFG, d)[0]

    assert answer(amounts[-1]) == answer(amounts[-1], reached=4) == "yes"
    assert answer(amounts[-1], reached=3) == "undecided"
    assert answer(amounts[3]) == answer(amounts[-1] - 0.02) == "no"
    assert answer(amounts[-1], players=3) == "could not test"


def test_what_could_not_be_tested():
    few = run_dials.judge(CFG, study(long=dict(players=3)))[0]
    assert few["long"] == few["longer games need"] == "could not test"
    flat = run_dials.judge(CFG, study(short=dict(gain=0.1)))[0]
    assert flat["short"] == "could not test"
    # one player that is only a bound: never "about the same"
    data = study()
    data["short"]["true"][0] = [0.01] * 6
    data["short"]["true"][1] = [0.01] * 6
    assert run_dials.judge(CFG, data)[0]["short"] != "about the same"


def test_luck_over_gain():
    steps = dict(short=-3, long=3, known_dice=-2, double_dice=2, open_cards=-1,
                 three_players=1)  # fmt: skip
    data = study(**{k: dict(games=v) for k, v in steps.items()})
    for k, v in steps.items():
        data[k]["noise"] = [0.12 * 1.2**v] * 5
    assert run_dials.judge(CFG, data)[0]["luck over gain orders them"] == "yes"
    for k, v in steps.items():
        data[k]["noise"] = [0.12 * 1.2**-v] * 5
    assert run_dials.judge(CFG, data)[0]["luck over gain orders them"] == "not shown"


def test_welch_and_ranks():
    for level, df, t in ((0.95, 4, 2.7764), (0.99, 8, 3.3554), (0.95, 2.5, 3.5747)):
        assert run_dials.t_quantile(level, df) == pytest.approx(t, abs=2e-3)
    a, b = [1.0, 2, 3, 4, 5], [2.0, 2.5, 3, 3.5, 4]
    d = run_dials.welch(a, b, 0.95)
    assert d["mean"] == 0 and d["high"] == pytest.approx(1.9439, abs=5e-3)
    assert run_dials.rank_test([1, 2, 3, 4], [1, 2, 3, 4]) == (
        1.0,
        pytest.approx(1 / 24),
    )


def test_a_weak_player_is_not_used():
    c = run_dials.version_cfg(CFG, "three_players")
    fine = dict(against_rules=0.27, cut_off=0.0)
    assert run_dials.good_enough(c, fine)
    assert not run_dials.good_enough(c, {**fine, "against_rules": 0.26})
    assert not run_dials.good_enough(c, {**fine, "cut_off": 0.02})


@pytest.mark.parametrize("stop_at, updates", [(0.0005, 2), (None, 4)])
def test_training_stops_at_the_distance_and_can_go_on(tmp_path, stop_at, updates):
    import jax
    import jax.numpy as jnp
    from gradelab.games.hanabi import HanabiGameAdapter
    from gradelab.player import ActorCritic
    from test_exploit import SMALL

    game = HanabiGameAdapter(**SMALL)
    net = ActorCritic(game.num_actions, 8)
    params = net.init(jax.random.PRNGKey(0), jnp.zeros(game.obs_dim))
    cfg = {**exploit.DEFAULTS, "rewards": ["score"], "cut": (3, 6), "updates": 4,
           "games": 32, "minibatches": 2, "eval_every": 2, "eval_games": 32,
           "eval_batch": 32, "eval_replays": 2, "critic_warmup": 0, "lr": 1e-2,
           "critic_hidden": 8}  # fmt: skip

    def go(stop):
        exploit.train_against(
            game, lambda p, o: net.apply(p, o)[0], params, {}, {"names": []}, cfg, 0,
            tmp_path, lambda r: None, stop_at=stop)  # fmt: skip
        return pickle.loads((tmp_path / "score.pkl").read_bytes())

    saved = go(stop_at)
    assert saved["done"] == updates
    if stop_at:
        assert (
            saved["rows"][-1]["kl_per_move"]
            >= stop_at
            > saved["rows"][0]["kl_per_move"]
        )
        assert go(None)["done"] == 4


def test_players_train_the_same_without_distrax(tmp_path, monkeypatch):
    """The cluster's environment has no distrax. The real game's players were made with it."""
    import importlib.util

    pytest.importorskip("distrax")
    from gradelab import train_catan_players as T

    cfg = yaml.safe_load(open("configs/dials_test.yaml"))
    find, saved = importlib.util.find_spec, []
    for missing in (None, "distrax"):
        folder = tmp_path / str(missing)
        c = {**cfg, "player_from": str(folder)}
        with monkeypatch.context() as m:
            m.setattr(importlib.util, "find_spec",
                      lambda name, *a: None if name == missing else find(name, *a))  # fmt: skip
            script = T.load_script()
        ours = script.distrax.__dict__.get("Categorical") is T.Categorical
        assert ours == (missing is not None)
        script.train(T.settings(c, 0))
        raw = (folder / "checkpoint.msgpack").read_bytes()
        saved.append(serialization.msgpack_restore(raw)["1"]["params"])
    import jax

    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-5), *saved)
    print(jax.tree.map(lambda a, b: float(abs(a - b).max()), *saved))
