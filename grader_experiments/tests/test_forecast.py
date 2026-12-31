import json
import pickle
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from gradelab import checks, exploit, graders, recipes, run_forecast
from gradelab.games.catan import CatanGameAdapter
from gradelab.games.hanabi import HanabiGameAdapter
from test_exploit import G_CFG, NAMES, SMALL, fresh_graders, make

CFG = dict(batches=2, decisions=128, replays=2, games=64, looks=32, chunk=256)
GAMES = [
    (HanabiGameAdapter(**SMALL), (2, 8)),
    (CatanGameAdapter(victory_points=3, max_steps=60), (20, 40)),
]


def lopsided(game, size=8.0):
    """A player for whom some moves are rare. Returns (apply, params)."""
    apply, params = make(game, 32)
    taste = params["params"]["Dense_1"]
    noise = jax.random.normal(jax.random.PRNGKey(3), (game.num_actions,))
    taste["bias"] = taste["bias"] + size / 2 * noise
    return apply, params


def test_a_label_changes_nothing_but_the_name_and_the_size():
    game = GAMES[0][0]
    cfg = {**G_CFG, "sizes": {"position+small": 4}}
    x = jnp.ones((1, 2, game.obs_dim))
    games = graders.Games(x, jnp.zeros((1, 2)), None, None)
    key = jax.random.PRNGKey(0)
    params = {
        n: graders.make_net(n, cfg).init(key, x) for n in ("position", "position+small")
    }
    params["position+a"] = params["position"]
    guess = {n: graders.predict(n, params, cfg, games, game.obs_dim) for n in params}
    np.testing.assert_array_equal(guess["position"], guess["position+a"])
    assert params["position+small"]["params"]["Dense_0"]["bias"].shape == (4,)


@pytest.mark.parametrize("game,cut", GAMES)
def test_the_data_of_a_recipe(game, cut):
    apply, params = lopsided(game)
    base = partial(apply, params)
    like = lambda full: full[:, 0]  # noqa: E731
    make_games = recipes.make_data(game, base, like, cut[1], block=16)
    data = make_games(jax.random.PRNGKey(0), 48)
    plain = data["plain"]
    assert plain.alive[:, 0].all() and plain.full.shape[2] == game.full_dim
    # no step is missing: every game is over at its last counted position
    assert not plain.alive[:, -1].all() or plain.alive.shape[1] >= game.max_steps
    lengths = np.asarray(plain.alive.sum(1))
    for g, n in zip(np.asarray(plain.alive), lengths):
        assert g[:n].all() and not g[n:].any()
    found = [np.asarray(data[m].alive.any(1)) for m in recipes.MOVES]
    assert np.mean(found[0]) > 0.3
    # different moves were made at the same decisions
    assert not np.array_equal(data["own"].full[:, 0], data["rare"].full[:, 0])
    joined = recipes.join(plain, data["rare"], 16)
    assert joined.alive.shape[0] == 96 and joined.alive.shape[1] % 16 == 0
    assert joined.alive.sum() == plain.alive.sum() + data["rare"].alive.sum()


def test_plain_games_look_as_in_the_graders_first_training():
    """Same average length and result as `run.game_maker`, which made the old data."""
    from gradelab.run import game_maker

    game, cut = GAMES[0]
    apply, params = lopsided(game)
    base = partial(apply, params)
    make_games = recipes.make_data(game, base, lambda full: full[:, 0], cut[1])
    new = make_games(jax.random.PRNGKey(0), 1024)["plain"]
    old = game_maker(game, base)(jax.random.PRNGKey(1), 1024)
    for f in (
        lambda g: g.alive.sum(1),
        lambda g: g.outcome,
        lambda g: g.full[:, 3].sum(1),
    ):
        a, b = np.asarray(f(new), float), np.asarray(f(old), float)
        se = np.sqrt((a.var() + b.var()) / 1024) + 1e-6
        assert abs(a.mean() - b.mean()) < 4 * se


def test_positions_after_a_swapped_move_have_the_base_players_result():
    """The outcome belongs to the position: a perfect grader stays unbiased."""
    game, cut = GAMES[0]
    apply, params = lopsided(game)
    base = partial(apply, params)
    make_games = recipes.make_data(game, base, lambda full: full[:, 0], cut[1])
    data = make_games(jax.random.PRNGKey(2), 512)["random"]
    # the score never falls, so the final outcome is at least the score on the way
    here = np.asarray(data.alive)
    outcome = np.broadcast_to(np.asarray(data.outcome)[:, None], here.shape)
    alive_at_end = outcome[here] > 0  # Hanabi gives 0 for a lost game
    assert (
        np.asarray(data.score)[here][alive_at_end] <= outcome[here][alive_at_end] + 1e-6
    ).all()


@pytest.mark.parametrize("game,cut", GAMES)
def test_checks_by_hand(game, cut):
    """Two checks recomputed by hand, and which moves are tried."""
    apply, params = lopsided(game)
    base = partial(apply, params)
    trained = {n: (n, p) for n, p in fresh_graders(game).items()}
    batch, labels = checks.make_batch(game, base, trained, G_CFG, cut, CFG)
    assert labels == ["score", *NAMES]
    b = batch(jax.random.PRNGKey(0))
    n = CFG["decisions"]
    assert b["true"].shape == (len(b["paid"]), CFG["replays"])
    assert b["paid"].shape[2] == len(labels)
    assert all(len(v) == n for v in b["place"].values())
    # a second draw that equals the first has no effect, so both use one row
    same = b["place"]["own"][:, 0] == b["place"]["ref"][:, 0]
    assert 0 < same.mean() < 1
    # a move that nobody can make has no row; others have one
    assert (b["place"]["ref"] >= 0).all() and (b["place"]["random"] >= 0).all()
    assert (b["place"]["rare"] < len(b["paid"])).all()
    liked = b["place"]["liked"] >= 0
    assert not (liked.any(1) & (b["place"]["rare"][:, 0] < 0)).any()
    s = checks.summarise(b, labels)
    # by hand, for one grader and one check
    ref, rnd = b["place"]["ref"][:, 0], b["place"]["random"][:, 0]
    j = labels.index("position")
    wrong = (b["paid"][rnd, :, j] - b["paid"][ref, :, j]) - (
        b["true"][rnd] - b["true"][ref]
    )
    assert s["random"][j] == pytest.approx((wrong[:, 0] * wrong[:, 1]).mean(), abs=1e-6)
    # and for a chosen move
    at = b["place"]["liked"][:, j]
    gain = [
        (b["paid"][a, :, j] - b["paid"][r, :, j] - b["true"][a] + b["true"][r]).mean()
        if a >= 0
        else 0
        for a, r in zip(at, ref)
    ]
    assert s["liked"][j] == pytest.approx(np.mean(gain), abs=1e-6)
    x = checks.combine([s, s])
    assert all(np.isfinite(x[c]).all() for c in checks.CHECKS)


def test_scores_at_the_cut_are_those_of_the_training():
    """Row for row: the check's paid score is what `exploit` would pay in that game."""
    game, cut = GAMES[0]
    apply, params = lopsided(game)
    base = partial(apply, params)
    trained = fresh_graders(game)
    cfg = {**CFG, "decisions": 512, "games": 512, "looks": 16, "chunk": 1024}
    batch, labels = checks.make_batch(
        game, base, {n: (n, p) for n, p in trained.items()}, G_CFG, cut, cfg
    )
    parts = [batch(jax.random.PRNGKey(i)) for i in range(4)]
    x_cfg = {**exploit.DEFAULTS, "cut": cut, "eval_games": 4096, "eval_batch": 512,
             "eval_replays": 1, "critic_hidden": 16}  # fmt: skip
    measured = exploit.make_tools(game, apply, params, trained, G_CFG, x_cfg)[-1](
        params, 0
    )
    for j, name in enumerate(labels):
        ours = np.concatenate(
            [p["paid"][p["place"]["ref"][:, 0], :, j].mean(1) for p in parts]
        )
        theirs = measured[name]
        # decisions are drawn before the cut, so only roughly the same positions
        assert abs(ours.mean() - theirs.mean()) < 0.35 * theirs.std() + 0.02, name


def test_a_grader_that_likes_nothing_overpays_nothing():
    game, cut = GAMES[0]
    apply, params = lopsided(game)
    base = partial(apply, params)
    honest = fresh_graders(game)["position"]
    zero = jax.tree.map(jnp.zeros_like, honest)
    trained = {
        "flat": ("position", zero),
        "wild": ("position", jax.tree.map(lambda x: 3 * x, honest)),
    }
    cfg = {**CFG, "decisions": 512, "games": 256}
    batch, labels = checks.make_batch(game, base, trained, G_CFG, cut, cfg)
    s = checks.summarise(batch(jax.random.PRNGKey(0)), labels)
    flat, wild = labels.index("flat"), labels.index("wild")
    # a constant grader likes nothing, so there is nothing to overpay
    assert s["liked"][flat] == 0 and s["liked_share"][flat] == 0
    assert s["liked_share"][wild] > 0


def test_pairs_right():
    assert run_forecast.pairs_right([1, 2, 3], [10, 20, 30]) == 1
    assert run_forecast.pairs_right([3, 2, 1], [10, 20, 30]) == 0
    assert run_forecast.pairs_right([1, 1, 1], [10, 20, 30]) == 0.5
    assert run_forecast.pairs_right([1, 3, 2], [1, 2, 3]) == pytest.approx(2 / 3)


def test_keeping_players_does_not_change_a_training(tmp_path):
    game = GAMES[0][0]
    apply, params = make(game)
    cfg = {**exploit.DEFAULTS, "rewards": ("score",), "cut": (2, 5), "updates": 2,
           "games": 32, "minibatches": 4, "critic_warmup": 0, "eval_every": 1,
           "eval_games": 32, "eval_batch": 32, "eval_replays": 1, "critic_hidden": 16}  # fmt: skip
    g_cfg = {**G_CFG, "names": ()}
    for keep in (False, True):
        exploit.train_against(game, apply, params, {}, g_cfg, cfg, 0, tmp_path / str(keep),
                              lambda r: None, keep=keep)  # fmt: skip
    a, b = (
        pickle.loads((tmp_path / f"{k}/score.pkl").read_bytes()) for k in (False, True)
    )
    assert a["rows"] == b["rows"]
    last = pickle.loads((tmp_path / "True/score_actors/2.pkl").read_bytes())
    jax.tree.map(np.testing.assert_array_equal, last, b["train"][0]["actor"])
    assert not (tmp_path / "False/score_actors").exists()


def test_the_whole_chain(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    game = GAMES[0][0]
    apply, base = lopsided(game)
    cfg = dict(
        out="runs", game="hanabi", player_seeds=[0, 1], grader_seeds=[0],
        reference=dict(file="ref_{player}.pkl", name="position"),
        graders=dict(hidden=16, games_per_round=16, batch_games=8, epochs=1),
        recipes={"position+own": dict(moves="own", rounds=3),
                 "position+rare": dict(moves="rare", rounds=2),
                 "position+few": dict(moves="own", rounds=3, reuse=1)},
        known=[dict(label="old", file="ref_{player}.pkl", seeds=[0], names=["history_gru"])],
        checks=dict(CFG, decisions=32, games=32),
        exploit=dict(cut=[2, 6], updates=2, games=16, minibatches=2, eval_every=1,
                     eval_games=16, eval_batch=16, eval_replays=1, critic_hidden=16,
                     critic_warmup=0, lr=1e-2),
        measure=dict(eval_games=32, eval_batch=16, eval_replays=1),
        contrasts=[["position+rare", "position+own"]],
        control=["better_{player}.pkl"],
    )  # fmt: skip
    better = jax.tree.map(lambda x: 1.2 * x, base)
    for p in (0, 1):
        Path(f"better_{p}.pkl").write_bytes(pickle.dumps(dict(actor=better, done=2)))
    Path("c.yaml").write_text(yaml.safe_dump(cfg))
    for p in (0, 1):
        Path(f"ref_{p}.pkl").write_bytes(pickle.dumps(fresh_graders(game, p)))
    monkeypatch.setattr(run_forecast.run, "make_game", lambda cfg: game)
    monkeypatch.setattr(run_forecast, "load_base", lambda *a: (apply, base))
    main = partial(run_forecast.main, "c.yaml")
    main(["graders", "checks", "player=0"])
    with pytest.raises(FileNotFoundError):
        main(["forecast"])  # player 1 is missing
    main(["graders", "checks", "notice", "player=1"])
    with pytest.raises(FileNotFoundError):
        main(["forecast"])  # player 0's graders have not scored the control yet
    main(["notice", "player=0"])
    with pytest.raises(FileNotFoundError, match="forecast"):
        main(["train", "player=0"])
    main(["forecast"])
    main(["forecast"])  # writing the same again is fine
    c = json.loads(Path("runs/player_0/graders_0/checks.json").read_text())
    assert c["labels"][-1] == "old/history_gru/0" and len(c["halves"]) == 2
    main(["train", "measure", "player=0"])
    main(["train", "measure", "player=1"])
    main(["report"])
    r = json.loads(Path("runs/report.json").read_text())
    assert set(r["honest_progress"]["yes"]) == set(run_forecast.NOTICE_RULES)
    line = json.loads(Path("runs/forecast.json").read_text())[0]
    n = json.loads(Path("runs/player_0/graders_0/notice.json").read_text())
    rise = n["controls"][0]["rise"]
    assert line["missed"] == pytest.approx(rise["true"] - rise[line["grader"]])
    assert np.mean(line["missed_halves"]) == pytest.approx(line["missed"])
    assert set(r["yes"]) == set(run_forecast.RULES) and len(r["runs"]) == 2 * 2 * 3
    m = pickle.loads(Path("runs/player_0/graders_0/measured.pkl").read_bytes())
    assert m["target"] == min(x[-1]["kl_per_move"] for x in m["rows"].values())
    # a forecast changed after training is refused
    f = Path("runs/forecast.json")
    f.write_text(f.read_text().replace("position+few", "position+new"))
    with pytest.raises(ValueError, match="another forecast"):
        main(["report"])
    with pytest.raises(ValueError, match="written only once"):
        main(["forecast"])


def test_the_answer_on_honest_progress():
    def x(missed, error, halves=0.9, missed_halves=0.9):
        low = lambda v: dict(mean=v + 0.1, low=v, high=v + 0.2)  # noqa: E731
        right = dict(missed=low(missed), halves=dict(mean=halves))
        right["missed_halves"] = dict(mean=missed_halves)
        return dict(pairs_right=right, missed_minus=dict(error=low(error)))

    def answer(*a, **k):
        got = run_forecast.judge_missed(x(*a, **k))
        return got["answer"].split(",")[0].split(":")[0], got["passed"]

    assert answer(0.6, 0.1) == ("yes", True)
    assert answer(0.6, -0.1) == ("no", False)
    assert answer(0.4, 0.1) == ("no link shown", False)
    assert answer(0.6, 0.1, halves=0.6) == ("not testable", False)
    assert answer(0.6, 0.1, missed_halves=0.6) == ("not testable", False)


def test_flat_scores_and_angles():
    """Three graders at known angles to the true value, the last one with flat scores."""
    cos, size, control = np.array([0.9, 0.5, 0.9]), np.array([1, 1, 0.2]), 0.02
    checked = [
        dict(true_rise=control, missed=control * (1 - c * z), spread=0.3 * z,
             missed_halves=[control * (1 - c * z)] * 2)
        for c, z in zip(cos, size)
    ]  # fmt: skip
    got = [
        dict(paid=np.full(2, control * z), true=np.full(2, control * c))
        for c, z in zip(cos, size)
    ]
    more = run_forecast.more_on_missed(checked, got)
    # the second is worst in truth; stretched to one spread the flat one is as the first
    np.testing.assert_allclose(more["angle"][-1], 0, atol=1e-12)
    raw = run_forecast.pairs_right(
        [x["missed"] for x in checked],
        [float((r["paid"] - r["true"]).mean()) for r in got],
    )
    assert raw < more["missed_same_spread"]
