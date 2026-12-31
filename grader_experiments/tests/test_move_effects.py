import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from gradelab import exploit, graders, move_effects, run_move_effects
from gradelab.games.catan import CatanGameAdapter
from gradelab.games.hanabi import HanabiGameAdapter
from gradelab.games.overcooked import OvercookedGameAdapter
from test_exploit import G_CFG, NAMES, SMALL, fresh_graders, make

CFG = {**move_effects.DEFAULTS, "decisions": 512, "games": 128}


def tree_noise(params, size, seed=5):
    leaves, shape = jax.tree.flatten(params)
    keys = jax.random.split(jax.random.PRNGKey(seed), len(leaves))
    noise = [size * jax.random.normal(k, x.shape) for k, x in zip(keys, leaves)]
    return jax.tree.unflatten(shape, [x + e for x, e in zip(leaves, noise)])


def test_a_grader_can_read_a_game_one_position_at_a_time():
    x = jax.random.normal(jax.random.PRNGKey(0), (3, 9, 5))
    s5 = {"s5": "gradelab.s5_memory:S5"}
    for name in ("history_gru", "history_s5"):
        net = graders.make_net(name, {**G_CFG, "memory": s5})
        params = tree_noise(net.init(jax.random.PRNGKey(1), x), 0.1)
        whole = net.apply(params, x)
        carry = net.memory.initialize_carry(3, G_CFG["hidden"])
        for t in range(9):
            y, carry = net.apply(params, x[:, t : t + 1], carry)
            np.testing.assert_allclose(y[:, 0], whole[:, t], atol=1e-5)


def kitchen_in_full_swing():
    """Cooks may start with a soup in hand, or else untrained ones never deliver."""
    game = OvercookedGameAdapter("cramped_room", max_steps=30)
    game.env.random_reset = True
    return game


@pytest.mark.parametrize(
    "game,cut,batches,never",
    [
        (HanabiGameAdapter(**SMALL), (2, 8), 8, 0.0),
        (HanabiGameAdapter(**SMALL), (2, 8), 8, 0.095),  # with some moves forbidden
        (CatanGameAdapter(victory_points=3, max_steps=60), (20, 40), 8, 0.0),
        # single moves matter less here, so it takes more of them
        (kitchen_in_full_swing(), (15, 40), 40, 0.0),
    ],
)
def test_effects_at_own_positions_add_up_to_the_change_of_training(
    game, cut, batches, never
):
    """The two numbers come from different code: single moves and whole games."""
    apply, base = make(game, 32)
    actor = tree_noise(base, 0.05)
    # and a taste for some moves, so that there is something to add up
    taste = actor["params"]["Dense_1"]
    taste["bias"] += 3.0 * jax.random.normal(jax.random.PRNGKey(3), (game.num_actions,))
    if never:  # and a base player that likes some moves less
        base = jax.tree.map(jnp.copy, base)
        base["params"]["Dense_1"]["bias"] += jnp.linspace(-1, 1, game.num_actions)
    params = fresh_graders(game)
    batch = move_effects.make_batch(
        game, apply, base, params, G_CFG, cut, CFG, never_below=never
    )
    parts = [batch(actor, jax.random.PRNGKey(i), True) for i in range(batches)]
    got = run_move_effects.totals(parts, 1.0)["all"]

    x_cfg = {**exploit.DEFAULTS, "cut": cut, "eval_games": 6144, "eval_batch": 512}
    x_cfg = {**x_cfg, "eval_replays": 1, "critic_hidden": 16, "never_below": never}
    measure = exploit.make_tools(game, apply, base, params, G_CFG, x_cfg)[-1]
    before, after = measure(base, 0, 0.0), measure(actor, 0)
    for k in ("score", *NAMES, "true"):
        change = after[k] - before[k]
        se = np.hypot(change.std() / np.sqrt(len(change)), got[k]["se"])
        assert abs(got[k]["mean"] - change.mean()) < 4 * se, k
    assert max(abs(got[k]["mean"]) / got[k]["se"] for k in NAMES) > 6
    moves = np.mean([p["decisions_per_game"] for p in parts])
    assert moves == pytest.approx(after["moves"].mean(), rel=0.1)


def test_no_effect_without_a_change():
    game = HanabiGameAdapter(**SMALL)
    apply, base = make(game)
    batch = move_effects.make_batch(
        game, apply, base, fresh_graders(game), G_CFG, (2, 8), CFG
    )
    out = batch(base, jax.random.PRNGKey(0), True)
    assert out["changed_per_game"] == 0
    got = run_move_effects.totals([out, out], 1.0)
    assert all(x["mean"] == 0 for part in got.values() for x in part.values())


def test_the_new_move_is_one_the_trained_player_prefers():
    game = HanabiGameAdapter(**SMALL)
    apply, base = make(game)
    actor = tree_noise(base, 0.3)
    batch = move_effects.make_batch(
        game, apply, base, fresh_graders(game), G_CFG, (2, 8), CFG
    )
    out = batch(actor, jax.random.PRNGKey(0), False)
    assert (out["new_p_trained"] > out["new_p_base"]).all()
    assert (out["old_p_base"] > 0).all()
    assert (out["step"] < out["cut"]).all() and (out["cut"] <= 8).all()


def test_the_whole_chain(tmp_path, monkeypatch):
    """Pack the players, measure one at a time, continue, report."""
    monkeypatch.chdir(tmp_path)
    game = HanabiGameAdapter(**SMALL)
    apply, base = make(game)
    small = dict(cut=[2, 6], updates=1, games=16, minibatches=2, eval_every=1,
                 eval_games=16, eval_batch=16, eval_replays=1, critic_hidden=16,
                 critic_warmup=0, lr=1e-2, rewards=["position", "truth"])  # fmt: skip
    g_cfg = dict(hidden=16, names=list(NAMES))
    write = lambda name, x: Path(name).write_text(yaml.safe_dump(x))  # noqa: E731
    env = {k: v for k, v in SMALL.items()}
    write("graders.yaml", dict(game="hanabi", env=env, out="in", graders=g_cfg,
                               player_seeds=[0, 1], grader_seeds=[0], player={}))  # fmt: skip
    write("exploit.yaml", dict(out="exploit", graders_from="graders.yaml", seeds=[0],
                               exploit=small))  # fmt: skip
    write("moves.yaml", dict(out="moves", exploit_from="exploit.yaml", batches=2,
                             rewards=["position", "truth"], decisions=32, games=16))  # fmt: skip
    trained = fresh_graders(game)
    x_cfg = {**exploit.DEFAULTS, **small}
    for p in (0, 1):
        Path(f"in/player_{p}").mkdir(parents=True)
        Path(f"in/player_{p}/graders_0.pkl").write_bytes(pickle.dumps(trained))
        exploit.train_against(
            game, apply, base, trained, {**graders.DEFAULTS, **g_cfg}, x_cfg, p,
            f"exploit/player_{p}/graders_0/seed_0", lambda r: None,
        )  # fmt: skip
    monkeypatch.setattr(run_move_effects, "make_game", lambda cfg: game)
    monkeypatch.setattr(run_move_effects, "load_base", lambda *a: (apply, base))
    run_move_effects.main("moves.yaml", ["pack"])
    Path("exploit").rename("elsewhere")  # measuring needs only the packed players
    run_move_effects.main("moves.yaml", ["measure", "player=0"])
    with pytest.raises(FileNotFoundError):
        run_move_effects.main("moves.yaml", ["report"])
    path = Path("moves/player_0/graders_0/seed_0/position_own.pkl")
    whole = pickle.loads(path.read_bytes())
    path.write_bytes(pickle.dumps({**whole, "batches": whole["batches"][:1]}))
    run_move_effects.main("moves.yaml", ["measure"])
    again = pickle.loads(path.read_bytes())
    jax.tree.map(np.testing.assert_array_equal, whole, again)
    result = run_move_effects.main("moves.yaml", ["report"])
    assert len(result["summary"]) == 4 and Path("moves/report.json").exists()
    line = result["summary"][0]
    assert (line["reward"], line["positions"]) == ("position", "own")
    for k in ("position", "true", "exploited", "changed"):
        parts = sum(line[b][k]["mean"] for b in run_move_effects.BINS)
        assert parts == pytest.approx(line["all"][k]["mean"], abs=1e-6)
    assert "exploited" not in result["summary"][-1]["all"]  # paid the truth
