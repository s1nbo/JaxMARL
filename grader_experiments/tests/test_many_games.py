from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gradelab import graders, many_games
from gradelab.games.catan import CatanGameAdapter
from gradelab.games.hanabi import HanabiGameAdapter
from gradelab.run import game_maker
from test_exploit import SMALL, make

GAMES = [
    HanabiGameAdapter(**SMALL),
    CatanGameAdapter(victory_points=3, max_steps=60),
]
CFG = {
    **many_games.DEFAULTS,
    **dict(sizes=(8, 32, 128), passes=(1, 4), most_games=128, lanes=8, per_lane=4),
    **dict(block=16, batch_lanes=2, hidden=8, held_out=1),
}


@pytest.mark.parametrize("game", GAMES)
def test_lanes_hold_whole_games_of_the_player(game):
    apply, params = make(game, 32)
    policy = partial(apply, params)
    n, k = 64, 4
    x = many_games.game_maker(game, policy, n, k, 16)(jax.random.PRNGKey(0))
    x = jax.tree.map(np.asarray, x)
    # games come back to back, and only the last one is followed by nothing
    assert (np.diff(x.game, axis=1) >= 0).all() and (np.diff(x.game, axis=1) <= 1).all()
    np.testing.assert_array_equal(x.alive, x.game < k)
    assert (x.game.max(1) >= k).all()
    for lane in range(4):
        for g in range(k):
            assert len(np.unique(x.target[lane][x.game[lane] == g])) == 1
    # as many steps and as good results as with the older way of making games
    old = game_maker(game, policy)(jax.random.PRNGKey(1), n * k)
    lengths = np.array([(x.game == g).sum(1) for g in range(k)]).ravel()
    other = np.asarray(old.alive.sum(1))
    noise = np.sqrt(lengths.var() / len(lengths) + other.var() / len(other)) + 1e-6
    assert abs(lengths.mean() - other.mean()) < 4 * noise
    ends = np.array([x.target[i][np.argmax(x.game[i] == g)]
                     for i in range(n) for g in range(k)])  # fmt: skip
    other = np.asarray(old.outcome)
    noise = np.sqrt(ends.var() / len(ends) + other.var() / len(other)) + 1e-6
    assert abs(ends.mean() - other.mean()) < 4 * noise
    # the first position of a game is a new deal, seen from the seat that is graded
    first = np.asarray(old.full[:, 0, : game.obs_dim], np.float32).mean(0)
    for g in range(k):
        mine = np.stack([x.obs[i, np.argmax(x.game[i] == g)] for i in range(n)])
        np.testing.assert_allclose(mine.astype(np.float32).mean(0), first, atol=0.45)


@pytest.mark.parametrize("game", GAMES)
def test_the_same_key_gives_the_same_games(game):
    apply, params = make(game, 32)
    maker = many_games.game_maker(game, partial(apply, params), 8, 2, 16)
    a, b, c = (maker(jax.random.PRNGKey(i)) for i in (0, 0, 1))
    jax.tree.map(np.testing.assert_array_equal, a, b)
    assert a.obs.shape != c.obs.shape or (a.obs != c.obs).any()


def fake(key):
    """The target is the first feature plus luck."""
    k_obs, k_luck = jax.random.split(key)
    obs = jax.random.normal(k_obs, (8, 16, 3))
    game = jnp.broadcast_to(jnp.arange(16) // 4, (8, 16))
    target = obs[..., 0] + jax.random.normal(k_luck, (8, 16))
    return many_games.Chunk(obs, target, jnp.ones((8, 16), bool), game)


def test_every_size_sees_its_own_games_as_often_as_planned():
    assert many_games.plan(CFG) == {
        (8, 1): [0], (8, 4): [0] * 4,
        (32, 1): [0], (32, 4): [0] * 4,
        (128, 1): [0, 1, 2, 3],
    }  # fmt: skip
    asked = []

    def counted(key):
        asked.append(tuple(np.asarray(key)))
        return fake(key)

    cfg = {**CFG, "sizes": (8, 32, 128), "most_games": 512, "wide": {16: 128}}
    lines = []
    out = many_games.train_row(cfg, counted, 3, jax.random.PRNGKey(0), lines.append)
    # four different chunks and one held out, some of them made again
    assert len(set(asked)) == 5 and asked.count(asked[0]) > 1
    assert set(out) == {(n, p, 8) for n in (8, 32, 128) for p in (1, 4)} | {
        (128, 4, 16)
    }
    small, large = out[8, 4, 8], out[128, 4, 8]
    assert small["error"] > large["error"] > 0
    passes, params = many_games.best(out, 128, 8)
    assert out[128, passes, 8]["error"] == min(out[128, p, 8]["error"] for p in (1, 4))
    guess = graders.make_net("position", {"hidden": 8}).apply(
        params, jnp.zeros((1, 1, 3))
    )
    assert np.isfinite(guess).all()


def test_a_size_learns_the_same_alone_and_next_to_others():
    key = jax.random.PRNGKey(0)
    both = many_games.train_row(CFG, fake, 3, key, lambda x: None)
    alone = many_games.train_row({**CFG, "sizes": (32,)}, fake, 3, key, lambda x: None)
    for p in (1, 4):
        jax.tree.map(
            partial(np.testing.assert_allclose, rtol=1e-6),
            both[32, p, 8]["params"],
            alone[32, p, 8]["params"],
        )


def test_sizes_that_do_not_fill_chunks_are_refused():
    with pytest.raises(ValueError):
        many_games.plan({**CFG, "sizes": (48,)})
    with pytest.raises(ValueError):
        many_games.plan({**CFG, "sizes": (128, 256)})
