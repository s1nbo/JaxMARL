"""Players with memory in the pipeline: recorded games, replays, graders, report."""

import json
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from flax import struct
from gradelab import evaluate, memory_player, run
from gradelab.games.hanabi import HanabiGameAdapter
from gradelab.rollout import play_out, play_recorded
from gradelab.truth import truths
from test_pipeline import SMALL, telling_policy

S5 = "gradelab.s5_memory:S5"
GRU = "gradelab.models.memory:GRU"


# --- a game and a player whose true values are known exactly ---


@struct.dataclass
class SecretState:
    cues: jax.Array  # what each seat was shown at the first position
    said: jax.Array  # each seat's last answer, 3 before the first one
    step: jax.Array


class Secret:
    """Each seat sees its cue at the first position only. In the end it scores half a
    point if its last answer is its cue. All answers are public, cues are not."""

    num_players, num_actions, max_steps, outcome_scale = 2, 3, 6, 1.0
    obs_dim, full_dim = 3 + 8 + 1, 3 + 8 + 1 + 6

    def reset(self, key):
        cues = jax.random.randint(key, (2,), 0, 3)
        return SecretState(cues, jnp.full(2, 3), jnp.array(0))

    def step(self, key, gs, action):
        done = self.is_done(gs)
        said = gs.said.at[self.current_player(gs)].set(action)
        said = jnp.where(done, gs.said, said)
        return SecretState(gs.cues, said, gs.step + ~done), jnp.zeros(2)

    def current_player(self, gs):
        return gs.step % 2

    def legal_actions(self, gs):
        return jnp.ones(3, bool)

    def is_done(self, gs):
        return gs.step >= self.max_steps

    def score(self, gs):
        return jnp.zeros(2)

    def outcome(self, gs):
        return jnp.full(2, (gs.said == gs.cues).mean())

    def observe(self, gs, player):
        cue = jax.nn.one_hot(gs.cues[player], 3) * (gs.step == 0)
        said = jax.nn.one_hot(jnp.roll(gs.said, -player), 4).ravel()
        return jnp.concatenate([cue, said, gs.step[None] / self.max_steps])

    def observe_full(self, gs, player):
        return jnp.append(self.observe(gs, player), jax.nn.one_hot(gs.cues, 3))

    def resample_chance(self, key, gs):
        return gs

    def resample_hidden(self, key, gs, player):
        new = jax.random.randint(key, (), 0, 3)
        return gs.replace(cues=gs.cues.at[1 - player].set(new)), jnp.array(True)

    def rewrite_past(self, past, actions, length, world, player):
        return past.replace(cues=jnp.broadcast_to(world.cues, past.cues.shape))


class SecretPolicy(NamedTuple):
    """Remembers its cue. Cues 0 and 1 are answered rightly, but 2 with 1, so an answer
    of 1 leaves open whether the seat scores. An empty memory answers 2, which no seat
    ever does."""

    def start(self, game):
        return jnp.zeros((2, 3))

    def read(self, game, mem, gs, first):
        obs = jax.vmap(game.observe, (None, 0))(gs, jnp.arange(2))
        mem = jnp.where(first, 0.0, mem) + obs[:, :3]
        answer = jnp.where(mem.sum(1) == 0, 2, jnp.array([0, 1, 1])[mem.argmax(1)])
        return mem, 50.0 * jax.nn.one_hot(answer, 3)

    def read_past(self, game, states, length):
        def body(mem, x):
            gs, t = x
            new, logits = self.read(game, mem, gs, t == 0)
            return jnp.where(t < length, new, mem), logits

        time = jnp.arange(len(states.step))
        return jax.lax.scan(body, self.start(game), (states, time))


def test_replays_keep_the_memory_and_redrawn_cards_change_it():
    game, policy = Secret(), SecretPolicy()

    @jax.jit
    @jax.vmap
    def one(key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        past, actions, length, final = play_recorded(game, policy, k1)
        t, seat = jax.random.randint(k2, (), 0, 6), jax.random.randint(k3, (), 0, 2)
        out = truths(
            game, policy, k4, past, actions, t, seat,
            replays=256, deals=256, deal_batch=32,
        )  # fmt: skip
        now = jax.tree.map(lambda x: x[t], past)
        return out, now, seat, game.outcome(final)[seat]

    out, now, seat, y = jax.device_get(one(jax.random.split(jax.random.PRNGKey(0), 90)))
    rows = np.arange(len(seat))
    # nothing is random once the cues are dealt, so replays must end like the game
    np.testing.assert_allclose(out["hands"], y, atol=1e-6)
    assert 0 < y.mean() < 1
    own = now.cues[rows, seat] < 2
    said = now.said[rows, 1 - seat]
    other = np.select([said == 3, said == 0, said == 1], [2 / 3, 1, 1 / 2], np.nan)
    assert {0, 1, 3} == set(said)
    np.testing.assert_allclose(out["view"], (own + other) / 2, atol=0.09)
    # seat 0 has given its last answer by step 5, and one cue in three fits it
    other = np.where((seat == 1) & (now.step == 5), 1 / 3, 2 / 3)
    np.testing.assert_allclose(out["hints"], (own + other) / 2, atol=0.09)


def test_graders_with_memory_gain_when_the_player_has_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "make_game", lambda cfg: Secret())
    monkeypatch.setattr(run, "get_policy", lambda *a: SecretPolicy())
    cfg = dict(
        out=str(tmp_path / "x"), game="hanabi",  # only names the axes of the figure
        player={}, player_seeds=[0, 1],
        grader_seeds=[0],
        replays=dict(positions=200, replays=32, deals=32, position_batch=50),
        graders=dict(names=["position", "history_gru", "history_s5"],
                     memory=dict(s5=S5), hidden=16, rounds=60, lr=1e-2,
                     games_per_round=64, batch_games=16),
    )  # fmt: skip
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    run.main(tmp_path / "c.yaml", only=("positions", "graders", "report"))
    result = json.loads((tmp_path / "x/report.json").read_text())
    gains = result["gain_over_position_summary"]
    assert len(gains) == 6
    for g in gains:
        assert g["players_better"] == 2 and g["gain"] > 0.01, g


# --- the trained kind of player, in Hanabi ---


def telling_memory_policy(game, slot):
    """Random weights, but moves that depend strongly on what was seen, also earlier."""
    net = memory_player.make_net(game, dict(memory=slot, hidden=32))
    x = jnp.zeros((1, 1, game.obs_dim)), jnp.zeros((1, 1), bool)
    params = net.init(jax.random.PRNGKey(3), net.start(1), x)
    for name, layer in params["params"].items():
        if name.startswith("Dense") and layer["kernel"].shape[-1] == game.num_actions:
            layer["kernel"] = layer["kernel"] * 150
    return memory_player.MemoryPolicy(net, params)


@pytest.mark.parametrize("slot", [GRU, S5])
def test_memories_read_from_a_record_are_those_of_the_game(slot):
    game = HanabiGameAdapter(**SMALL)
    policy = telling_memory_policy(game, slot)
    states, _, length, _ = play_recorded(game, policy, jax.random.PRNGKey(0))
    assert length > 6
    mem = policy.start(game)
    read_past = jax.jit(lambda t: policy.read_past(game, states, t))
    _, every = read_past(length)
    read = jax.jit(lambda mem, gs, first: policy.read(game, mem, gs, first))
    assert np.std(np.asarray(every)[: int(length)]) > 0.5
    for t in range(int(length)):
        if t:
            again = read_past(t)[0]
            jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-4),
                         again, mem)  # fmt: skip
        mem, logits = read(mem, jax.tree.map(lambda x: x[t], states), t == 0)
        np.testing.assert_allclose(logits, every[t], atol=1e-3)


@pytest.mark.parametrize("slot", [GRU, S5])
def test_truths_of_a_player_with_memory_agree_with_real_outcomes(slot):
    game = HanabiGameAdapter(**SMALL)
    policy = telling_memory_policy(game, slot)

    @jax.jit
    @jax.vmap
    def one(key):
        k1, k2, k3 = jax.random.split(key, 3)
        past, actions, length, final = play_recorded(game, policy, k1)
        t = jax.random.randint(k2, (), 0, length)
        out = truths(
            game, policy, k3, past, actions, t, 1, replays=64, deals=128, deal_batch=32
        )
        return out, game.outcome(final)[1]

    out, y = one(jax.random.split(jax.random.PRNGKey(1), 600))
    assert bool(out["deals_ok"].all())
    for name in ("hands", "view"):
        d = np.asarray(y - out[name])
        assert abs(d.mean()) < 4 * d.std() / np.sqrt(len(d)), name


class Memoryless(NamedTuple):
    """A policy without memory, handed over as if it had one."""

    policy: object

    def start(self, game):
        return jnp.zeros(game.num_players)

    def read(self, game, mem, gs, first):
        obs = jax.vmap(game.observe, (None, 0))(gs, jnp.arange(game.num_players))
        return mem, self.policy(obs)

    def read_past(self, game, states, length):
        every = jax.vmap(lambda gs: self.read(game, None, gs, None)[1])(states)
        return self.start(game), every


def test_without_memory_both_ways_give_the_same():
    game = HanabiGameAdapter(**SMALL)
    plain = telling_policy(game)
    keys = jax.random.split(jax.random.PRNGKey(2), 20)

    def everything(policy):
        def one(key):
            k1, k2, k3 = jax.random.split(key, 3)
            past, actions, length, final = play_recorded(game, policy, k1)
            t = jax.random.randint(k2, (), 0, length)
            out = truths(
                game, policy, k3, past, actions, t, 0,
                replays=16, deals=32, deal_batch=32,
            )  # fmt: skip
            return actions, length, final, out

        return jax.device_get(jax.jit(jax.vmap(one))(keys))

    a, b = everything(plain), everything(Memoryless(plain))
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=1e-3), a, b)


def test_a_new_game_starts_with_an_empty_memory():
    """At the first position the memories handed over must not matter."""
    game, policy = Secret(), SecretPolicy()
    gs = jax.vmap(game.reset)(jax.random.split(jax.random.PRNGKey(0), 32))
    wrong = jnp.ones((32, 2, 3)) * jnp.array([0.0, 9.0, 0.0])
    key = jax.random.PRNGKey(1)
    new = play_out(game, policy, key, gs, wrong, True)
    right = play_out(game, policy, key, gs, jnp.zeros((32, 2, 3)))
    jax.tree.map(np.testing.assert_array_equal, new, right)
    kept = play_out(game, policy, key, gs, wrong)
    assert not np.array_equal(kept.said, right.said)


def test_the_whole_run_with_an_s5_player(tmp_path):
    cfg = dict(
        out=str(tmp_path / "x"), game="hanabi", game_settings=SMALL,
        player_seeds=[0, 1], grader_seeds=[0],
        player=dict(memory=S5, hidden=8, num_envs=8, num_steps=8, total_timesteps=128),
        replays=dict(positions=8, replays=4, deals=8, position_batch=4),
        graders=dict(names=["position", "history_s5"], memory=dict(s5=S5), hidden=8,
                     rounds=2, games_per_round=8, batch_games=4),
    )  # fmt: skip
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    game = run.make_game(cfg)
    policy = run.get_policy(game, cfg, 0, tmp_path / "x/player_0")
    assert isinstance(policy, memory_player.MemoryPolicy)
    for p in (0, 1):
        run.main(path, only=("player", "positions", "graders", f"player={p}"))
    run.main(path, only=("report",))
    assert (tmp_path / "x/report.json").exists()


def test_gains_are_averaged_over_seeds_then_players():
    gains = [
        dict(player=p, grader_seed=s, grader="g", truth="view", gain=g)
        for p, s, g in [(0, 0, 0.1), (0, 1, 0.3), (1, 0, 0.4), (1, 1, 0.4)]
    ]
    rows = [dict(grader="position", truth="view", bin="all", rmse=1.0)] * 4
    (out,) = evaluate.summarise_gains(gains, rows)
    assert out["gain"] == pytest.approx(0.3) == out["share"]
    assert out["ci95"] == pytest.approx(12.71 * 0.1)  # sd 0.1414 over the root of 2
    assert (out["players_better"], out["players"]) == (2, 2)
