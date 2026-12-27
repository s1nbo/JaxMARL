from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from flax import struct
from gradelab import erase_memory, memory_player
from gradelab.games.hanabi import HanabiGameAdapter
from test_exploit import SMALL

S5 = "gradelab.s5_memory:S5"
GRU = "gradelab.models.memory:GRU"


@struct.dataclass
class RecallState:
    cues: jax.Array
    step: jax.Array
    right: jax.Array


class Recall:
    """Each player sees a cue at the first position only and must repeat it later."""

    num_players, num_actions, max_steps, outcome_scale = 2, 3, 6, 1.0
    obs_dim = num_actions + 1

    def reset(self, key):
        cues = jax.random.randint(key, (2,), 0, self.num_actions)
        return RecallState(cues, jnp.array(0), jnp.array(0.0))

    def step(self, key, gs, action):
        right = (action == gs.cues[self.current_player(gs)]) / self.max_steps
        right = jnp.where(self.is_done(gs), 0.0, right)
        new = RecallState(gs.cues, gs.step + ~self.is_done(gs), gs.right + right)
        return new, jnp.full(2, right)

    def current_player(self, gs):
        return gs.step % 2

    def legal_actions(self, gs):
        return jnp.ones(self.num_actions, bool)

    def is_done(self, gs):
        return gs.step >= self.max_steps

    def outcome(self, gs):
        return jnp.full(2, gs.right)

    def observe(self, gs, player):
        cue = jax.nn.one_hot(gs.cues[player], self.num_actions) * (gs.step == 0)
        return jnp.append(cue, gs.step / self.max_steps)

    def resample_chance(self, key, gs):
        return gs


@pytest.mark.parametrize("slot", [GRU, S5])
def test_reading_step_by_step_equals_reading_the_sequence(slot):
    """The loss reads whole sequences, the games are played step by step."""
    net = memory_player.make_net(Recall(), dict(memory=slot, hidden=16))
    key = jax.random.PRNGKey(0)
    obs = jax.random.normal(key, (9, 4, 4))
    resets = jax.random.bernoulli(key, 0.3, (9, 4))
    params = net.init(key, net.start(4), (obs, resets))
    _, logits, value = net.apply(params, net.start(4), (obs, resets))
    mem = net.start(4)
    for t in range(9):
        x = obs[t : t + 1], resets[t : t + 1]
        mem, one_logits, one_value = net.apply(params, mem, x)
        np.testing.assert_allclose(one_logits[0], logits[t], atol=1e-5)
        np.testing.assert_allclose(one_value[0], value[t], atol=1e-5)


@pytest.mark.parametrize("slot", [GRU, S5])
def test_the_player_learns_to_remember_and_erasing_shows_it(slot, tmp_path):
    """Only a player with memory can win Recall, and it needs what it saw at step 0.

    Rollouts of 5 steps cut the games of 6 steps at changing places, so the memory a
    sequence starts with must belong to the right game and seat.
    """
    game = Recall()
    cfg = dict(memory=slot, hidden=32, lr=3e-3, num_envs=128, num_steps=5,
               total_timesteps=128 * 5 * 250, updates_per_save=125)  # fmt: skip
    params = memory_player.train_player(game, cfg, 0, tmp_path)
    net = memory_player.make_net(game, cfg)
    test = dict(steps=(2, 4), batches=1, positions=64, replays=8)
    data = jax.device_get(
        erase_memory.make_batch(game, net, params, test)(jax.random.PRNGKey(1))
    )
    out = erase_memory.summary(data)
    assert out["played"]["mean"] > 0.95
    assert out["kept"]["mean"] > 0.95
    left = (6 - data["step"]) / 6  # moves still to come, one in three right by luck
    for way in ("erased", "off"):
        lost = (data["kept"] - data[way]).mean(1)
        assert lost.mean() == pytest.approx(2 / 3 * left.mean(), rel=0.25)
        assert out[f"typical_change_{way}"] >= lost.mean() * 0.9


def test_a_player_that_ignores_its_memory_loses_nothing():
    game = HanabiGameAdapter(**SMALL)
    cfg = dict(memory=S5, hidden=16)
    net = memory_player.make_net(game, cfg)
    x = jnp.zeros((1, 1, game.obs_dim)), jnp.zeros((1, 1), bool)
    params = net.init(jax.random.PRNGKey(0), net.start(1), x)
    # cut the way from the S5 states to the output, the skip connection stays
    inner = params["params"]["S5_0"]["StackedS5_0"]
    dense = [k for k in inner if k.startswith("Dense")]
    assert dense
    for k in dense:
        inner[k] = jax.tree.map(jnp.zeros_like, inner[k])
    test = dict(steps=(2, 8), batches=1, positions=32, replays=4)
    batch = erase_memory.make_batch(game, net, params, test)
    data = jax.device_get(batch(jax.random.PRNGKey(0)))
    np.testing.assert_array_equal(data["kept"], data["erased"])
    np.testing.assert_array_equal(data["kept"], data["off"])
    out = erase_memory.summary(data)
    assert out["lost_erased"]["mean"] == 0 == out["typical_change_erased"]
    assert out["positions"] == data["open"].sum() > 0


def test_the_command_and_a_stopped_training(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(erase_memory, "make_game", lambda cfg: Recall())
    cfg = dict(
        out="runs/x", game="recall", player_seeds=[0],
        player=dict(memory=S5, hidden=8, num_envs=8, num_steps=5,
                    total_timesteps=80, updates_per_save=1),
        test=dict(steps=[1, 4], batches=2, positions=8, replays=2),
    )  # fmt: skip
    Path("c.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(FileNotFoundError):
        erase_memory.main("c.yaml", ["test"])
    erase_memory.main("c.yaml", ["train"])
    longer = {**cfg, "player": {**cfg["player"], "total_timesteps": 160}}
    Path("c.yaml").write_text(yaml.safe_dump(longer))
    erase_memory.main("c.yaml")
    assert "resuming player after 2/4 updates" in capsys.readouterr().out
    assert Path("runs/x/player_0/erase_memory.json").exists()
