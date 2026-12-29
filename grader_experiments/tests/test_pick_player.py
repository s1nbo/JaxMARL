import json
from pathlib import Path

import jax.numpy as jnp
import pytest
import yaml
from gradelab import pick_player, run
from gradelab.games.smax import MOVES, STOP, SmaxGameAdapter

GAME = SmaxGameAdapter(units=1, max_steps=20)
TINY = dict(hidden=8, num_envs=4, num_steps=8, total_timesteps=32)


def always(*order):
    """Shoots if it may, else the first order that it may give."""
    wish = (
        jnp.zeros(GAME.num_actions)
        .at[jnp.array(order)]
        .set(100.0 * jnp.arange(len(order), 0, -1))
    )
    return lambda obs: wish


def test_share_of_draws():
    # standing still, nobody ever comes into range; `towards` leads to the enemy
    assert pick_player.share_of_draws(GAME, always(STOP), 16, 0) == 1
    shares = [
        pick_player.share_of_draws(GAME, always(MOVES, move), 64, 0)
        for move in range(4)
    ]
    assert min(shares) < 0.5


def test_takes_the_first_that_fights_and_keeps_the_rest(tmp_path, monkeypatch):
    draws = {200: 1.0, 201: 0.11, 202: 0.1, 203: 0.0}
    monkeypatch.setattr(
        pick_player, "share_of_draws", lambda g, p, n, seed: draws[seed]
    )
    rule = dict(max_draws=0.1, games=4, candidates=4)
    pick_player.pick_player(GAME, dict(player=TINY, pick=rule), 1, tmp_path)
    found = json.loads((tmp_path / "picked.json").read_text())
    assert found["picked"] == 202
    assert [t["seed"] for t in found["tried"]] == [200, 201, 202]
    same = (tmp_path / "candidate_202/player.msgpack").read_bytes()
    assert (tmp_path / "player.msgpack").read_bytes() == same
    monkeypatch.setattr(pick_player, "share_of_draws", None)  # not asked again
    pick_player.pick_player(GAME, dict(player=TINY, pick=rule), 1, tmp_path)


def test_fails_if_nobody_fights(tmp_path, monkeypatch):
    monkeypatch.setattr(pick_player, "share_of_draws", lambda *a: 1.0)
    rule = dict(max_draws=0.1, games=4, candidates=2)
    with pytest.raises(RuntimeError, match="none of 2"):
        pick_player.pick_player(GAME, dict(player=TINY, pick=rule), 0, tmp_path)
    assert not (tmp_path / "player.msgpack").exists()


def test_later_stages_use_the_picked_player(tmp_path):
    cfg = dict(game="smax", game_settings=dict(units=1, max_steps=4), out=str(tmp_path))
    cfg |= dict(player_seeds=[0], grader_seeds=[0], player=TINY)
    cfg |= dict(pick=dict(max_draws=1.0, games=4, candidates=1))
    cfg |= dict(replays=dict(positions=8, replays=4, position_batch=8))
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(FileNotFoundError, match="picked"):
        run.main(path, ("positions",))
    run.main(path, ("player", "positions", "player=0"))
    d = tmp_path / "player_0"
    kept = (d / "candidate_100/player.msgpack").read_bytes()
    assert (d / "player.msgpack").read_bytes() == kept
    assert (d / "positions.pkl").exists()


def test_second_run_differs_only_in_the_players():
    folder = Path(__file__).parents[1] / "configs"

    def load(name):
        return yaml.safe_load((folder / f"{name}.yaml").read_text())

    old, new = load("smax_full"), load("smax_fighters")
    assert new.pop("pick")["max_draws"] == 0.1
    assert old.pop("out") != new.pop("out") and old == new
    old, new = load("exploit_smax"), load("exploit_smax_fighters")
    assert new.pop("graders_from") == "configs/smax_fighters.yaml"
    assert old.pop("graders_from") and old.pop("out") != new.pop("out") and old == new
