import json

import jax
import numpy as np
import pytest
import yaml
from gradelab import graders, lr_check


def test_loss_on_new_games_is_the_training_loss():
    def make_games(key, n):
        x = jax.random.normal(key, (n, 5, 3))
        alive = jax.numpy.arange(5) < jax.random.randint(key, (n, 1), 1, 6)
        return graders.Games(x, x[..., 0], alive, x[:, 0, 0])

    cfg = {**graders.DEFAULTS, "names": ["position"], "hidden": 4}
    params = {"position": graders.make_net("position", cfg).init(
        jax.random.PRNGKey(0), jax.numpy.ones((1, 5, 3)))}  # fmt: skip
    got = lr_check.new_game_loss(params, cfg, make_games, 3, 7, n=16, batch=8)
    parts = lr_check.new_game_loss(params, cfg, make_games, 3, 7, n=16, batch=8, part=4)
    assert parts["position"] == pytest.approx(got["position"], rel=1e-5)
    err = steps = 0
    for i in range(2):
        g = make_games(jax.random.fold_in(jax.random.PRNGKey(7), i), 8)
        pred = np.asarray(graders.predict("position", params, cfg, g, 3))
        err += (
            (pred - np.asarray(g.outcome)[:, None]) ** 2 * np.asarray(g.alive)
        ).sum()
        steps += int(g.alive.sum())
    assert got["position"] == pytest.approx(err / steps, rel=1e-4)


def test_rate_is_chosen_by_new_games_and_not_by_the_test_positions(tmp_path):
    (tmp_path / "from.yaml").write_text(
        yaml.safe_dump(dict(player_seeds=[0, 1], graders=dict(lr=0.001)))
    )
    cfg = dict(graders_from=str(tmp_path / "from.yaml"), out=str(tmp_path))
    cfg |= dict(names=["a", "b"], lrs=[0.0003, 0.003], grader_seeds=[0])
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    loss = {("a", 0.0003): 3, ("a", 0.001): 2, ("a", 0.003): 1}
    loss |= {("b", 0.0003): 3, ("b", 0.001): 1, ("b", 0.003): 2}
    for p in (0, 1):
        rows = [
            dict(player=p, grader_seed=0, lr=lr, grader=n, new_game_loss=v + p,
                 test_mse=dict(hands=10.0 - v + (n == "b")))
            for (n, lr), v in loss.items()
        ]  # fmt: skip
        # another seed of the usual rate only, which must be left out
        rows.append({**rows[0], "lr": 0.001, "grader_seed": 1, "new_game_loss": -9})
        (tmp_path / f"player_{p}").mkdir()
        (tmp_path / f"player_{p}" / "rows.json").write_text(json.dumps(rows))
    lr_check.main(tmp_path / "c.yaml", ["report"])
    out = json.loads((tmp_path / "report.json").read_text())["compare"]
    assert out["chosen"]["lr"] == {"a": 0.003, "b": 0.001}
    # a: 9 at its best rate, b: 9 + 1
    assert out["chosen"]["hands"]["drop_in_squared_error"]["mean"] == -1
    assert out["usual"]["hands"]["drop_in_squared_error"]["mean"] == -2
