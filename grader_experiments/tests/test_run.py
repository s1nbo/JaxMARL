import pickle

import jax
import numpy as np
import pytest
import yaml
from gradelab import graders, run


def test_adding_a_grader_trains_only_the_new_one(tmp_path, monkeypatch):
    """The new grader must see the same games as if all were trained together."""
    monkeypatch.setattr(run, "get_policy", lambda *a: lambda obs: obs[..., :10] * 0)
    asked = []
    train = graders.train_graders

    def spy(cfg, *args):
        asked.append(list(cfg["names"]))
        return train(cfg, *args, log=lambda _: None)

    monkeypatch.setattr(graders, "train_graders", spy)
    small = dict(num_colors=2, num_ranks=3, hand_size=2, num_cards_of_rank=[3, 2, 1])
    size = dict(hidden=8, rounds=2, games_per_round=8, epochs=1, batch_games=4)

    def go(out, names):
        cfg = dict(game="hanabi", game_settings=small, player={}, out=str(out))
        cfg |= dict(player_seeds=[0], grader_seeds=[0], graders=size | {"names": names})
        (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
        run.main(tmp_path / "c.yaml", only=("graders",))
        return pickle.loads((out / "player_0/graders_0.pkl").read_bytes())

    first = go(tmp_path / "a", ["position"])
    both = go(tmp_path / "a", ["position", "history_gru"])
    go(tmp_path / "a", ["position", "history_gru"])
    assert asked == [["position"], ["history_gru"]]
    alone = go(tmp_path / "b", ["history_gru"])
    same = lambda a, b: jax.tree.map(np.testing.assert_array_equal, a, b)  # noqa: E731
    same(first["position"], both["position"])
    same(alone["history_gru"], both["history_gru"])


def test_a_job_can_work_on_one_player(tmp_path):
    cfg = dict(game="hanabi", out=str(tmp_path), player_seeds=[0, 1], grader_seeds=[])
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    path = tmp_path / "c.yaml"
    with pytest.raises(ValueError, match="Unknown player"):
        run.main(path, only=("graders", "player=2"))
    for stages in (("player=1",), ("graders", "report", "player=1")):
        with pytest.raises(ValueError, match="needs a stage"):
            run.main(path, only=stages)
    folders = lambda: sorted(d.name for d in tmp_path.glob("player_*"))  # noqa: E731
    assert folders() == []
