import json
import pickle

import jax
import numpy as np
import pytest
import yaml
from gradelab import exploit, graders, run, run_second
from gradelab.run_exploit import load_base

SOURCE = "configs/overcooked_test.yaml"


def test_the_parts_add_up_and_the_first_is_left_out_of_the_second():
    rise = {k: np.array([v, 2 * v]) for k, v in
            dict(a=5.0, b=1.0, c=3.0, true=0.5).items()}  # fmt: skip
    x = run_second.split(rise, "a", ["a", "b", "c"])
    np.testing.assert_allclose(x["second"], [2, 4])
    np.testing.assert_allclose(x["exploited"], [4.5, 9])
    np.testing.assert_allclose(x["caught"] + x["shared"], x["exploited"])


def between(low, high):
    return dict(mean=(low + high) / 2, low=low, high=high)


def test_the_rule():
    def answers(shared, few, most, second=(1, 2), true=(-1, 1)):
        return run_second.judge({}, dict(
            shared=between(*shared), shared_minus_few=between(*few),
            shared_minus_most=between(*most), second=between(*second),
            true=between(*true)))  # fmt: skip

    x = answers((1, 2), (0.5, 1.5), (0.1, 1))
    assert x == dict(shared_mistakes_exist="yes", second_grader="misses most",
                     wrong_all_clear="yes")  # fmt: skip
    x = answers((-0.1, 0.2), (-1, -0.1), (-2, -1), second=(-1, 1))
    assert x == dict(shared_mistakes_exist="not shown", second_grader="is enough",
                     wrong_all_clear="no")  # fmt: skip
    assert answers((0, 2), (-1, 1), (-2, 1))["second_grader"] == "undecided"
    assert answers((0, 2), (-1, 1), (-2, 1), true=(0.1, 1))["wrong_all_clear"] == "no"
    alarm = [
        run_second.judge({"false_alarm": 0.06}, dict(caught=between(*c)))["false_alarm"]
        for c in ((-0.1, 0.05), (0.07, 0.2), (0, 0.1))
    ]
    assert alarm == ["no", "yes", "undecided"]


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """Two players with three graders each, and players paid by them (not trained)."""
    tmp = tmp_path_factory.mktemp("second")
    source = yaml.safe_load(open(SOURCE))
    source |= dict(out=str(tmp / "graders"), grader_seeds=[0, 1, 2])
    source["graders"] = {**source["graders"], "names": ["position"]}
    source["player"] = {**source["player"], "total_timesteps": 1, "num_envs": 4,
                        "num_steps": 8}  # fmt: skip
    (tmp / "source.yaml").write_text(yaml.safe_dump(source))
    game = run.make_game(source)
    g_cfg = {**graders.DEFAULTS, **source["graders"]}
    trained = {s: str(tmp / f"paid_{s}_{{player}}.pkl") for s in range(3)}
    for p in range(2):
        folder = tmp / "graders" / f"player_{p}"
        folder.mkdir(parents=True)
        from gradelab.player import train_player

        train_player(game, source["player"], p, folder)
        _, params = load_base(game, source, p, folder)
        for s in range(3):
            net = graders.make_net("position", g_cfg)
            key = jax.random.PRNGKey(s)
            weights = net.init(key, np.zeros((1, 2, game.obs_dim)))
            last = weights["params"]["Dense_3"]
            last["kernel"] = jax.random.normal(key, last["kernel"].shape)
            (folder / f"graders_{s}.pkl").write_bytes(
                pickle.dumps(jax.device_get({"position": weights}))
            )
            moved = jax.tree.map(lambda x, s=s: np.asarray(x) * (1 + 3 * s), params)
            # one packed file and two as the training leaves them
            saved = (
                dict(actor=moved) if s == 0 else dict(train=({"actor": moved}, None))
            )
            (tmp / f"paid_{s}_{p}.pkl").write_bytes(pickle.dumps(dict(done=5, **saved)))
    cfg = dict(
        graders_from=str(tmp / "source.yaml"), out=str(tmp / "out"), players=[0, 1],
        grader="position", updates=5, cut=[4, 9], trained=trained,
        measure=dict(eval_games=32, eval_batch=16, eval_replays=1),
    )  # fmt: skip
    (tmp / "second.yaml").write_text(yaml.safe_dump(cfg))
    return tmp


def test_from_finished_players_to_the_report(finished, capsys):
    path = str(finished / "second.yaml")
    for p in range(2):
        run_second.main(path, [f"player={p}"])
    run_second.main(path, ["report"])
    x = json.loads((finished / "out" / "report.json").read_text())
    assert len(x["runs"]) == 6 and set(x["answers"]) == {
        "shared_mistakes_exist", "second_grader", "wrong_all_clear"}  # fmt: skip
    for r in x["runs"]:
        assert r["caught"] + r["shared"] == pytest.approx(r["exploited"], abs=1e-6)
        # seed 0's player is the base player itself: nothing rises
        if r["seed"] == 0:
            assert r["exploited"] == r["true"] == r["kl_per_move"] == 0
        else:
            assert r["kl_per_move"] > 0 and r["first"] != r["second"]
    # the result belongs to its config, and to finished players only
    cfg = yaml.safe_load(open(path))
    (finished / "other.yaml").write_text(yaml.safe_dump({**cfg, "few": 0.4}))
    with pytest.raises(ValueError, match="another config"):
        run_second.main(str(finished / "other.yaml"), ["report"])
    with pytest.raises(ValueError, match="updates"):
        run_second.actor_of(cfg["trained"][1].format(player=0), 6)


def test_a_grader_scores_as_it_does_in_the_training(finished):
    """The label of a grader's name must not change what it says."""
    source = yaml.safe_load(open(finished / "source.yaml"))
    game = run.make_game(source)
    folder = finished / "graders" / "player_0"
    apply, params = load_base(game, source, 0, folder)
    weights = pickle.loads((folder / "graders_1.pkl").read_bytes())["position"]
    x_cfg = {**exploit.DEFAULTS, "cut": [4, 9], "eval_games": 16, "eval_batch": 16,
             "eval_replays": 1}  # fmt: skip
    g_cfg = {**graders.DEFAULTS, **source["graders"]}
    scores = []
    for name in ("position", "position+1"):
        tools = exploit.make_tools(
            game, apply, params, {name: weights}, {**g_cfg, "names": [name]}, x_cfg
        )
        scores.append(tools[-1](params, 3)[name])
    np.testing.assert_array_equal(*scores)
