import json
import pickle
from pathlib import Path

import jax
import numpy as np
import pytest
import yaml
from gradelab import graders, run_move_effects, shared_moves
from gradelab.games.hanabi import HanabiGameAdapter
from test_exploit import G_CFG, SMALL, fresh_graders, make
from test_move_effects import tree_noise


def runs(caught_rare, caught_other, shared_rare, shared_other, wobble=0.0):
    """Five players with two seeds. Amounts per game, as shares of a win."""

    def line(caught, shared, changed):
        x = dict(true=-0.001, shared=shared, caught=caught, exploited=caught + shared)
        x |= dict(second=shared - 0.001, first=caught + shared - 0.001, changed=changed)
        return {k: dict(mean=v, se=1e-4) for k, v in x.items()}

    out = []
    for p in range(5):
        for s in (0, 1):
            # the seeds differ too, but cancel within a player
            rare = shared_rare + wobble * (p - 2) + 0.001 * (s - 0.5)
            never = line(caught_rare, rare, 1.0)
            every = line(caught_rare + caught_other, rare + shared_other, 4.0)
            fine = {b: line(0.0, 0.0, 0.1) for b in run_move_effects.FINE}
            out.append(dict(player=p, seed=s, fine=fine,
                            effects=dict(never=never, all=every)))  # fmt: skip
    return out


def test_the_rule():
    answers, x = shared_moves.judge(runs(0.001, 0.003, 0.008, 0.008), 0.1)
    assert answers == dict(where_blind="more at rare moves", rarity_is_a_reason=True)
    assert x["difference"]["mean"] == pytest.approx(0.25)
    assert x["amounts"]["exploited"]["other"]["mean"] == pytest.approx(0.011)
    assert x["per_move"]["shared"]["other"]["mean"] == pytest.approx(0.008 / 3)
    # clear, but too small to be a reason
    answers, _ = shared_moves.judge(runs(0.0018, 0.0022, 0.008, 0.008), 0.1)
    assert answers == dict(where_blind="more at rare moves", rarity_is_a_reason=False)
    answers, _ = shared_moves.judge(runs(0.003, 0.001, 0.008, 0.008), 0.1)
    assert answers == dict(where_blind="more at other moves", rarity_is_a_reason=False)
    answers, _ = shared_moves.judge(runs(0.002, 0.002, 0.008, 0.008, 0.0003), 0.1)
    assert answers["where_blind"] == "no difference"
    answers, _ = shared_moves.judge(runs(0.002, 0.002, 0.008, 0.008, 0.003), 0.1)
    assert answers["where_blind"] == "undecided"
    with pytest.raises(ValueError, match="same seeds"):
        shared_moves.judge(runs(0.002, 0.002, 0.008, 0.008)[:-1], 0.1)


def test_the_paid_grader_is_left_out_of_the_second():
    e = dict(a=[5.0], b=[1.0], c=[3.0], true=[0.5], score=[9.0])
    x = shared_moves.split(dict(effect=e, step=1), "a", ["a", "b", "c"])
    assert x["step"] == 1 and set(x["effect"]) == set(shared_moves.PARTS)
    assert x["effect"]["second"] == [2.0] and x["effect"]["exploited"] == [4.5]
    assert x["effect"]["caught"] + x["effect"]["shared"] == x["effect"]["exploited"]


def test_the_whole_chain(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    game = HanabiGameAdapter(**SMALL)
    apply, base = make(game)
    source = dict(out="in", graders=dict(hidden=G_CFG["hidden"], names=["position"]))
    Path("source.yaml").write_text(yaml.safe_dump(source))
    monkeypatch.setattr(shared_moves, "make_game", lambda cfg: game)
    monkeypatch.setattr(shared_moves, "load_base", lambda *a: (apply, base))
    weights = [
        tree_noise(fresh_graders(game)["position"], 0.2, seed) for seed in (1, 2)
    ]
    for p in (0, 1):
        folder = Path(f"in/player_{p}")
        folder.mkdir(parents=True)
        for s in (0, 1, 2):
            # graders 1 and 2 are the same: together they can only miss everything
            saved = {"position": weights[min(s, 1)], "full": "not needed"}
            (folder / f"graders_{s}.pkl").write_bytes(pickle.dumps(saved))
            actor = dict(actor=tree_noise(base, 0.3, 10 * p + s), done=7, rows=[])
            Path(f"paid_{p}_{s}.pkl").write_bytes(pickle.dumps(actor))
    cfg = dict(graders_from="source.yaml", out="out", players=[0, 1], margin=0.1,
               grader="position", updates=7, cut=[2, 6],
               trained={s: f"paid_{{player}}_{s}.pkl" for s in (0, 1, 2)},
               moves=dict(batches=2, decisions=64, replays=1, games=32))  # fmt: skip
    Path("config.yaml").write_text(yaml.safe_dump(cfg))
    shared_moves.main("config.yaml", ["player=0"])
    with pytest.raises(FileNotFoundError):
        shared_moves.main("config.yaml", ["report"])
    shared_moves.main("config.yaml", [])

    saved = json.loads(Path("out/player_0.json").read_text())["runs"]
    raw = pickle.loads(Path("out/player_0/seed_1.pkl").read_bytes())["batches"]
    np.testing.assert_array_equal(
        raw[0]["effect"]["position+1"], raw[0]["effect"]["position+2"]
    )
    b = raw[0]["effect"]
    assert (b["position+0"] != b["position+1"]).any()  # each has its own weights
    for r in saved:
        for part in (*run_move_effects.BINS, "all"):
            e = {k: v["mean"] for k, v in r["effects"][part].items()}
            assert e["caught"] + e["shared"] == pytest.approx(e["exploited"], abs=1e-9)
            assert e["first"] - e["true"] == pytest.approx(e["exploited"], abs=1e-9)
        for k in shared_moves.PARTS:
            steps = sum(r["fine"][s][k]["mean"] for s in run_move_effects.FINE)
            assert steps == pytest.approx(r["effects"]["all"][k]["mean"], abs=1e-9)

    whole = [
        {"player": r["player"], "seed": r["seed"]}
        | {k: r["effects"]["all"][k]["mean"] for k in shared_moves.PARTS}
        | {f"{k}_se": 0.01 for k in shared_moves.PARTS}
        for p in (0, 1)
        for r in json.loads(Path(f"out/player_{p}.json").read_text())["runs"]
    ]
    Path("known.json").write_text(json.dumps(dict(runs=whole)))
    result = shared_moves.main("config.yaml", ["report", "known=known.json"])
    assert result["check"]["passed"] and result["check"]["standard_errors"] < 1e-6
    whole[0]["caught"] += 100
    Path("known.json").write_text(json.dumps(dict(runs=whole)))
    result = shared_moves.main("config.yaml", ["report", "known=known.json"])
    assert not result["check"]["passed"]

    Path("paid_0_0.pkl").write_bytes(pickle.dumps(dict(actor=base, done=6)))
    Path("out/player_0.json").unlink()
    with pytest.raises(ValueError, match="6 updates"):
        shared_moves.main("config.yaml", ["player=0"])


def test_a_label_does_not_change_what_a_grader_reads():
    assert graders.kind("history_gru+2") == "history_gru"
    x = jax.random.normal(jax.random.PRNGKey(0), (3, 4, 5))
    params = graders.make_net("position", G_CFG).init(jax.random.PRNGKey(1), x)
    a, b = (
        graders.make_net(n, G_CFG).apply(params, x) for n in ("position", "position+1")
    )
    np.testing.assert_array_equal(a, b)
