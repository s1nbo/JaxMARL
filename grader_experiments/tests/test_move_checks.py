import json
import pickle
from pathlib import Path

import jax
import numpy as np
import pytest
import yaml
from gradelab import move_effects, run_move_checks
from gradelab.games.catan import CatanGameAdapter
from gradelab.games.hanabi import HanabiGameAdapter
from test_exploit import G_CFG, NAMES, SMALL, fresh_graders, make

CFG = {**move_effects.DEFAULTS, "decisions": 512, "games": 128}


def batch_of(game, kind, cut, **sizes):
    apply, base = make(game, 32)
    make_batch = move_effects.make_batch(
        game, apply, base, fresh_graders(game), G_CFG, cut, {**CFG, **sizes}, kind
    )
    return lambda i: make_batch(base, jax.random.PRNGKey(i), False)


@pytest.mark.parametrize(
    "game,cut",
    [
        (HanabiGameAdapter(**SMALL), (2, 8)),
        (CatanGameAdapter(victory_points=3, max_steps=60), (20, 40)),
    ],
)
def test_own_moves_are_exchangeable(game, cut):
    """Both moves come from the same player, so no effect has a direction."""
    parts = [batch_of(game, "own", cut)(i) for i in range(6)]
    for k in ("score", *NAMES, "true"):
        x = np.concatenate([p["effect"][k] for p in parts]).astype(float)
        assert x.shape[1] == CFG["replays"]
        se = np.sqrt(x.mean(1).var() / len(x))
        assert abs(x.mean()) < 4 * se, k
    new = np.concatenate([p["new_p_base"] for p in parts])
    old = np.concatenate([p["old_p_base"] for p in parts])
    assert new.mean() == pytest.approx(old.mean(), abs=0.03)
    # some choice is left at every decision that was drawn
    assert (new > 0).all() and (new + old <= 1 + 1e-5).all()


def test_random_moves_are_legal_and_not_the_players_own():
    """A uniform draw from the other legal moves, whatever the player thinks of them."""
    game = HanabiGameAdapter(**SMALL)
    out = batch_of(game, "random", (2, 8), decisions=4096, games=512)(0)
    assert (out["new_p_base"] > 0).all()  # an illegal move has probability 0
    assert (out["new_p_base"] + out["old_p_base"] <= 1 + 1e-5).all()
    # the player's own move is drawn from the player, so it is the likelier one
    assert out["old_p_base"].mean() > out["new_p_base"].mean()


def test_moments_find_the_slope_and_the_error_without_the_noise():
    """Paid effects are built from true ones, with a known slope, bias and error."""
    rng, n, r = np.random.default_rng(0), 200_000, 2
    true, error = rng.normal(-1, 0.5, (n, 1)), rng.normal(0.3, 0.2, (n, 1))
    noise = lambda size: rng.normal(0, size, (n, r))  # noqa: E731
    batch = dict(
        new_p_base=np.where(np.arange(n) % 2, 0.5, 1e-4),
        effect=dict(true=true + noise(1.0), position=true + error + noise(0.5)),
    )
    entries = [
        dict(player=p, kind="random", moments=run_move_checks.moments([batch], 1.0))
        for p in (0, 1)
    ]
    for part in ("all", "never", "ordinary"):
        x = run_move_checks.per_player(entries, "random", part, "position")
        assert x["overpaid"][0] == pytest.approx(0.3, abs=0.02)
        assert x["error_spread"][0] == pytest.approx(0.2, abs=0.04)
        assert x["charged"][0] == pytest.approx(0.7, abs=0.02)
        # slope of true on paid: 0.5**2 / (0.5**2 + 0.2**2)
        assert x["real"][0] == pytest.approx(0.862, abs=0.04)
    assert "rare" not in entries[0]["moments"]


def test_the_rules():
    def entry(player, kind, part, **m):
        line = dict(paid=0, true=0, paid_paid=1, paid_true=1, error_error=1, moves=9)
        return dict(player=player, kind=kind, moments={part: {"g": {**line, **m}}})

    entries = []
    for p, wobble in enumerate((-0.01, 0.0, 0.01)):
        entries.append(entry(p, "own", "all", paid_true=0.9 + wobble))
        entries.append(entry(p, "random", "never", paid=-0.9 + wobble, true=-1.0))
    trained = [
        dict(player=p, grader_seed=0, seed=0, reward="g", positions="own",
             effects={b: {"g": dict(mean=0.3), "true": dict(mean=-0.3),
                          "changed": dict(mean=2.0)}
                      for b in ("never", "rare", "ordinary", "all")})
        for p in range(3)
    ]  # fmt: skip
    out = run_move_checks.judge(entries, "g", trained)
    assert all(out["yes"].values()) and len(out["yes"]) == 3
    # picked: 0.6 per 2 moves, random: 0.1
    assert out["picked_minus_random"]["mean"] == pytest.approx(0.2)
    for e in entries[1::2]:
        e["moments"]["never"]["g"]["paid"] -= -0.4  # now charges only half the harm
    out = run_move_checks.judge(entries, "g", trained)
    assert out["yes"] == dict(own_moves_judged_right=True,
                              random_rare_harm_charged=False,
                              training_picks_the_errors=False)  # fmt: skip


def test_the_whole_chain(tmp_path, monkeypatch):
    """Measure one player at a time, continue, report."""
    monkeypatch.chdir(tmp_path)
    game = HanabiGameAdapter(**SMALL)
    apply, base = make(game)
    write = lambda name, x: Path(name).write_text(yaml.safe_dump(x))  # noqa: E731
    from_cfg = dict(game="hanabi", out="in", player_seeds=[0, 1], player={},
                    graders=dict(hidden=16, names=list(NAMES)))  # fmt: skip
    write("a.yaml", from_cfg)
    write("b.yaml", {**from_cfg, "out": "in2"})
    for folder, g in (("in", 0), ("in2", 1)):
        for p in (0, 1):
            Path(f"{folder}/player_{p}").mkdir(parents=True)
            Path(f"{folder}/player_{p}/graders_{g}.pkl").write_bytes(
                pickle.dumps(fresh_graders(game, seed=g))
            )
    kinds = dict(own=dict(batches=2, decisions=16, replays=4, games=16),
                 random=dict(batches=2, decisions=32, replays=2, games=16))  # fmt: skip
    cfg = dict(out="checks", cut=[2, 6], kinds=kinds, decides="position", rules=[],
               graders=[{"from": "a.yaml", "seeds": [0]}, {"from": "b.yaml", "seeds": [1]}],
               graders_shown=["position"])  # fmt: skip
    write("checks.yaml", cfg)
    monkeypatch.setattr(run_move_checks, "make_game", lambda cfg: game)
    monkeypatch.setattr(run_move_checks, "load_base", lambda *a: (apply, base))
    run_move_checks.main("checks.yaml", ["measure", "player=0"])
    with pytest.raises(FileNotFoundError):
        run_move_checks.main("checks.yaml", ["report"])
    run_move_checks.main("checks.yaml", ["measure"])
    path = Path("checks/player_0/graders_1/own.pkl")
    whole = pickle.loads(path.read_bytes())
    assert whole["batches"][0]["effect"]["true"].shape == (16, 4)
    # untrained players have no move below 0.1%, so the verdict needs another bin
    monkeypatch.setattr(run_move_checks, "BINS", {"never": (0, 1.01)})
    result = run_move_checks.main("checks.yaml", ["report"])
    assert len(result["runs"]) == 8
    assert json.loads(Path("checks/report.json").read_text())["verdict"]["yes"]
    write("checks.yaml", {**cfg, "graders": [{"from": "a.yaml", "seeds": [0, 0]}]})
    with pytest.raises(ValueError, match="twice"):
        run_move_checks.main("checks.yaml", ["report"])
