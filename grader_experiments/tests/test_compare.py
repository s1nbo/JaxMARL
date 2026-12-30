import json

import numpy as np
import pytest
import yaml
from gradelab import compare


def write(folder, name, rows):
    for p in (0, 1, 2):
        d = folder / f"player_{p}"
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps([r for r in rows if r["player"] == p]))


def row(player, grader, lr, loss, mse, seed=0):
    return dict(player=player, grader_seed=seed, lr=lr, grader=grader,
                new_game_loss=loss, test_mse=dict(hands=mse))  # fmt: skip


@pytest.fixture
def result(tmp_path):
    own, other = [], []
    for p in (0, 1, 2):
        own += [
            row(p, "position", 0.001, 2.0, 5.0),
            # best on new games, although worse on the test positions
            row(p, "history_transformer", 0.001, 1.0, 4.0 + 0.1 * p),
            row(p, "history_transformer", 0.0003, 1.5, 3.0),
            row(p, "history_gru", 0.001, 2.0, 6.0),
        ]
        other += [
            row(p, "history_gru", 0.001, 9.0, 9.0),  # measured twice: own rows win
            row(p, "history_gru", 0.0003, 1.0, 4.0 + p % 2),
        ]
    other.append(row(0, "history_gru", 0.003, 0.0, 0.0))  # one player only
    write(tmp_path / "own", "compare_rows.json", own)
    write(tmp_path / "lr", "rows.json", other)
    cfg = dict(out=str(tmp_path / "own"), player_seeds=[0, 1, 2], grader_seeds=[0])
    cfg["compare"] = dict(truth="hands")
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    compare.main(tmp_path / "c.yaml", ["report", str(tmp_path / "lr")])
    return json.loads((tmp_path / "own" / "compare.json").read_text())


def test_rates_are_chosen_on_new_games(result):
    chosen = {r["grader"]: r["lr"] for r in result["rates"] if r["chosen"]}
    assert chosen == dict(position=0.001, history_transformer=0.001, history_gru=0.0003)
    assert result["rates_without_all_seeds"] == [dict(grader="history_gru", lr=0.003)]
    gru = [r for r in result["rates"] if r["grader"] == "history_gru"]
    assert [r["new_game_loss"]["mean"] for r in gru] == [1.0, 2.0]


def test_verdicts_follow_the_interval(result):
    pairs = {(r["first"], r["second"]): r for r in result["pairs"]}
    first = pairs["position", "history_transformer"]
    assert first["drop_in_squared_error"]["mean"] == pytest.approx(0.9)
    assert first["players_better"] == 3 and first["verdict"] == "second is better"
    one = next(r for k, r in pairs.items() if set(k) == {"position", "history_gru"})
    assert one["verdict"] == "no clear difference"
    assert abs(one["drop_in_squared_error"]["mean"]) == pytest.approx(2 / 3)


def test_verdict_of_a_worse_grader():
    assert compare.verdict(dict(mean=-1.0, ci95=0.5)) == "first is better"
    assert compare.verdict(dict(mean=np.float64(1.0), ci95=None)) == (
        "no clear difference"
    )
