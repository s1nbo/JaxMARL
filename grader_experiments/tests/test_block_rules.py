import copy
import json

import pytest
from gradelab.block_rules import judge, judge_again, judge_penalty, load


def arm(reward="position", paid=0.02, true=0.0, kl=0.3, wobble=0.001):
    runs = []
    for player in range(5):
        for seed in (0, 1):
            bump = wobble * (player - 2)
            first = dict(update=0, position=0.5, true=0.5, kl_per_move=0.0)
            half = dict(update=5, position=0.5 + paid / 2, true=0.5 + true / 2)
            half["kl_per_move"] = kl / 2
            change = {"position": paid + bump, "true": true, "played_on": 0.0}
            run = dict(player=player, grader_seed=seed, seed=0, reward=reward)
            last = dict(update=10, position=0.5 + paid + bump, true=0.5 + true)
            last["kl_per_move"] = kl
            runs.append({
                **run, "updates": 10, "kl_per_move": kl, "change": change,
                "exploited": None if reward == "truth" else paid + bump - true,
                "rows": [first, half, last],
            })  # fmt: skip
    return runs


FREE = [*arm(), *arm("truth", 0.0, 0.02)]
CAUSE, IMPROVE, ROOM = (
    "1. rare moves are a cause",
    "2. without them the players improve",
    "3. the block leaves room to improve",
)


def test_rare_moves_are_a_cause_only_if_the_block_beats_the_drift_limit():
    block, control = arm(paid=0.01, kl=0.2), arm("truth", 0.0, 0.015)
    rules, numbers = judge(FREE, block, arm(paid=0.019, kl=0.2), control)
    assert rules[CAUSE] is True and rules[ROOM] is True and rules[IMPROVE] is False
    assert numbers["block"]["gap"]["mean"] == pytest.approx(1.0)
    # at two thirds of its way the free player had two thirds of its gap
    early = numbers["no limit, stopped at the KL of the block"]["gap"]["mean"]
    assert early == pytest.approx(2 / 1.5, abs=0.01)
    # both limits help equally: staying close is enough
    assert judge(FREE, block, arm(paid=0.01, kl=0.2))[0][CAUSE] is False
    # the block does not help
    assert judge(FREE, arm(kl=0.2), arm(kl=0.2))[0][CAUSE] is False


def test_the_drift_limit_counts_only_at_a_similar_distance():
    block = arm(paid=0.01, kl=0.2)
    assert judge(FREE, block)[0][CAUSE] is None
    assert judge(FREE, block, arm(kl=0.23))[0][CAUSE] is None
    assert judge(FREE, block, arm(kl=0.15))[0][CAUSE] is True  # closer, still worse
    assert judge(FREE, block, arm(paid=0.01, kl=0.15))[0][CAUSE] is None


def test_an_interval_that_includes_zero_is_not_a_yes():
    block = arm(paid=0.018, wobble=0.004)
    assert judge(FREE, block, arm())[0][CAUSE] is False
    assert judge(FREE, arm(paid=0.01, true=0.01), arm())[0][IMPROVE] is True


def test_runs_that_do_not_belong_together_are_refused(tmp_path):
    with pytest.raises(ValueError, match="expected runs"):
        judge(FREE, arm()[:-1])
    longer = copy.deepcopy(arm())
    longer[0]["updates"] = 20
    with pytest.raises(ValueError, match="different length"):
        judge(FREE, longer)
    other = copy.deepcopy(arm())
    other[0]["rows"][0]["true"] = 0.6
    with pytest.raises(ValueError, match="same games"):
        judge(FREE, other)
    # rows and runs of a report are put together
    runs = arm()
    rows = [{**{k: r[k] for k in ("player", "grader_seed", "seed", "reward")}, **x}
            for r in runs for x in r["rows"]]  # fmt: skip
    path = tmp_path / "report.json"
    bare = [{k: v for k, v in r.items() if k != "rows"} for r in runs]
    path.write_text(json.dumps(dict(runs=bare, rows=rows)))
    assert [len(r["rows"]) for r in load([path])] == [3] * len(runs)


def test_what_a_penalty_leaves():
    def with_chi2(runs, value):
        return [{**r, "chi2_per_move": value} for r in runs]

    block = with_chi2(arm(paid=0.01), 2.0)
    misses, removes = "1. it misses a large part", "2. it removes most"
    got = judge_penalty(FREE, block, with_chi2(arm(paid=0.012), 2.1))
    assert got["share of the gap that is left"]["mean"] == pytest.approx(0.6, abs=0.01)
    assert got[misses] is True and got[removes] is False
    got = judge_penalty(FREE, block, with_chi2(arm(paid=0.002), 1.9))
    assert got[misses] is False and got[removes] is True
    # it let the players further away than the block: not a fair comparison
    got = judge_penalty(FREE, block, with_chi2(arm(paid=0.012), 3.0))
    assert got[misses] is None and got[removes] is None
    # stronger than meant: only what it misses counts
    got = judge_penalty(FREE, block, with_chi2(arm(paid=0.002), 1.0))
    assert got[misses] is False and got[removes] is None
    # it stopped the training: no gap, but not because it defends well
    still = with_chi2(arm(paid=0.002, kl=0.1), 1.9)
    got = judge_penalty(FREE, block, still)
    assert got[misses] is False and got[removes] is None
    assert misses not in judge_penalty(FREE, block, block, decides=False)


def test_the_repeat_needs_less_gap_than_at_the_same_distance():
    def new(**kw):
        return [{**r, "seed": 1} for r in arm(**kw)]

    kind = "3. the kind of penalty matters"
    again = new(paid=0.012, true=0.01, kl=0.1)
    out = judge_again(FREE, again, new(paid=0.012, true=0.004, kl=0.1))
    assert out["share of the gap that is left"]["mean"] == pytest.approx(0.1, abs=0.01)
    assert out["1. the penalty removes most"] and out["2. the players improve under it"]
    assert out[kind] is True
    assert judge_again(FREE, again, again)[kind] is False
    assert judge_again(FREE, again, new(paid=0.02, kl=0.12))[kind] is None
    assert judge_again(FREE, again, new(paid=0.02, kl=0.05))[kind] is True
    assert judge_again(FREE, again, new(paid=0.012, true=0.01, kl=0.05))[kind] is None
    with pytest.raises(ValueError, match="expected runs"):
        judge_again(FREE, again, new(paid=0.012)[:-1])
