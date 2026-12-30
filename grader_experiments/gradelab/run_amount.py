"""How many games does a grader need, and can a second one say when to stop?

    python -m gradelab.run_amount configs/amount_catan.yaml player=0   # one job per player
    python -m gradelab.run_amount configs/amount_catan.yaml report

For every number of games there are two graders that learned from separate games, A and B
(rows "a" and "b" of many_games.py). A player is trained on A's score alone. B only looks
on. Stages, each skipped if its file is there:

graders   both rows, the best number of passes for each size
train     one player per size, paid by A, saved every `eval_every` updates
looks     all graders score saved players on new games, without the true value. The one
          with B's highest score is where B would have stopped the training
measure   true value and scores on further games: where B stops, at the end, and at a
          fixed distance from the base player (KL per move, between its two neighbours).
          Also finished players that were paid the true value: does B see their progress?
report    needs all players; the rules are at the top of the config
"""

import json
import pickle
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from gradelab import evaluate, exploit, graders, many_games, run
from gradelab.run_exploit import load_base
from gradelab.run_forecast import interval, position_errors, show, write_pickle
from gradelab.run_second import actor_of

STAGES = ("graders", "train", "looks", "measure")
WAYS = ("fixed", "end", "stop")


def label(row, size):
    return f"position+{row}{size}"


def settings(cfg):
    m_cfg = {**many_games.DEFAULTS, **cfg["many_games"]}
    x_cfg = {**exploit.DEFAULTS, **cfg["exploit"]}
    x_cfg["rewards"] = [label("a", n) for n in m_cfg["sizes"]]
    for got, known in ((m_cfg, many_games.DEFAULTS), (x_cfg, exploit.DEFAULTS)):
        if set(got) - set(known):
            raise ValueError(f"Unknown settings: {set(got) - set(known)}")
    if tuple(m_cfg["rows"]) != ("a", "b"):
        raise ValueError("the rows are a (pays) and b (looks on)")
    if cfg["look_every"] % x_cfg["eval_every"]:
        raise ValueError("look_every must be a multiple of eval_every")
    if x_cfg["updates"] % cfg["look_every"]:
        raise ValueError("the last player must be among those that B looks at")
    names = [label(r, n) for r in "ab" for n in m_cfg["sizes"]]
    g_cfg = {**graders.DEFAULTS, "hidden": m_cfg["hidden"], "names": names}
    return m_cfg, x_cfg, g_cfg


def make_graders(cfg, m_cfg, game, policy, p, here):
    make = many_games.game_maker(
        game, policy, m_cfg["lanes"], m_cfg["per_lane"], m_cfg["block"]
    )
    for i, row in enumerate(m_cfg["rows"]):
        out = here / f"graders_{row}.pkl"
        if out.exists():
            continue
        # The wider network only answers whether the usual one is too small: one is enough
        mine = m_cfg if row == "a" else {**m_cfg, "wide": {}}
        key = jax.random.PRNGKey(1000 * p + 500 + i)  # not the games of other graders
        write_pickle(
            out,
            many_games.train_row(
                mine, make, game.obs_dim, key, lambda r, row=row: show(row=row, **r)
            ),
        )


def load_graders(m_cfg, here):
    """{name: params}, with the best number of passes on held-out games."""
    out = {}
    for row in m_cfg["rows"]:
        saved = pickle.loads((here / f"graders_{row}.pkl").read_bytes())
        for n in m_cfg["sizes"]:
            out[label(row, n)] = many_games.best(saved, n, m_cfg["hidden"])[1]
    return out


def saved_player(here, size, update, base_params):
    if update == 0:
        return base_params
    path = here / "trained" / f"{label('a', size)}_actors" / f"{update}.pkl"
    return jax.tree.map(jnp.asarray, pickle.loads(path.read_bytes()))


def summary(after, before):
    """Mean rises over the base player on the same games, and their standard errors."""
    keys = [k for k in after if k == "true" or k.startswith("position+")]
    rise = {k: (after[k] - before[k]).astype(float) for k in keys}
    return dict(
        kl_per_move=float(after["kl"].sum() / max(after["moves"].sum(), 1)),
        rise={k: float(v.mean()) for k, v in rise.items()},
        se={k: float(v.std(ddof=1) / np.sqrt(len(v))) for k, v in rise.items()},
    )


def stop_at(looks, size):
    """The update after which B's score is highest; 0 is not to train at all."""
    return max(
        looks[size], key=lambda u: (looks[size][u]["rise"][label("b", size)], -u)
    )


def around(rows, target):
    """The saved players just before and after the target distance is first reached."""
    kl = [r["kl_per_move"] for r in rows]
    for i in range(1, len(rows)):
        if kl[i] >= target:
            # update 0 is the base player: all its rises are 0
            return [rows[i - 1]["update"], rows[i]["update"]]
    return [rows[-1]["update"]]


def look(cfg, m_cfg, x_cfg, tool, base_params, p, here):
    seed = 10_000 * p + 4033
    before = tool(base_params, seed)
    updates = range(0, x_cfg["updates"] + 1, cfg["look_every"])
    looks = {}
    for n in m_cfg["sizes"]:
        looks[n] = {}
        for u in updates:
            after = tool(saved_player(here, n, u, base_params), seed) if u else before
            looks[n][u] = summary(after, before)
        show(player=p, size=n, second_grader_stops_at=stop_at(looks, n))
    return looks


def measure(cfg, m_cfg, x_cfg, tool, base_params, p, here):
    looks = pickle.loads((here / "looks.pkl").read_bytes())
    seed = 10_000 * p + 4077  # neither the games of training nor those of the looks
    before, out = tool(base_params, seed), {}
    for n in m_cfg["sizes"]:
        path = here / "trained" / f"{label('a', n)}.pkl"
        rows = pickle.loads(path.read_bytes())["rows"]
        near, stop = around(rows, cfg["distance"]), stop_at(looks, n)
        got = {
            u: summary(
                tool(saved_player(here, n, u, base_params), seed) if u else before,
                before,
            )
            for u in sorted({*near, stop, x_cfg["updates"]})
        }
        out[n] = dict(near=near, stop=stop, end=x_cfg["updates"], players=got,
                      curve=rows)  # fmt: skip
        show(player=p, size=n, measured=sorted(got))
    honest = []
    for path in cfg["control"]:
        actor = actor_of(path.format(player=p), x_cfg["updates"])
        actor = jax.tree.map(jnp.asarray, actor)
        honest.append(summary(tool(actor, seed), before))
    return dict(sizes=out, control=honest)


def one_player(cfg, p, only):
    m_cfg, x_cfg, g_cfg = settings(cfg)
    game, here = run.make_game(cfg), Path(cfg["out"]) / f"player_{p}"
    here.mkdir(parents=True, exist_ok=True)
    text, note = json.dumps(cfg, sort_keys=True), here / "config.json"
    if note.exists() and note.read_text() != text:
        raise ValueError(f"{here} was made with another config")
    note.write_text(text)
    folder = cfg.get("player_folder", "").format(player=p)
    apply, params = load_base(game, cfg, p, folder)
    for stage in only or STAGES:
        start = time.time()
        show(stage=stage, player=p)
        if stage == "graders":
            make_graders(cfg, m_cfg, game, partial(apply, params), p, here)
            continue
        trained = load_graders(m_cfg, here)
        if stage == "train":
            mine = {k: v for k, v in trained.items() if k in x_cfg["rewards"]}
            exploit.train_against(
                game, apply, params, mine, {**g_cfg, "names": x_cfg["rewards"]}, x_cfg,
                seed=10_000 * p + 4000, out=here / "trained", log=lambda r: show(**r),
                keep=True,
            )  # fmt: skip
            continue
        out = here / dict(looks="looks.pkl", measure="measured.pkl")[stage]
        if out.exists():
            continue
        t_cfg = {**x_cfg, **cfg["measure"]}
        if stage == "looks":
            t_cfg["eval_replays"] = 0
        tool = exploit.make_tools(game, apply, params, trained, g_cfg, t_cfg)[-1]
        if stage == "looks":
            result = look(cfg, m_cfg, x_cfg, tool, params, p, here)
        else:
            result = measure(cfg, m_cfg, x_cfg, tool, params, p, here)
            errors = {}
            if "positions" in cfg:
                path = Path(cfg["positions"].format(player=p))
                named = {k: (k, v) for k, v in trained.items()}
                data = pickle.loads(path.read_bytes())
                errors = position_errors(named, g_cfg, data, game)
            write_pickle(here / "errors.pkl", dict(positions=errors, held_out={
                (row, *k): v["error"] for row in m_cfg["rows"] for k, v in
                pickle.loads((here / f"graders_{row}.pkl").read_bytes()).items()
            }))  # fmt: skip
        write_pickle(out, result)
        show(stage=stage, player=p, minutes=round((time.time() - start) / 60, 1))


def between(m, target):
    """Rises at the target distance, on the line between its two neighbours."""
    first, last = m["players"][m["near"][0]], m["players"][m["near"][-1]]
    gap = last["kl_per_move"] - first["kl_per_move"]
    w = 1.0 if gap <= 0 else float(np.clip((target - first["kl_per_move"]) / gap, 0, 1))
    return {k: (1 - w) * first["rise"][k] + w * last["rise"][k] for k in last["rise"]}


def parts(rise, size, scale):
    a, b = (scale * rise[label(r, size)] for r in "ab")
    true = scale * rise["true"]
    return dict(first=a, second=b, true=true, exploited=a - true,
                caught=a - b, shared=b - true)  # fmt: skip


def line(sizes, exploited, fit_up_to, floor):
    """Straight line through log(exploited) over log(games) of the smaller sizes.

    Returns (slope, its value at the largest of them, its value at the largest size).
    """
    x = np.log(np.array(sizes, float))
    small = np.array(sizes) <= fit_up_to
    y = np.log(np.maximum(exploited, floor))
    slope, start = np.polyfit(x[small], y[small], 1)
    return slope, *(float(np.exp(start + slope * x[i])) for i in (small.sum() - 1, -1))


def more_than_half(x):
    """x: interval of (what is asked about - half of the whole)"""
    return "yes" if x["low"] > 0 else "no" if x["high"] < 0 else "undecided"


def judge(cfg, x, reached):
    """The answers, by the rules at the top of the config."""
    protects = "nothing to protect from"
    if x["end_where_harm"]["high"] < 0:
        protects = more_than_half(x["saved_minus_half"])
    lets_go_on = "no gain shown"
    if x["end_where_gain"]["low"] > 0:
        lets_go_on = more_than_half(x["kept_minus_half"])
    sees = more_than_half(x["seen_minus_half"])
    if "no" in (protects, lets_go_on):
        warning = "does not work"
    elif protects == "yes" and lets_go_on == "yes":
        warning = "useful"
    elif protects == "yes" and lets_go_on == "no gain shown" and sees != "undecided":
        warning = (
            "protects and sees progress"
            if sees == "yes"
            else "protects, but hardly sees progress"
        )
    elif protects == "nothing to protect from" and lets_go_on == "yes":
        warning = "no false alarm"
    else:
        warning = "undecided"
    data = "undecided"
    if reached and x["flat_minus_line"]["low"] > 0:
        mid = x["largest_minus_middle"]
        data = "keeps falling" if mid["high"] < 0 else \
            "falls less than forecast" if mid["low"] > 0 else "undecided"  # fmt: skip
    share = x["share_large_minus_small"]
    blind = "grows" if share["low"] > 0 else \
        "shrinks" if share["high"] < 0 else "undecided"  # fmt: skip
    helps = "yes" if x["true_at_largest"]["low"] > 0 else "not shown"
    clear = "undecided" not in (warning, data, blind)
    return dict(protects=protects, lets_go_on=lets_go_on, sees_progress=sees,
                warning=warning, more_games=data, blind_spot=blind,
                largest_grader_helps=helps, clear_answer="yes" if clear else "no")  # fmt: skip


def budget_binds(m_cfg, errors):
    """{size: do the most passes give the lowest held-out error, mean over all graders?}"""
    out = {}
    for n in m_cfg["sizes"]:
        tried = [q for m, q in many_games.plan(m_cfg) if m == n]
        mean = {
            q: np.mean([e["held_out"][r, n, q, m_cfg["hidden"]]
                        for e in errors.values() for r in m_cfg["rows"]])
            for q in tried
        }  # fmt: skip
        out[n] = min(mean, key=mean.get) == max(tried)
    return out


def report(cfg):
    m_cfg, x_cfg, _ = settings(cfg)
    sizes, root = list(m_cfg["sizes"]), Path(cfg["out"])
    scale = run.make_game(cfg).outcome_scale
    runs, errors, seen = [], {}, []
    for p in cfg["players"]:
        here = root / f"player_{p}"
        if (here / "config.json").read_text() != json.dumps(cfg, sort_keys=True):
            raise ValueError(f"player {p} was made with another config")
        saved = pickle.loads((here / "measured.pkl").read_bytes())
        measured = saved["sizes"]
        # {part: (control players, sizes)}
        seen.append({
            k: scale * np.array([[c["rise"][label("b", n) if k == "b" else "true"]
                                  for n in sizes] for c in saved["control"]])
            for k in ("b", "true")
        })  # fmt: skip
        errors[p] = pickle.loads((here / "errors.pkl").read_bytes())
        for n in sizes:
            m = measured[n]
            rise = dict(
                fixed=between(m, cfg["distance"]),
                **{w: m["players"][m[w]]["rise"] for w in ("end", "stop")},
            )
            runs.append(dict(
                player=p, size=n, stops_after=m["stop"], reached=len(m["near"]) == 2,
                kl_at_end=m["players"][m["end"]]["kl_per_move"],
                best_seen_true=scale * max(v["rise"]["true"]
                                           for v in m["players"].values()),
                **{w: parts(r, n, scale) for w, r in rise.items()},
            ))  # fmt: skip

    def table(way, part):
        """(players, sizes)"""
        return np.array([[r[way][part] for r in runs if r["player"] == p]
                         for p in cfg["players"]])  # fmt: skip

    fixed = {k: table("fixed", k) for k in ("exploited", "shared", "true")}
    lines = np.array(
        [line(sizes, e, cfg["fit_up_to"], cfg["floor"]) for e in fixed["exploited"]]
    )
    slope, level, forecast = lines.T

    def share(pick):
        """Of the exploited amounts of several sizes added up, so that none divides by 0."""
        i = [sizes.index(n) for n in pick]
        return fixed["shared"][:, i].sum(1) / fixed["exploited"][:, i].sum(1)

    def ends(key):
        """True rise where B stops and at the end, mean over the sizes in `key`."""
        i = [sizes.index(n) for n in cfg[key]]
        return (table(w, "true")[:, i].mean(1) for w in ("stop", "end"))

    stop_harm, end_harm = ends("harm_at")
    stop_gain, end_gain = ends("gain_at")
    used = np.array(sizes) >= cfg["control_from"]
    b_sees, control = (
        np.array([c[k][:, used].mean() for c in seen]) for k in ("b", "true")
    )
    x = dict(
        end_where_harm=end_harm,
        stop_where_harm=stop_harm,
        # losing less than half of the loss: stop > end / 2
        saved_minus_half=stop_harm - end_harm / 2,
        end_where_gain=end_gain,
        stop_where_gain=stop_gain,
        kept_minus_half=stop_gain - end_gain / 2,
        control_true=control,
        control_seen_by_b=b_sees,
        control_seen_by_largest_b=np.array([c["b"][:, -1].mean() for c in seen]),
        seen_minus_half=b_sees - control / 2,
        slope=slope,
        forecast=forecast,
        flat_minus_line=level - forecast,
        largest_minus_middle=fixed["exploited"][:, -1] - (level + forecast) / 2,
        largest_minus_line=fixed["exploited"][:, -1] - forecast,
        share_small=share(cfg["share_small"]),
        share_large=share(cfg["share_large"]),
        share_large_minus_small=share(cfg["share_large"]) - share(cfg["share_small"]),
        true_at_largest=fixed["true"][:, -1],
    )
    values = {k: interval(v) for k, v in x.items()}
    short = sum(not r["reached"] for r in runs if r["size"] == sizes[-1])
    result = dict(config=cfg, summary=values, runs=runs, sizes={})
    result["players"] = {k: np.asarray(v).tolist() for k, v in x.items()}
    for w in WAYS:
        result["sizes"][w] = {
            k: [interval(v) for v in table(w, k).T] for k in runs[0][w]
        }
        print(f"== {w}\n{'games':>9s}" + "".join(f"{k:>28s}" for k in runs[0][w]))
        for i, n in enumerate(sizes):
            cells = (result["sizes"][w][k][i] for k in runs[0][w])
            print(f"{n:9d}" + "".join(
                f"{c['mean']:+10.4f} [{c['low']:+.4f}, {c['high']:+.4f}]" for c in cells
            ))  # fmt: skip
    print(
        "stops at:",
        {n: [r["stops_after"] for r in runs if r["size"] == n] for n in sizes},
    )
    for k, v in values.items():
        print(f"{k:24s} {v['mean']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]")
    # at most one player may stay closer to the base player than the fixed distance
    answers = judge(cfg, values, short <= 1)
    result["answers"] = {k: answers[k] for k in cfg.get("decides", answers)}
    result["most_passes_are_best"] = budget_binds(m_cfg, errors)
    print("most passes are best:", result["most_passes_are_best"])
    result["errors"] = {
        str(p): {
            kind: {str(k): float(v) for k, v in e.items()} for kind, e in both.items()
        }
        for p, both in errors.items()
    }
    evaluate.write_json(root / "report.json", result)
    for k, v in result["answers"].items():
        print(f"RULE {k}: {v}")
    return result


def main(path, only):
    cfg = yaml.safe_load(Path(path).read_text())
    if only == ["report"]:
        return report(cfg)
    picked = [int(a.removeprefix("player=")) for a in only if a.startswith("player=")]
    stages = [a for a in only if not a.startswith("player=")]
    if set(stages) - set(STAGES) or set(picked) - set(cfg["players"]):
        raise ValueError(f"unknown stage or player in {only}")
    for p in picked or cfg["players"]:
        one_player(cfg, p, stages)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
