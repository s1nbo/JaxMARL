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

A config with `repeat: N` uses other games and starting weights than the run without it. With
`first: CONFIG` it is also reported together with that finished run, and that run's graders
(rows c and d here) score the new players as further judges.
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
# settings that say what is asked, not what is run
ASKED = ("harm_at", "gain_at", "control_from", "distance", "fit_up_to", "floor",
         "share_small", "share_large", "break_even_from")  # fmt: skip
T9875 = {2: 25.4517, 5: 3.4954}  # two-sided 97.5%, by number of players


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
        # not the games of other graders, nor those of another repeat
        key = jax.random.PRNGKey(1000 * p + 500 + 10 * cfg.get("repeat", 0) + i)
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


def other_judges(cfg, p):
    """The graders of the first run, as rows c and d. They only score."""
    if "first" not in cfg:
        return {}
    first = yaml.safe_load(Path(cfg["first"]).read_text())
    m_cfg, _, _ = settings(first)
    old = load_graders(m_cfg, Path(first["out"]) / f"player_{p}")
    return {
        label(new, n): old[label(row, n)]
        for row, new in (("a", "c"), ("b", "d"))
        for n in m_cfg["sizes"]
    }


def seed_of(cfg, p, use):
    """Seeds of the players' training, the looks and the last measurement."""
    if not 0 <= cfg.get("repeat", 0) < 10:
        raise ValueError("repeat must lie between 0 and 9")
    base = dict(train=4000, looks=4033, measure=4077)[use]
    return 10_000 * p + base + 100 * cfg.get("repeat", 0)


def saved_player(here, size, update, base_params):
    if update == 0:
        return base_params
    path = here / "trained" / f"{label('a', size)}_actors" / f"{update}.pkl"
    return jax.tree.map(jnp.asarray, pickle.loads(path.read_bytes()))


def summary(after, before):
    """Mean rises over the base player on the same games, and their standard errors.

    "true": the base player finishes the game. "played_on": the trained player does.
    """
    keys = [k for k in after if k in ("true", "played_on") or k.startswith("position+")]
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
    seed = seed_of(cfg, p, "looks")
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
    seed = seed_of(
        cfg, p, "measure"
    )  # neither the games of training nor those of the looks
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
                seed=seed_of(cfg, p, "train"), out=here / "trained", log=lambda r: show(**r),
                keep=True,
            )  # fmt: skip
            continue
        out = here / dict(looks="looks.pkl", measure="measured.pkl")[stage]
        if out.exists():
            continue
        t_cfg = {**x_cfg, **cfg["measure"]}
        if stage == "looks":
            t_cfg["eval_replays"] = 0
        else:
            t_cfg |= cfg.get("last_measure", {})
        judges = {**trained, **other_judges(cfg, p)}
        j_cfg = {**g_cfg, "names": list(judges)}
        tool = exploit.make_tools(game, apply, params, judges, j_cfg, t_cfg)[-1]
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


def wider(x):
    """The 97.5% interval over the players."""
    x = np.asarray(x, float)
    half = T9875[len(x)] * x.std(ddof=1) / np.sqrt(len(x))
    return dict(
        mean=float(x.mean()), low=float(x.mean() - half), high=float(x.mean() + half)
    )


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


def rival_errors(sizes, exploited, fit_up_to, floor):
    """How far three forecasts of the larger sizes are off, as mean |log(measured/said)|.

    All are fitted to the smaller sizes: the line with a free slope, the same with the slope
    -1/2 that theory gives for plain noise, and a floor plus noise, a + b / sqrt(games).
    """
    n, y = np.array(sizes, float), np.maximum(exploited, floor)
    small = n <= fit_up_to
    x, late = np.log(n), ~small
    slope, start = np.polyfit(x[small], np.log(y[small]), 1)
    half = np.mean(np.log(y[small]) + x[small] / 2)
    b, a = np.polyfit(n[small] ** -0.5, np.asarray(exploited)[small], 1)
    said = dict(
        line=np.exp(start + slope * x),
        half=np.exp(half - x / 2),
        plus_floor=np.maximum(a + b * n**-0.5, floor),
    )
    return {k: np.abs(np.log(y / v))[late].mean() for k, v in said.items()}


def break_even(sizes, true, fit_up_to):
    """log2(games) at which training starts to help: (forecast, measured), or nan.

    Forecast: where a straight line through the true rise of the smaller sizes reaches 0.
    Measured: where the rise first goes from below 0 to above, on the line in between.
    """
    x, true = np.log2(np.array(sizes, float)), np.asarray(true, float)
    small = np.array(sizes) <= fit_up_to
    slope, start = np.polyfit(x[small], true[small], 1)
    forecast = -start / slope if slope > 0 else np.nan
    up = np.flatnonzero((true[:-1] < 0) & (true[1:] >= 0))
    if not len(up):
        return forecast, np.nan
    i = up[0]
    way = -true[i] / (true[i + 1] - true[i])
    return forecast, x[i] + way * (x[i + 1] - x[i])


def judge_repeat(cfg, new, pooled, reached):
    """The answers of a repeat, by the rules at the top of its config."""
    off, mid = new["largest_minus_line"], new["largest_minus_middle"]
    near = cfg["forecast_margin"]
    forecast = "undecided"
    if mid["low"] > 0 or off["low"] > near or off["high"] < -near:
        forecast = "no"
    elif reached and mid["high"] < 0 and -near < off["low"] and off["high"] < near:
        forecast = "yes"
    rivals = [new[f"line_error_minus_{k}"] for k in ("half", "plus_floor")]
    beats = "yes" if all(r["high"] < 0 for r in rivals) else \
        "no" if any(r["low"] > 0 for r in rivals) else "undecided"  # fmt: skip
    harm, gain = new["end_where_harm"], new["end_where_gain"]
    turns = "yes" if harm["high"] < 0 and gain["low"] > 0 else \
        "no" if harm["low"] > 0 or gain["high"] < 0 else "undecided"  # fmt: skip
    old_words = judge(cfg, new, reached)
    share = pooled["share_large_minus_small"]
    blind = "grows" if share["low"] > 0 else \
        "shrinks" if share["high"] < 0 else "undecided"  # fmt: skip
    even, margin = new["break_even_off"], cfg["break_even_margin"]
    known = np.isfinite(even["mean"])  # not if a player never crosses 0
    even = "undecided" if not known else \
        "yes" if -margin < even["low"] and even["high"] < margin else \
        "no" if even["low"] > margin or even["high"] < -margin else "undecided"  # fmt: skip
    own = new["own_finish_where_gain"]
    own = "yes" if own["low"] > 0 else "no" if own["high"] < 0 else "undecided"
    return dict(forecast_holds=forecast, line_beats_rivals=beats,
                forecasts_break_even=even, turns_from_harm_to_gain=turns,
                protects=old_words["protects"], lets_go_on=old_words["lets_go_on"],
                blind_spot_both_runs=blind, trained_player_wins_more=own)  # fmt: skip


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


def collect(cfg):
    """All runs of the finished players: (runs, errors, what B says of the control)."""
    m_cfg, _, _ = settings(cfg)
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
            k: scale * np.array([[c["rise"].get(label("b", n) if k == "b" else k, np.nan)
                                  for n in sizes] for c in saved["control"]])
            for k in ("b", "true", "played_on")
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
            if "played_on" in rise["end"]:  # not kept in the first runs
                runs[-1]["own_finish"] = scale * rise["end"]["played_on"]
    return runs, errors, seen


def tables(cfg, runs):
    """table(way, part) -> (players, sizes)"""

    def table(way, part):
        return np.array([[r[way][part] for r in runs if r["player"] == p]
                         for p in cfg["players"]])  # fmt: skip

    return table


def numbers(cfg, runs, seen):
    """{name: one value per player} of all that the rules ask for."""
    sizes, table = list(settings(cfg)[0]["sizes"]), tables(cfg, runs)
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
    more = {}
    if "break_even_from" in cfg:
        found = [break_even(sizes, t, cfg["break_even_from"]) for t in fixed["true"]]
        said, measured = np.array(found).T
        more = dict(break_even_forecast=said, break_even_measured=measured,
                    break_even_off=said - measured)  # fmt: skip
        off = [rival_errors(sizes, e, cfg["fit_up_to"], cfg["floor"])
               for e in fixed["exploited"]]  # fmt: skip
        for k in ("half", "plus_floor"):
            more[f"line_error_minus_{k}"] = np.array([o["line"] - o[k] for o in off])
    if all("own_finish" in r for r in runs):
        own = [[r["own_finish"] for r in runs if r["size"] == n] for n in sizes]
        more |= {f"own_finish_{n}": np.array(v) for n, v in zip(sizes, own)}
        gain = [own[sizes.index(n)] for n in cfg["gain_at"]]
        more["own_finish_where_gain"] = np.mean(gain, 0)
        more["own_finish_control"] = np.array([c["played_on"].mean() for c in seen])
    return dict(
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
        **more,
    )


def report(cfg):
    m_cfg, _, _ = settings(cfg)
    sizes, root = list(m_cfg["sizes"]), Path(cfg["out"])
    runs, errors, seen = collect(cfg)
    table, x = tables(cfg, runs), numbers(cfg, runs, seen)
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
    if "first" in cfg:
        first = yaml.safe_load(Path(cfg["first"]).read_text())
        if first["players"] != cfg["players"] or sizes != first["many_games"]["sizes"]:
            raise ValueError("both runs need the same players and sizes")
        # the same questions to both runs, and each player counts once
        same = {k: cfg[k] for k in ASKED if k in cfg}
        old = numbers({**first, **same}, *collect(first)[::2])
        both = {k: (x[k] + old[k]) / 2 for k in x if k in old}
        pooled = {k: interval(v) for k, v in both.items()}
        # looked at for the second time: 97.5% instead of 95%
        pooled["share_large_minus_small"] = wider(both["share_large_minus_small"])
        result["both_runs"] = pooled
        result["first_run"] = {k: interval(v) for k, v in old.items()}
        print("== both runs together")
        for k, v in pooled.items():
            print(f"{k:24s} {v['mean']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]")
        answers = judge_repeat(cfg, values, pooled, short <= 1)
    else:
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
