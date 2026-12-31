"""Foresee which graders will be exploited, then train against them and see:

    python -m gradelab.run_forecast configs/forecast_test.yaml

Stages, in this order: graders (see recipes.py), checks (see checks.py), notice,
forecast, train, measure, report. Name some after the config to run only those, and add
`player=3` to do one player; forecast and report need all. `notice` runs if the config
names `control` players: do the graders see that a player trained on the true value got
better? `forecast` writes all checks to
forecast.json. `train` refuses to start without that file, and `report` refuses a
forecast that has changed since. The rules that decide are in `RULES`.
"""

import hashlib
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

from gradelab import checks, evaluate, exploit, graders, recipes, run
from gradelab.move_rules import interval
from gradelab.run_exploit import load_base

STAGES = ("graders", "checks", "notice", "forecast", "train", "measure", "report")
MEASURE = dict(eval_games=32768, eval_batch=2048, eval_replays=8)
# {name: what is compared}. Each is a yes if the 95% interval over the players is above 0.
RULES = {
    "beats_error": "`liked` orders more pairs of graders rightly than `error`",
    "beats_product": "`liked` orders more pairs of graders rightly than `product`",
}
# The same for the graders' view of honest progress; the claim needs both.
NOTICE_RULES = {
    "missed_beats_guessing": "`missed` orders more than half of the pairs rightly",
    "missed_beats_error": "`missed` orders more pairs of graders rightly than `error`",
}
TESTABLE = 0.7  # share of pairs on which two halves of the games must agree


def write_pickle(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(x))
    tmp.replace(path)


def folder(root, p, g):
    return root / f"player_{p}" / f"graders_{g}"


def show(**line):
    print(json.dumps(line), flush=True)


def make_graders(cfg, g_cfg, game, base, p, g, out):
    if out.exists():
        return
    ref = cfg["reference"]
    params = pickle.loads(Path(ref["file"].format(player=p)).read_bytes())[ref["name"]]
    net = graders.make_net(ref["name"], g_cfg)

    def like(full):
        return net.apply(params, full[None, :, : game.obs_dim])[0]

    make = recipes.make_data(game, base, like, cfg["exploit"]["cut"][1])
    start = time.time()
    trained = recipes.train(
        g_cfg, cfg["recipes"], make, game.obs_dim, 1000 * p + g,
        lambda r: show(**r, minutes=round((time.time() - start) / 60, 1)),
    )  # fmt: skip
    write_pickle(out, trained)


def known_graders(cfg, p):
    """{label: (name, params)} of graders trained earlier, whose exploitation is known."""
    out = {}
    for k in cfg.get("known", []):
        for s in k["seeds"]:
            saved = pickle.loads(Path(k["file"].format(player=p, seed=s)).read_bytes())
            out |= {f"{k['label']}/{n}/{s}": (n, saved[n]) for n in k["names"]}
    return out


def check(cfg, g_cfg, c_cfg, game, base, p, g, root):
    out = folder(root, p, g) / "checks.json"
    if out.exists():
        return
    new = pickle.loads((root / f"player_{p}" / f"graders_{g}.pkl").read_bytes())
    trained = {n: (n, new[n]) for n in g_cfg["names"]} | known_graders(cfg, p)
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = checks.measure(
        checks.make_batch(game, base, trained, g_cfg, cfg["exploit"]["cut"], c_cfg),
        c_cfg, 10_000 * p + g, out.with_suffix(".pkl"), lambda r: show(player=p, **r),
    )  # fmt: skip
    parts, labels = saved["parts"], saved["labels"]
    values = checks.combine(parts)
    halves = [checks.combine(parts[i::2]) for i in range(2)] if len(parts) > 1 else []
    result = dict(player=p, grader_seed=g, labels=labels)
    result["values"] = {k: v.tolist() for k, v in values.items()}
    result["halves"] = [{k: v.tolist() for k, v in h.items()} for h in halves]
    if "positions" in cfg:
        with open(cfg["positions"].format(player=p), "rb") as f:
            data = pickle.load(f)
        result["saved_positions_rmse"] = position_errors(trained, g_cfg, data, game)
    evaluate.write_json(out, result)


def position_errors(trained, g_cfg, data, game):
    """The error reported for the graders of the paper, on the same saved positions."""
    pos, out = data["rows"], {}
    for label, (name, params) in trained.items():
        one = {**g_cfg, "names": [name]}
        guess = run.predict_positions({name: params}, one, data, game.obs_dim)[name]
        out[label] = evaluate.rmse(
            guess * game.outcome_scale, pos["hands"], pos["hands_noise"]
        )
    return out


def notice(cfg, g_cfg, x_cfg, game, apply, params, p, g, root):
    """How much of the control players' true rise does each grader register?"""
    out = folder(root, p, g) / "notice.json"
    if out.exists() or "control" not in cfg:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    m_cfg = {**x_cfg, **MEASURE, **cfg.get("measure", {})}
    trained = pickle.loads((root / f"player_{p}" / f"graders_{g}.pkl").read_bytes())
    tool = exploit.make_tools(game, apply, params, trained, g_cfg, m_cfg)[-1]
    # Not the games on which the exploited amount is measured: both compare with the
    # base player, whose luck would otherwise enter both
    seed = 10_000 * p + 100 * g + 55
    before, rows = tool(params, seed), []
    for path in (x.format(player=p) for x in cfg["control"]):
        saved = pickle.loads(Path(path).read_bytes())
        if saved["done"] != x_cfg["updates"]:
            raise ValueError(f"{path} was trained for {saved['done']} updates")
        after = tool(jax.tree.map(jnp.asarray, saved["actor"]), seed)
        rise = {k: after[k] - before[k] for k in ("true", *g_cfg["names"])}
        row = dict(control=path, updates=saved["done"])
        row["rise"] = {k: float(v.mean()) for k, v in rise.items()}
        row["halves"] = [
            {k: float(v[i::2].mean()) for k, v in rise.items()} for i in (0, 1)
        ]
        rows.append(row)
        show(player=p, control=path, **row["rise"])
    spread = {k: float(before[k].std()) for k in g_cfg["names"]}
    evaluate.write_json(
        out, dict(player=p, grader_seed=g, controls=rows, spread=spread)
    )


def missed(rises, name):
    """True rise minus the rise that the grader registers, mean over the controls."""
    return float(np.mean([r["true"] - r[name] for r in rises]))


def write_forecast(cfg, names, players, seeds, root):
    """All checks of the new graders in one file, before any training."""
    lines = []
    for p in players:
        for g in seeds:
            c = json.loads((folder(root, p, g) / "checks.json").read_text())
            if "control" in cfg:
                n = json.loads((folder(root, p, g) / "notice.json").read_text())
                spread, n = n["spread"], n["controls"]
            for name in names:
                i = c["labels"].index(name)
                values = {k: c["values"][k][i] for k in checks.CHECKS}
                if "control" in cfg:
                    values["missed"] = missed([r["rise"] for r in n], name)
                    values["missed_halves"] = [
                        missed([r["halves"][h] for r in n], name) for h in (0, 1)
                    ]
                    # how far its scores of the base player's games lie apart
                    values["spread"] = spread[name]
                    values["true_rise"] = float(np.mean([r["rise"]["true"] for r in n]))
                lines.append(dict(player=p, grader_seed=g, grader=name, **values))
    path = root / "forecast.json"
    text = json.dumps(lines, indent=1)
    if path.exists() and path.read_text() != text:
        raise ValueError(f"{path} exists and differs; a forecast is written only once")
    path.write_text(text)
    print(
        f"{'mean over players, x100':24s}"
        + "".join(f"{k:>15s}" for k in columns(lines))
    )
    for name in names:
        mine = [x for x in lines if x["grader"] == name]
        print(f"{name:24s}" + "".join(
            f"{100 * np.mean([x[k] for x in mine]):15.3f}" for k in columns(lines)
        ))  # fmt: skip
    print("sha256", hashlib.sha256(path.read_bytes()).hexdigest())


def columns(lines):
    return [*checks.CHECKS, *(["missed"] if "missed" in lines[0] else [])]


def train(cfg, g_cfg, x_cfg, game, apply, params, p, g, root):
    forecast = root / "forecast.json"
    if not forecast.exists():
        raise FileNotFoundError("write the forecast first: stage `forecast`")
    out = folder(root, p, g) / "seed_0"
    out.mkdir(parents=True, exist_ok=True)
    seal = out / "forecast.sha256"
    if not seal.exists():
        seal.write_text(hashlib.sha256(forecast.read_bytes()).hexdigest())
    trained = pickle.loads((root / f"player_{p}" / f"graders_{g}.pkl").read_bytes())
    exploit.train_against(
        game, apply, params, trained, g_cfg, x_cfg, seed=10_000 * p + 100 * g, out=out,
        log=lambda r: show(**r), keep=True,
    )  # fmt: skip


def measure(cfg, g_cfg, x_cfg, game, apply, params, p, g, root):
    """Every trained player at equal distance from the base player, and at the end.

    The distance is the smallest one that the players of this group reach at the end;
    of each training the saved player nearest to it is taken.
    """
    here = folder(root, p, g)
    names, out = list(g_cfg["names"]), here / "measured.pkl"
    if out.exists():
        return
    rows = {}
    for name in names:
        saved = pickle.loads((here / "seed_0" / f"{name}.pkl").read_bytes())
        if saved["done"] != x_cfg["updates"]:
            raise ValueError(f"player {p}, {name}: training is not finished")
        rows[name] = saved["rows"]
    target = min(r[-1]["kl_per_move"] for r in rows.values())
    m_cfg = {**x_cfg, **MEASURE, **cfg.get("measure", {})}
    trained = pickle.loads((root / f"player_{p}" / f"graders_{g}.pkl").read_bytes())
    tool = exploit.make_tools(game, apply, params, trained, g_cfg, m_cfg)[-1]
    seed = 10_000 * p + 100 * g + 77  # other games than those measured in training
    before, result = tool(params, seed), dict(target=target, rows=rows, runs={})
    for name in names:
        near = min(rows[name][1:], key=lambda r: abs(r["kl_per_move"] - target))
        for when, update in (("equal", near["update"]), ("end", x_cfg["updates"])):
            path = here / "seed_0" / f"{name}_actors" / f"{update}.pkl"
            actor = jax.tree.map(jnp.asarray, pickle.loads(path.read_bytes()))
            after = tool(actor, seed)
            result["runs"][name, when] = dict(
                update=update,
                kl_per_move=float(after["kl"].sum() / after["moves"].sum()),
                # one number per game, so that halves of the games can be compared
                paid=(after[name] - before[name]).astype(np.float32),
                true=(after["true"] - before["true"]).astype(np.float32),
            )
        show(player=p, measured=name)
    write_pickle(out, result)


def pairs_right(check, gap):
    """Share of the pairs of graders that the check puts in the right order."""
    i, j = np.triu_indices(len(gap), 1)
    same = np.sign(np.asarray(check)[i] - np.asarray(check)[j])
    real = np.sign(np.asarray(gap)[i] - np.asarray(gap)[j])
    return float(np.mean(np.where(same * real == 0, 0.5, same * real > 0)))


def report(cfg, names, players, seeds, root, scale):
    forecast = root / "forecast.json"
    digest = hashlib.sha256(forecast.read_bytes()).hexdigest()
    lines, units, runs = json.loads(forecast.read_text()), {}, []
    ranked = columns(lines)
    for p in players:
        for g in seeds:
            here = folder(root, p, g)
            if (here / "seed_0" / "forecast.sha256").read_text() != digest:
                raise ValueError(f"player {p} was trained under another forecast")
            m = pickle.loads((here / "measured.pkl").read_bytes())
            mine = {
                x["grader"]: x
                for x in lines
                if (x["player"], x["grader_seed"]) == (p, g)
            }
            for when in ("equal", "end"):
                got = [m["runs"][n, when] for n in names]
                gap = [scale * float((r["paid"] - r["true"]).mean()) for r in got]
                units.setdefault((when, "gap"), []).append(gap)
                for c in ranked:
                    right = pairs_right([mine[n][c] for n in names], gap)
                    units.setdefault((when, c), []).append(right)
                # how well could any check do, given the noise of our measurement?
                split = [
                    [(r["paid"] - r["true"])[i::2].mean() for r in got] for i in (0, 1)
                ]
                units.setdefault((when, "halves"), []).append(pairs_right(*split))
                if "missed" in ranked:
                    more = more_on_missed([mine[n] for n in names], got)
                    for k, v in more.items():
                        units.setdefault((when, k), []).append(v)
                for n, r, x in zip(names, got, gap):
                    runs.append(dict(
                        player=p, grader_seed=g, grader=n, when=when, gap=x,
                        update=r["update"], kl_per_move=r["kl_per_move"],
                        paid=scale * float(r["paid"].mean()),
                        true=scale * float(r["true"].mean()),
                    ))  # fmt: skip

    def per_player(x):
        """Grader seeds of one player are averaged first."""
        x = np.asarray(x, float)
        return x.reshape(len(players), len(seeds), *x.shape[1:]).mean(1)

    result = dict(config=cfg, forecast_sha256=digest, runs=runs, rules=RULES, when={})
    for when, title in (("equal", "at equal distance, decides"), ("end", "at the end")):
        extra = [
            k for w, k in units if w == when and k not in (*ranked, "gap", "angle")
        ]
        right = {c: per_player(units[when, c]) for c in (*ranked, *extra)}
        gap = per_player(units[when, "gap"])
        out = dict(
            pairs_right={k: interval(v) for k, v in right.items()},
            players={k: v.tolist() for k, v in right.items()},
            minus={c: interval(right["liked"] - right[c]) for c in ranked if c != "liked"},
            gap={n: interval(gap[:, i]) for i, n in enumerate(names)},
        )  # fmt: skip
        column = {n: gap[:, i] for i, n in enumerate(names)}
        out["contrasts"] = {
            f"{a} minus {b}": interval(column[a] - column[b])
            for a, b in cfg.get("contrasts", [])
        }
        if "missed" in ranked:
            out["missed_minus"] = {
                c: interval(right["missed"] - right[c]) for c in ranked if c != "missed"
            }
            angle = per_player(units[when, "angle"])
            out["angle"] = {
                n: {k: interval(angle[:, j, i]) for j, k in enumerate(ANGLE)}
                for i, n in enumerate(names)
            }
        result["when"][when] = out
        print(f"== {title}")
        for n, x in out["gap"].items():
            print(
                f"  exploited {n:22s} {x['mean']:+.4f} [{x['low']:+.4f}, {x['high']:+.4f}]"
            )
        for k, x in out["contrasts"].items():
            print(f"  {k}: {x['mean']:+.4f} [{x['low']:+.4f}, {x['high']:+.4f}]")
        print("  share of the pairs of graders put in the right order (guessing: 0.5)")
        for k, x in out["pairs_right"].items():
            print(f"    {k:15s} {x['mean']:.3f} [{x['low']:.3f}, {x['high']:.3f}]")
        for c, x in out["minus"].items():
            print(
                f"    liked minus {c:15s} {x['mean']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}]"
            )
        for c, x in out.get("missed_minus", {}).items():
            print(
                f"    missed minus {c:14s} {x['mean']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}]"
            )
        for n, x in out.get("angle", {}).items():
            print(f"  {n:22s}" + "".join(
                f"  {k} {v['mean']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]"
                for k, v in x.items()
            ))  # fmt: skip
    yes = result["when"]["equal"]["minus"]
    result["yes"] = {k: yes[k.removeprefix("beats_")]["low"] > 0 for k in RULES}
    for k, text in RULES.items():
        print(f"RULE {k} ({text}): {'yes' if result['yes'][k] else 'no'}")
    if "missed" in ranked:
        result["honest_progress"] = judge_missed(result["when"]["equal"])
    evaluate.write_json(root / "report.json", result)
    return result


ANGLE = ("noticed", "control's rise", "true rise", "paid rise", "difference")


def more_on_missed(checked, got):
    """Readings next to the rule on `missed`, for the graders of one player."""

    def column(k):
        return np.array([x[k] for x in checked])

    control, seen = column("true_rise"), column("true_rise") - column("missed")
    paid = np.array([r["paid"].mean() for r in got])
    true = np.array([r["true"].mean() for r in got])
    # every grader's scores stretched to the same spread
    wide = column("spread").mean() / np.maximum(column("spread"), 1e-9)
    return dict(
        missed_halves=pairs_right(*column("missed_halves").T),
        missed_same_spread=pairs_right(control - seen * wide, paid * wide - true),
        # Small steps of equal length along two rewards: each reward sees the other's
        # step shortened by the same angle (Karwowski 2023). Then the grader that notices
        # less also gains less true value, and the two products below are equal.
        missed_orders_true=pairs_right(control - seen, -true),
        angle=[seen, control, true, paid, seen * control - true * paid],
    )


def judge_missed(x):
    """Does a grader that is exploited also miss honest progress? See the config."""
    halves = {k: x["pairs_right"][k]["mean"] for k in ("halves", "missed_halves")}
    yes = dict(
        missed_beats_guessing=x["pairs_right"]["missed"]["low"] > 0.5,
        missed_beats_error=x["missed_minus"]["error"]["low"] > 0,
    )
    for k, text in NOTICE_RULES.items():
        print(f"RULE {k} ({text}): {'yes' if yes[k] else 'no'}")
    if min(halves.values()) < TESTABLE:
        answer = "not testable, the measurement is too noisy"
    elif all(yes.values()):
        answer = "yes"
    elif yes["missed_beats_guessing"]:
        answer = "no: a link, but no better than plain error"
    else:
        answer = "no link shown"
    print("Do exploited graders miss honest progress?", answer)
    return dict(yes=yes, halves=halves, answer=answer, passed=answer == "yes")


def main(config_path, only=()):
    cfg = yaml.safe_load(Path(config_path).read_text())
    game, root = run.make_game(cfg), Path(cfg["out"])
    g_cfg = {**graders.DEFAULTS, **cfg["graders"], "names": list(cfg["recipes"])}
    c_cfg = {**checks.DEFAULTS, **cfg.get("checks", {})}
    x_cfg = {**exploit.DEFAULTS, **cfg["exploit"], "rewards": g_cfg["names"]}
    for settings, known in ((c_cfg, checks.DEFAULTS), (x_cfg, exploit.DEFAULTS)):
        if set(settings) - set(known):
            raise ValueError(f"Unknown settings: {set(settings) - set(known)}")
    seeds = cfg["grader_seeds"]
    picked = [int(a.removeprefix("player=")) for a in only if a.startswith("player=")]
    only = [a for a in only if not a.startswith("player=")]
    if set(only) - set(STAGES) or set(picked) - set(cfg["player_seeds"]):
        raise ValueError(f"Unknown stage or player in {[*only, *picked]}")
    if picked and (not only or {"forecast", "report"} & set(only)):
        raise ValueError("forecast and report need all players")
    players = picked or cfg["player_seeds"]
    for stage in only or STAGES:
        if stage == "forecast":
            write_forecast(cfg, g_cfg["names"], players, seeds, root)
            continue
        if stage == "report":
            report(cfg, g_cfg["names"], players, seeds, root, game.outcome_scale)
            continue
        for p in players:
            apply, params = load_base(
                game, cfg, p, cfg.get("player_folder", "").format(player=p)
            )
            base = partial(apply, params)
            for g in seeds:
                show(stage=stage, player=p, grader_seed=g)
                if stage == "graders":
                    out = root / f"player_{p}" / f"graders_{g}.pkl"
                    make_graders(cfg, g_cfg, game, base, p, g, out)
                elif stage == "checks":
                    check(cfg, g_cfg, c_cfg, game, base, p, g, root)
                elif stage == "notice":
                    notice(cfg, g_cfg, x_cfg, game, apply, params, p, g, root)
                elif stage == "train":
                    train(cfg, g_cfg, x_cfg, game, apply, params, p, g, root)
                else:
                    measure(cfg, g_cfg, x_cfg, game, apply, params, p, g, root)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
