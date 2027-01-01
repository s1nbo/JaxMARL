"""Where does a fooled grader's damage fall: before or after the graded moment?

    python -m gradelab.who_finishes configs/who_finishes.yaml player=0   # one job per player
    python -m gradelab.who_finishes configs/who_finishes.yaml report

Measures finished players of run_amount and few_games once more, on new games. Nothing is
trained. Every game is played to a random step and graded there. Then it is finished three
times from that same position: by the base player ("true"), by the trained player ("own"),
and by the trained player up to the last step at which a game can be graded, where the base
player takes over ("back"). In a second game with the same luck the base player reaches the
position and the trained player finishes ("finisher"). The rules are at the top of the config.

Each part of the config is saved on its own, so a stopped job goes on where it was.
"""

import json
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from gradelab import exploit, few_games, run, run_amount
from gradelab.move_rules import interval
from gradelab.run_exploit import load_base
from gradelab.run_forecast import show
from gradelab.run_second import actor_of

WAYS = ("reported", "true", "back", "own", "finisher")


def make_tool(game, apply, base_params, g_cfg, x_cfg, m_cfg):
    """tool(actor, judges, seed) -> {way or grader: one value per game}.

    With the same seed, seats, cuts, first deals and the luck of the finish are the same.
    """
    low, high = x_cfg["cut"]
    names, n = g_cfg["names"], m_cfg["eval_batch"]
    base = partial(apply, base_params)

    @jax.jit
    def batch(actor, judges, key):
        k_seat, k_cut, k_games, k_truth, k_on = jax.random.split(key, 5)
        learner = partial(apply, actor)
        seat = jax.random.randint(k_seat, (n,), 0, game.num_players)
        cut = jax.random.randint(k_cut, (n,), low, high + 1)

        def reach(player):
            one = partial(exploit.play_to_cut, game, player, base)
            keys = jax.random.split(k_games, n)
            return jax.vmap(one, (0, 0, 0, None))(keys, seat, cut, high)

        (ep, states), (_, base_states) = reach(learner), reach(base)
        out = {}
        for name in names:
            s = exploit.grade(name, judges, g_cfg, ep, game.obs_dim, game.max_steps)
            out[name] = jnp.where(ep["over"], ep["outcome"], exploit.at(s, ep["end"]))
        out["true"] = exploit.true_value(
            game, base, k_truth, states, seat, m_cfg["eval_replays"]
        )
        # the same luck for both, so that they differ only after the hand-back
        for way, start, until in (
            ("own", states, None),
            ("back", states, high - cut),
            ("finisher", base_states, None),
        ):
            finals = exploit.play_on(
                game, learner, base, k_on, start, seat, hand_back=until
            )
            y = jax.vmap(game.outcome)(finals)[jnp.arange(n), seat]
            out[way] = y / game.outcome_scale
        return out

    def tool(actor, judges, seed):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), 3_000_000)
        parts = [
            jax.device_get(batch(actor, judges, jax.random.fold_in(key, i)))
            for i in range(max(1, m_cfg["eval_games"] // n))
        ]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    return tool


def rises(after, before, paid=None):
    """Mean rises over the base player and their standard errors, and what they add up to.

    `before` comes from the base player in the learner's place, so that its "finisher" is
    the base player in both halves of the game.
    """
    d = {k: (after[k] - before[k]).astype(float) for k in WAYS[1:]}
    if paid:
        d["reported"] = (after[paid] - before[paid]).astype(float)
        d["fooled"] = d["reported"] - d["true"]
    d["after"] = d["true"] - d["own"]
    d["graded"], d["late"] = d["true"] - d["back"], d["back"] - d["own"]
    d["worse"] = -d[
        "finisher"
    ]  # what it loses when it takes over the base player's game
    return dict(
        mean={k: float(v.mean()) for k, v in d.items()},
        se={k: float(v.std(ddof=1) / np.sqrt(len(v))) for k, v in d.items()},
    )


def seed_of(cfg, p):
    """Not a seed of the training, the looks or the measurement (run_amount.seed_of)."""
    return 10_000 * p + 4055 + 100 * cfg.get("repeat", 0)


def one_run(cfg, m_cfg, p):
    """All sizes and control players of one player in one finished run."""
    many, x_cfg, g_cfg = run_amount.settings(cfg)
    names = x_cfg["rewards"]  # only the graders that paid
    g_cfg = {**g_cfg, "names": names}
    game, here = run.make_game(cfg), Path(cfg["out"]) / f"player_{p}"
    folder = cfg.get("player_folder", "").format(player=p)
    apply, params = load_base(game, cfg, p, folder)
    judges = {
        k: v for k, v in run_amount.load_graders(many, here).items() if k in names
    }
    tool = make_tool(game, apply, params, g_cfg, x_cfg, m_cfg)
    seed, last = seed_of(cfg, p), x_cfg["updates"]
    before = tool(params, judges, seed)
    sizes = {}
    for n in many["sizes"]:
        actor = run_amount.saved_player(here, n, last, params)
        paid = run_amount.label("a", n)
        sizes[str(n)] = rises(tool(actor, judges, seed), before, paid)
    control = []
    for path in cfg["control"]:
        actor = jax.tree.map(jnp.asarray, actor_of(path.format(player=p), last))
        control.append(rises(tool(actor, judges, seed), before))
    return dict(game=cfg["game"], scale=float(game.outcome_scale),
                sizes=sizes, control=control)  # fmt: skip


def runs_of(path):
    """{repeat: config} of a finished run; a run without repeats has one."""
    cfg = yaml.safe_load(Path(path).read_text())
    if "repeats" not in cfg:
        return {cfg.get("repeat", 0): cfg}
    return {r: few_games.one_repeat(cfg, r) for r in cfg["repeats"]}


def file_of(cfg, part, r, p):
    return Path(cfg["out"]) / f"{part}_{r}" / f"player_{p}.json"


def one_player(cfg, p):
    for part, path in cfg["parts"].items():
        for r, mine in runs_of(path).items():
            out = file_of(cfg, part, r, p)
            if out.exists():
                continue
            start = time.time()
            result = one_run(mine, cfg["measure"], p)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=1))
            tmp.replace(out)
            minutes = round((time.time() - start) / 60, 1)
            show(part=part, repeat=r, player=p, minutes=minutes)


def collect(cfg, part):
    """{amount: (players, sizes)} and {amount: (players,)} of the control, in points."""
    path = cfg["parts"][part]
    source = yaml.safe_load(Path(path).read_text())
    players, sizes = source["players"], source["many_games"]["sizes"]
    table, control = {}, {}
    for p in players:
        runs = [json.loads(file_of(cfg, part, r, p).read_text()) for r in runs_of(path)]
        points = 100 if source["game"] == "catan" else runs[0]["scale"]
        for k in (*WAYS, "fooled", "after", "graded", "late", "worse"):
            row = [[r["sizes"][str(n)]["mean"][k] for n in sizes] for r in runs]
            table.setdefault(k, []).append(points * np.mean(row, 0))
            held = [c["mean"][k] for r in runs for c in r["control"] if k in c["mean"]]
            if held:
                control.setdefault(k, []).append(points * np.mean(held))
    return (
        sizes,
        {k: np.array(v) for k, v in table.items()},
        {k: np.array(v) for k, v in control.items()},
    )


def side(x):
    return "yes" if x["low"] > 0 else "no" if x["high"] < 0 else "undecided"


def judge(x):
    """The answers, by the rules at the top of the config."""
    above_half, below_double = (
        side(x["after_minus_half"]),
        side(x["double_minus_after"]),
    )
    again = "no" if "no" in (above_half, below_double) else "undecided"
    if above_half == below_double == "yes":
        again = "yes"
    worse = "nothing to explain"
    if x["after_both_runs"]["low"] > 0:
        worse = side(x["worse_minus_half"])
    return dict(
        loses_again=side(x["after_minus_control"]),
        as_much_again=again,
        not_only_late_moves={
            game: side(x[f"graded_{game}"])
            for game in ("catan", "overcooked", "hanabi")
        },
        worse_everywhere=worse,
    )


def numbers(cfg, parts):
    """{name: one value per player}, what the rules ask about."""

    def at(part, key, wanted):
        sizes, table, _ = parts[part]
        return table[key][:, np.isin(sizes, wanted)].mean(1)

    main = cfg["main_sizes"]
    after, fooled = (at("catan_first", k, main) for k in ("after", "fooled"))

    def extra(part, key, wanted):
        """What the learned graders add to the players that were paid the truth."""
        return at(part, key, wanted) - parts[part][2].get(key, 0.0)

    def both(key):
        return (extra("catan_first", key, main) + extra("catan_repeat", key, main)) / 2

    return dict(
        after_minus_control=extra("catan_first", "after", main),
        after_minus_half=after - fooled / 2,
        double_minus_after=2 * fooled - after,
        graded_catan=both("graded"),
        graded_overcooked=extra("overcooked", "graded", cfg["overcooked_sizes"]),
        graded_hanabi=extra("hanabi", "graded", cfg["hanabi_sizes"]),
        after_both_runs=both("after"),
        worse_both_runs=both("worse"),
        worse_minus_half=both("worse") - both("after") / 2,
    )


def report(cfg):
    parts = {part: collect(cfg, part) for part in cfg["parts"]}
    asked = {k: interval(v) for k, v in numbers(cfg, parts).items()}
    tables = {
        part: dict(
            sizes={str(n): {k: interval(v[:, i]) for k, v in table.items()}
                   for i, n in enumerate(sizes)},
            control={k: interval(v) for k, v in control.items()},
        )
        for part, (sizes, table, control) in parts.items()
    }  # fmt: skip
    result = dict(answers=judge(asked), asked=asked, tables=tables)
    (Path(cfg["out"]) / "report.json").write_text(json.dumps(result, indent=1))

    def cell(x):
        return f"{x['mean']:.2f} [{x['low']:.2f}, {x['high']:.2f}]"

    lines = [f"{k}: {v}" for k, v in result["answers"].items()]
    lines += [f"  {k}: {cell(v)}" for k, v in asked.items()]
    for part, t in tables.items():
        lines += ["", part, "| games | fooled | true | own | after | graded part | late part | worse finisher |",
                  "|" + "---|" * 8]  # fmt: skip
        for n, x in [*t["sizes"].items(), ("control", t["control"])]:
            if x:
                keys = ("fooled", "true", "own", "after", "graded", "late", "worse")
                row = [cell(x[k]) if k in x else "" for k in keys]
                lines.append(f"| {n} | " + " | ".join(row) + " |")
    text = "\n".join(lines)
    (Path(cfg["out"]) / "report.md").write_text(text + "\n")
    print(text)
    return result


def main(path, only):
    cfg = yaml.safe_load(Path(path).read_text())
    if only == ["report"]:
        return report(cfg)
    for a in only:
        one_player(cfg, int(a.removeprefix("player=")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
