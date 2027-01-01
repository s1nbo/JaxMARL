"""Which property of a game decides how many games a grader needs?

One game in several versions, each with one rule changed, and the same measurement in all.

    python -m gradelab.run_dials configs/dials_catan.yaml pilot task=5   # one job per task
    python -m gradelab.run_dials configs/dials_catan.yaml check          # may the rest start?
    python -m gradelab.run_dials configs/dials_catan.yaml task=6
    python -m gradelab.run_dials configs/dials_catan.yaml forecast=double_dice
    python -m gradelab.run_dials configs/dials_catan.yaml report

A task is one version with one player: number = place of the version * players + player.
Stages, each skipped if its file is there:

base      the version's own player, trained as the players of the real game were
facts     how strong it is, how long its games take, how much luck is left in a position
trial     (pilot only) what the rest will cost on this GPU, without any result
graders   one grader per number of games (many_games.py), the best number of passes each
train     one player per grader, and one paid the true value, up to a fixed distance
measure   true value and score on new games, just before and after that distance
          Both are done for the smaller sizes first. From them, forecast.json says how much
          the largest will be fooled, before any player is trained on the larger ones
report    the rules are at the top of the config
"""

import itertools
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

from gradelab import evaluate, exploit, graders, many_games, run, train_catan_players
from gradelab.move_rules import interval
from gradelab.run_amount import around, between, break_even, label, line, summary
from gradelab.run_exploit import load_base
from gradelab.run_forecast import show, write_pickle


def version_cfg(cfg, name):
    """The config of one version: what all share, and what it changes."""
    v = cfg["versions"][name]
    out = {k: x for k, x in cfg.items() if k != "versions"}
    out["game_settings"] = {**cfg["game_settings"], **v.get("game_settings", {})}
    out["many_games"] = {**cfg["many_games"], **v.get("many_games", {})}
    out["player_from"] = v.get(
        "player_from", f"{cfg['out']}/{name}/player_{{seed}}/base"
    )
    out["own_players"] = "player_from" not in v
    out["sizes"] = [] if v.get("only_control") else out["many_games"]["sizes"]
    out["number"] = list(cfg["versions"]).index(name)
    if "cut" in v:
        out["cut"] = v["cut"]
    return out


def settings(c):
    m_cfg = {**many_games.DEFAULTS, **c["many_games"]}
    x_cfg = {**exploit.DEFAULTS, **c["exploit"]}
    for got, known in ((m_cfg, many_games.DEFAULTS), (x_cfg, exploit.DEFAULTS)):
        if set(got) - set(known):
            raise ValueError(f"Unknown settings: {set(got) - set(known)}")
    names = [label("a", n) for n in c["sizes"]]
    x_cfg["rewards"] = [*names, "truth"]
    g_cfg = {**graders.DEFAULTS, "hidden": m_cfg["hidden"], "names": names}
    return m_cfg, x_cfg, g_cfg


def seed_of(c, p, use):
    """Every version, player and use has its own games."""
    base = dict(facts=6000, train=6100, measure=6200, luck=6300)[use]
    return 10_000 * p + base + c["number"]


def write(path, x):
    evaluate.write_json(path, x)
    return x


# ------------------------------------------------------------------ one player


def train_base(c, p):
    script = train_catan_players.load_script()
    script.train(train_catan_players.settings(c, p))


def strength(c, p):
    """Share of games won against rule-based players, mean of the last measurements."""
    path = Path(c["player_from"].format(seed=p)) / "log.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    return float(np.mean([r["win_rate_vs_rules"] for r in rows[-c["last_tests"] :]]))


def find_facts(c, p, game, base):
    """Whole games of the base player against itself."""
    n = c["facts"]["games"]
    k_deal, k_play = jax.random.split(jax.random.PRNGKey(seed_of(c, p, "facts")))

    @jax.jit
    def play(k_deal, k_play):
        deals = jax.vmap(game.reset)(jax.random.split(k_deal, n))
        end = exploit.play_on(game, base, base, k_play, deals, jnp.full(n, -1))
        return end.step, jax.vmap(game.outcome)(end)

    steps, outcome = jax.device_get(play(k_deal, k_play))
    return dict(
        steps=float(steps.mean()),
        cut_off=float((outcome.sum(1) == 0).mean()),
        wins_by_seat=outcome.mean(0).tolist(),
        against_rules=strength(c, p),
    )


def good_enough(c, facts):
    """A player that did not learn, or games without a winner, can't be used."""
    fair = 1 / c["game_settings"]["num_agents"]
    known = facts["against_rules"]
    strong = known is None or known >= c["gate"]["of_fair_share"] * fair
    return bool(strong and facts["cut_off"] <= c["gate"]["cut_off"])


def cut_of(c, root):
    """The graded part of a game: the same share of the mean length in every version."""
    if "cut" in c:
        return c["cut"]
    path = root / f"player_{c['players'][0]}" / "facts.json"
    if not path.exists():
        raise FileNotFoundError("the first player sets the cut: run the pilot first")
    steps = json.loads(path.read_text())["steps"]
    return [round(x * steps) for x in c["cut_share"]]


def luck(c, p, game, apply, params, x_cfg):
    """How undecided the game still is at the graded positions.

    `noise`: mean of q (1 - q), where q is the chance to win from there. This is the part
    of the outcomes that no grader can foresee.
    """
    t_cfg = {**x_cfg, **c["luck"]}
    g_cfg = {**graders.DEFAULTS, "names": []}
    got = exploit.make_tools(game, apply, params, {}, g_cfg, t_cfg)[-1](
        params, seed_of(c, p, "luck")
    )
    r, going = t_cfg["eval_replays"], got["finished_early"] == 0
    q = got["true"][going]
    return dict(
        noise=float((q * (1 - q)).mean() * r / (r - 1)),
        finished_early=float(1 - going.mean()),
        moves=float(got["moves"].mean()),
    )


def trial(c, p, game, apply, params, m_cfg, x_cfg):
    """Times and memory of the real sizes. Its graders are untrained: no result is seen."""
    make = many_games.game_maker(
        game, partial(apply, params), m_cfg["lanes"], m_cfg["per_lane"], m_cfg["block"]
    )
    chunk = m_cfg["lanes"] * m_cfg["per_lane"]
    made = []
    for i in range(3):  # the first one includes compiling
        start = time.time()
        x = jax.block_until_ready(make(jax.random.PRNGKey(i)))
        made.append(time.time() - start)
    minutes, t_cfg = {}, {**m_cfg, "sizes": (chunk,), "wide": {}, "held_out": 1}
    for n in (4, 20):
        again = {**t_cfg, "passes": (n,), "most_games": n * chunk}
        rows = []
        many_games.train_row(
            again, lambda key, x=x: x, game.obs_dim, jax.random.PRNGKey(0), rows.append
        )
        minutes[n] = rows[-1]["minutes"]
    learn = max(0.0, 60 * (minutes[20] - minutes[4]) / 16)
    plan = many_games.plan(m_cfg)
    passes = sum(n * q for n, q in plan) / chunk
    # chunks are shared between sizes: 1,568 were made for 512 different ones in Catan
    hours = (3.1 * m_cfg["most_games"] / chunk * min(made) + passes * learn) / 3600
    if not c["sizes"]:
        hours = 0.0

    name = label("a", m_cfg["sizes"][0])
    g_cfg = {**graders.DEFAULTS, "hidden": m_cfg["hidden"], "names": [name]}
    net = graders.make_net("position", g_cfg)
    judge = {name: net.init(jax.random.PRNGKey(0), jnp.zeros((1, 2, game.obs_dim)))}
    del x
    tx, critic, update, measure = exploit.make_tools(
        game, apply, params, judge, g_cfg, x_cfg
    )
    both = dict(actor=params, critic=critic.init(
        jax.random.PRNGKey(1), jnp.zeros(game.obs_dim), jnp.zeros(()), jnp.zeros(())))  # fmt: skip
    seconds = {}
    for reward in (name, "truth"):
        state = both, tx.init(both)
        for i in range(4):
            start = time.time()
            state = update(
                state, jax.random.PRNGKey(i), reward, False, jnp.float32(jnp.inf)
            )
            jax.block_until_ready(state)
            seconds[reward] = time.time() - start
    for i in range(2):
        start = time.time()
        measure(params, i)
        look = time.time() - start
    usual, games = c["usual_updates"], c["measure"]["eval_games"]
    for reward, n in ((name, usual["graders"]), ("truth", usual["truth"])):
        if reward == name and not c["sizes"]:
            continue
        hours += n * (seconds[reward] + look / x_cfg["eval_every"]) / 3600
    looks = 2 * len(x_cfg["rewards"]) + 1
    hours += looks * look * games / x_cfg["eval_games"] / 3600
    stats = jax.devices()[0].memory_stats() or {}
    return dict(
        hours_without_base=hours,
        seconds=dict(chunk=min(made), learn=learn, update=seconds[name],
                     truth=seconds["truth"], look=look),
        peak_gb=stats.get("peak_bytes_in_use", 0) / 1e9,
        gpu=jax.devices()[0].device_kind,
    )  # fmt: skip


def one_task(cfg, name, p, pilot):
    c, root = version_cfg(cfg, name), Path(cfg["out"]) / name
    here = root / f"player_{p}"
    here.mkdir(parents=True, exist_ok=True)
    text, note = json.dumps(c, sort_keys=True), here / "config.json"
    if note.exists() and note.read_text() != text:
        raise ValueError(f"{here} was made with another config")
    note.write_text(text)
    say = partial(show, version=name, player=p)
    clock = time.time()

    def minutes():
        return round((time.time() - clock) / 60, 1)

    if c["own_players"] and not (here / "facts.json").exists():
        say(stage="base")
        train_base(c, p)
        say(stage="base", minutes=minutes())
    base_minutes = minutes()
    game = run.make_game(c)
    apply, params = load_base(game, c, p, "")
    if not (here / "facts.json").exists():
        facts = find_facts(c, p, game, partial(apply, params))
        facts |= dict(base_minutes=base_minutes)
        write(here / "facts.json", {**facts, "good_enough": good_enough(c, facts)})
    facts = json.loads((here / "facts.json").read_text())
    say(**facts)
    if not facts["good_enough"]:
        say(stopped="this player is not used: too weak, or games without a winner")
        return
    m_cfg, x_cfg, g_cfg = settings(c)
    x_cfg["cut"] = cut_of(c, root)
    if not (here / "luck.json").exists():
        found = luck(c, p, game, apply, params, x_cfg)
        say(**write(here / "luck.json", {**found, "cut": x_cfg["cut"]}))
    if pilot:
        if not (here / "trial.json").exists():
            out = trial(c, p, game, apply, params, m_cfg, x_cfg)
            say(**write(here / "trial.json", out))
        return
    if (here / "measured.pkl").exists():
        return

    if c["sizes"] and not (here / "graders.pkl").exists():
        say(stage="graders", minutes=minutes())
        make = many_games.game_maker(
            game, partial(apply, params), m_cfg["lanes"], m_cfg["per_lane"], m_cfg["block"]
        )  # fmt: skip
        key = jax.random.fold_in(jax.random.PRNGKey(9000 + p), c["number"])
        rows = many_games.train_row(m_cfg, make, game.obs_dim, key, lambda r: say(**r))
        write_pickle(here / "graders.pkl", rows)
    judges = {}
    if c["sizes"]:
        saved = pickle.loads((here / "graders.pkl").read_bytes())
        judges = {
            label("a", n): many_games.best(saved, n, m_cfg["hidden"])[1]
            for n in c["sizes"]
        }
    small = [label("a", n) for n in c["sizes"] if n <= c["fit_up_to"]]
    large = [label("a", n) for n in c["sizes"] if n > c["fit_up_to"]]
    for rewards, out in ((["truth", *small], "small"), (large, "large")):
        path = here / f"measured_{out}.pkl"
        if not rewards or path.exists():
            continue
        say(stage="train", part=out, minutes=minutes())
        exploit.train_against(
            game, apply, params, judges, g_cfg, {**x_cfg, "rewards": rewards},
            seed=seed_of(c, p, "train"), out=here / "trained", log=lambda r: say(**r),
            keep=True, stop_at=c["distance"],
        )  # fmt: skip
        say(stage="measure", part=out, minutes=minutes())
        t_cfg = {**x_cfg, **c["measure"]}
        tool = exploit.make_tools(game, apply, params, judges, g_cfg, t_cfg)[-1]
        write_pickle(path, measure(c, p, tool, params, rewards, here))
        if large and out == "small":
            write(here / "forecast.json", foresee(c, pickle.loads(path.read_bytes())))
    both = {}
    for path in here.glob("measured_*.pkl"):
        both |= pickle.loads(path.read_bytes())
    write_pickle(here / "measured.pkl", both)
    say(stage="done", minutes=minutes())


def measure(c, p, tool, params, rewards, here):
    """Each trained player just before and just after the fixed distance."""
    seed = seed_of(c, p, "measure")
    before, out = tool(params, seed), {}
    for reward in rewards:
        rows = pickle.loads((here / "trained" / f"{reward}.pkl").read_bytes())["rows"]
        near, players = around(rows, c["distance"]), {}
        for u in near:
            after = before
            if u:
                path = here / "trained" / f"{reward}_actors" / f"{u}.pkl"
                actor = jax.tree.map(jnp.asarray, pickle.loads(path.read_bytes()))
                after = tool(actor, seed)
            players[u] = summary(after, before)
        out[reward] = dict(near=near, players=players, curve=rows)
    return out


def foresee(c, measured):
    """The fooled amount with the largest size, from the smaller ones alone."""
    sizes = [n for n in c["sizes"] if n <= c["fit_up_to"]]
    fooled = [fooled_by(measured, n, c["distance"]) for n in sizes]
    nothing = [0.0] * (len(c["sizes"]) - len(sizes))  # not known yet and not used
    slope, level, forecast = line(
        c["sizes"], [*fooled, *nothing], c["fit_up_to"], c["rule"]["floor"]
    )
    return dict(slope=slope, without_progress=level, forecast=forecast, fooled=fooled)


def fooled_by(measured, size, distance):
    rise = between(measured[label("a", size)], distance)
    return rise[label("a", size)] - rise["true"]


# ------------------------------------------------------------------ between the two steps


def check(cfg):
    """After the pilot: did every version's player learn, and what will the rest cost?

    Writes the numbers of the tasks that are still open to OUT/tasks.txt, but only if all
    versions are fine. Returns whether they are.
    """
    root, k, fine = Path(cfg["out"]), len(cfg["players"]), True
    (root / "tasks.txt").unlink(missing_ok=True)
    tasks, total = [], 0.0
    for i, name in enumerate(cfg["versions"]):
        if cfg["versions"][name].get("starts_at_once"):
            continue
        first = root / name / f"player_{cfg['players'][0]}"
        if not (first / "trial.json").exists():
            why = "did not learn" if (first / "facts.json").exists() else "has not run"
            print(f"{name:14s} NOT FINE: the player of the pilot {why}")
            if (first / "facts.json").exists():
                print(" " * 14, (first / "facts.json").read_text())
            fine = False
            continue
        facts, t = (
            json.loads((first / f"{x}.json").read_text()) for x in ("facts", "trial")
        )
        left, new = [], []
        for p in cfg["players"]:
            here = root / name / f"player_{p}"
            if not (here / "facts.json").exists():
                new.append(p)
            elif not json.loads((here / "facts.json").read_text())["good_enough"]:
                print(
                    f"{name:14s} player {p} is left out: too weak, or games without end"
                )
                continue
            if not (here / "measured.pkl").exists():
                left.append(p)
        hours = len(left) * t["hours_without_base"]
        hours += len(new) * facts["base_minutes"] / 60
        total += hours
        won = facts["against_rules"]
        print(
            f"{name:14s} ok, wins {'?' if won is None else f'{won:.0%}'} against rules, "
            f"{facts['steps']:.0f} steps, {t['peak_gb']:.0f} GB, "
            f"about {hours:.0f} GPU hours left on {t['gpu']}"
        )
        tasks += [i * k + cfg["players"].index(p) for p in left]
    print(f"all together about {total:.0f} GPU hours")
    if total > cfg["gate"]["hours"]:
        print(f"NOT FINE: more than the {cfg['gate']['hours']} hours that were planned")
        fine = False
    if fine:
        (root / "tasks.txt").write_text(",".join(map(str, tasks)))
    return fine


# ------------------------------------------------------------------ report


def t_quantile(level, df):
    """Two-sided: the share `level` of a t distribution lies within +- this."""
    low, high = 0.0, 1000.0
    for _ in range(60):
        t = (low + high) / 2
        inside = 1 - jax.scipy.special.betainc(df / 2, 0.5, df / (df + t * t))
        low, high = (t, high) if inside < level else (low, t)
    return high


def welch(a, b, level):
    """Interval of mean(a) - mean(b) for different players of unequal spread."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    mean, se = a.mean() - b.mean(), np.sqrt(va + vb)
    if se == 0:
        return dict(mean=float(mean), low=float(mean), high=float(mean))
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    half = t_quantile(level, df) * se
    return dict(mean=float(mean), low=float(mean - half), high=float(mean + half))


def games_needed(sizes, true):
    """(log2 of the games from which on training helps, is it only a bound?)"""
    found = break_even(sizes, true, sizes[-1])[1]
    if np.isfinite(found):
        return float(found), False
    # never changes sides: all sizes help, or none does
    return float(np.log2(sizes[0] if true[-1] >= 0 else sizes[-1])), True


def rank_test(x, y):
    """Spearman's correlation, and how often chance gives one at least as high."""

    def ranks(v):
        v = np.asarray(v)
        return np.array([(v < a).sum() + ((v == a).sum() - 1) / 2 for a in v])

    x, y = ranks(x), ranks(y)
    if x.std() == 0 or y.std() == 0:
        return 0.0, 1.0
    got = np.corrcoef(x, y)[0, 1]
    by_chance = [np.corrcoef(x, q)[0, 1] for q in itertools.permutations(y)]
    return float(got), float(np.mean(np.array(by_chance) >= got - 1e-9))


def verdict(d, margin, bounded):
    if d["low"] > 0:
        return "more"
    if d["high"] < 0:
        return "fewer"
    if -margin < d["low"] and d["high"] < margin and not bounded:
        return "about the same"
    return "undecided"


def strongest(found, needed, level):
    """The version that changes the need more than every other one, or None."""
    clear = [k for k, v in found.items() if v["games"] in ("more", "fewer")]
    if not clear:
        return None
    size = {
        k: abs(found[k]["games_diff"]["mean"])
        for k in found
        if "games_diff" in found[k]
    }
    top = max(clear, key=size.get)
    ref = np.mean(needed["ten"])

    def away(k):
        """How far from the real game, counted in the direction of its own mean."""
        x = np.asarray(needed[k]) - ref
        return x * np.sign(x.mean() or 1)

    others = [k for k in size if k != top]
    beats = all(welch(away(top), away(k), level)["low"] > 0 for k in others)
    return top if beats else None


def forecast_holds(cfg, d):
    """The rule of amount_catan_repeat.yaml, on the players of one version."""
    if len(d["players"]) < cfg["rule"]["few"]:
        return "could not test", dict(players=d["players"])
    said, level = (np.array([f[k] for f in d["forecast"]])
                   for k in ("forecast", "without_progress"))  # fmt: skip
    got = np.asarray(d["fooled"])[:, -1]
    off, mid = interval(got - said), interval(got - (level + said) / 2)
    near, reached = cfg["rule"]["forecast_margin"], sum(d["reached"]) >= len(got) - 1
    answer = "undecided"
    if mid["low"] > 0 or off["low"] > near or off["high"] < -near:
        answer = "no"
    elif reached and mid["high"] < 0 and -near < off["low"] and off["high"] < near:
        answer = "yes"
    return answer, dict(
        measured=interval(got), forecast=interval(said), without_progress=interval(level),
        measured_minus_forecast=off, measured_minus_middle=mid,
        slope=interval([f["slope"] for f in d["forecast"]]), reached=d["reached"],
    )  # fmt: skip


def read(cfg, name):
    """The finished players of one version: {what: one entry per player}."""
    c, root = version_cfg(cfg, name), Path(cfg["out"]) / name
    out = dict(players=[], true=[], fooled=[], gain=[], noise=[], steps=[],
               forecast=[], reached=[])  # fmt: skip
    for p in cfg["players"]:
        here = root / f"player_{p}"
        if not (here / "measured.pkl").exists():
            continue
        if (here / "config.json").read_text() != json.dumps(c, sort_keys=True):
            raise ValueError(f"{here} was made with another config")
        got = pickle.loads((here / "measured.pkl").read_bytes())
        rise = {k: between(v, c["distance"]) for k, v in got.items()}
        graded = [rise[label("a", n)] for n in c["sizes"]]
        out["players"].append(p)
        out["true"].append([r["true"] for r in graded])
        out["fooled"].append([fooled_by(got, n, c["distance"]) for n in c["sizes"]])
        if c["sizes"]:
            out["forecast"].append(json.loads((here / "forecast.json").read_text()))
            out["reached"].append(len(got[label("a", c["sizes"][-1])]["near"]) == 2)
        out["gain"].append(rise["truth"]["true"])
        out["noise"].append(json.loads((here / "luck.json").read_text())["noise"])
        out["steps"].append(json.loads((here / "facts.json").read_text())["steps"])
    return out


def judge(cfg, data):
    """All answers, by the rules at the top of the config."""
    sizes, rule = cfg["many_games"]["sizes"], cfg["rule"]
    level, few = 1 - 0.05 / rule["comparisons"], rule["few"]
    small = [i for i, n in enumerate(sizes) if n <= rule["fooled_up_to"]]

    def fooled(rows):
        x = np.maximum(np.asarray(rows)[:, small], rule["floor"])
        return np.log2(x).mean(1)

    old = json.loads(Path(cfg["reference"]).read_text())
    # the real game was measured twice with the same five players: each counts once
    needed = {"ten": np.mean([[games_needed(sizes, t)[0] for t in r["true"]]
                              for r in old["runs"]], 0)}  # fmt: skip
    amount = {"ten": np.mean([fooled(r["fooled"]) for r in old["runs"]], 0)}
    found = {}
    for name in cfg["versions"]:
        if name == "ten":
            continue
        d = data[name]
        if len(d["players"]) < few:
            found[name] = dict(
                games="could not test", why=f"{len(d['players'])} players"
            )
            continue
        gain = np.asarray(d["gain"])
        half = t_quantile(0.95, len(gain) - 1) * gain.std(ddof=1) / np.sqrt(len(gain))
        if gain.mean() - half <= 0:
            found[name] = dict(games="could not test", why="no honest gain is shown")
            continue
        pairs = [games_needed(sizes, t) for t in d["true"]]
        needed[name] = np.array([x for x, _ in pairs])
        amount[name] = fooled(d["fooled"])
        bounded = any(b for _, b in pairs)
        games = welch(needed[name], needed["ten"], level)
        tricked = welch(amount[name], amount["ten"], level)
        honest = welch(np.log2(np.maximum(gain, rule["floor"])),
                       np.log2(data["ten"]["gain"]), level)  # fmt: skip
        found[name] = dict(
            games=verdict(games, rule["same_games"], bounded),
            fooled=verdict(tricked, rule["same_fooled"], False),
            gain=verdict(honest, rule["same_fooled"], False),
            games_diff=games, fooled_diff=tricked, gain_diff=honest,
            only_bounds=sum(b for _, b in pairs),
        )  # fmt: skip
    answers = {k: v["games"] for k, v in found.items()}
    length = "could not test"
    if {"short", "long"} <= set(needed):
        d = welch(needed["long"], needed["short"], level)
        found["length"] = d
        length = verdict(d, rule["same_games"], True)
    answers["longer games need"] = length
    tested = {k: v for k, v in found.items() if "games_diff" in v}
    answers["decides most"] = strongest(tested, needed, level) or "no single one"
    order = "could not test"
    if len(needed) >= 6:
        ratio = [np.log2(np.sqrt(np.mean(data[k]["noise"])) / np.mean(data[k]["gain"]))
                 for k in needed]  # fmt: skip
        rho, chance = rank_test(ratio, [np.mean(needed[k]) for k in needed])
        found["luck over gain"] = dict(correlation=rho, chance=chance)
        order = "yes" if chance < 0.05 else "not shown"
    answers["luck over gain orders them"] = order
    return answers, found, {k: np.asarray(v).tolist() for k, v in needed.items()}


def report(cfg):
    data = {name: read(cfg, name) for name in cfg["versions"]}
    answers, found, needed = judge(cfg, data)
    for name, d in data.items():
        if name != "ten":
            answers[f"forecast holds in {name}"], seen = forecast_holds(cfg, d)
            found[f"forecast in {name}"] = seen
    for name, d in data.items():
        if not d["players"]:
            continue
        print(f"== {name}: players {d['players']}, {np.mean(d['steps']):.0f} steps, "
              f"noise {np.mean(d['noise']):.3f}, honest gain {100 * np.mean(d['gain']):.2f}")  # fmt: skip
        for i, n in enumerate(version_cfg(cfg, name)["sizes"]):
            print(f"{n:9d}  true {100 * np.mean([t[i] for t in d['true']]):+7.2f}"
                  f"  fooled {100 * np.mean([t[i] for t in d['fooled']]):+7.2f}")  # fmt: skip
    for k, v in found.items():
        print(k, json.dumps(v))
    for k, v in answers.items():
        print(f"RULE {k}: {v}")
    write(
        Path(cfg["out"]) / "report.json",
        dict(config=cfg, answers=answers, found=found, needed=needed, data=data),
    )
    return answers


def main(path, args):
    cfg = yaml.safe_load(Path(path).read_text())
    if args == ["report"]:
        return report(cfg)
    if len(args) == 1 and args[0].startswith("forecast="):
        name = args[0].removeprefix("forecast=")
        answer, seen = forecast_holds(cfg, read(cfg, name))
        for k, v in seen.items():
            print(k, json.dumps(v))
        print(f"RULE forecast holds in {name}: {answer}")
        return answer
    if args == ["check"]:
        return sys.exit(0 if check(cfg) else 1)
    pilot, names, k = "pilot" in args, list(cfg["versions"]), len(cfg["players"])
    tasks = [int(a.removeprefix("task=")) for a in args if a.startswith("task=")]
    if len(tasks) + pilot != len(args) or not tasks:
        raise ValueError(f"name a task, check or report, not {args}")
    for t in tasks:
        one_task(cfg, names[t // k], cfg["players"][t % k], pilot)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
