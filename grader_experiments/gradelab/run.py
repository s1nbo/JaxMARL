"""Run the experiment: python -m gradelab.run configs/hanabi_test.yaml

Stages: player, positions (with replays), graders, report. A stage whose output
exists is skipped, so a stopped run continues where it was. Pass stage names
after the config to run only those.
"""

import json
import pickle
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from gradelab import evaluate, graders, memory_player, player
from gradelab.pick_player import pick_player
from gradelab.rollout import play_recorded
from gradelab.truth import truths

REPLAY_DEFAULTS = dict(
    positions=1000,
    replays=512,
    deals=512,
    deal_batch=64,
    position_batch=8,
    turn_bins=6,
)


def make_game(cfg):
    game = make_plain_game(cfg)
    if cfg.get("lottery"):
        from gradelab.games.lottery import Lottery

        return Lottery(game, cfg["lottery"])
    return game


def make_plain_game(cfg):
    if cfg["game"] == "hanabi":
        from gradelab.games.hanabi import HanabiGameAdapter

        return HanabiGameAdapter(**cfg.get("game_settings", {}))
    if cfg["game"] == "catan":
        from gradelab.games.catan import CatanGameAdapter

        return CatanGameAdapter(**cfg.get("game_settings", {}))
    if cfg["game"] == "overcooked":
        from gradelab.games.overcooked import OvercookedGameAdapter

        return OvercookedGameAdapter(**cfg.get("game_settings", {}))
    if cfg["game"] == "smax":
        from gradelab.games.smax import SmaxGameAdapter

        return SmaxGameAdapter(**cfg.get("game_settings", {}))
    raise ValueError(f"Unknown game {cfg['game']}")


def seat_view(game, states, length, final, player):
    """One recorded game as a grader sees it from `player`'s seat."""
    full = jax.vmap(game.observe_full, (0, None))(states, player)
    score = jax.vmap(game.score)(states)[:, player]
    return graders.Games(
        full.astype(jnp.float16),
        score / game.outcome_scale,
        jnp.arange(score.shape[0]) < length,
        game.outcome(final)[player] / game.outcome_scale,
    )


def game_maker(game, policy):
    @partial(jax.jit, static_argnums=1)
    def make(key, n):
        def one(k):
            k_play, k_seat = jax.random.split(k)
            states, _, length, final = play_recorded(game, policy, k_play)
            seat = jax.random.randint(k_seat, (), 0, game.num_players)
            return seat_view(game, states, length, final, seat)

        return jax.vmap(one)(jax.random.split(key, n))

    return make


def make_positions(game, policy, cfg, seed, out):
    """Save one random position from each of many games, with its truths."""

    @jax.jit
    def batch(keys):
        def one(key):
            k_play, k_t, k_seat, k_truth = jax.random.split(key, 4)
            states, actions, length, final = play_recorded(game, policy, k_play)
            t = jax.random.randint(k_t, (), 0, length)
            seat = jax.random.randint(k_seat, (), 0, game.num_players)
            truth = truths(
                game,
                policy,
                k_truth,
                states,
                actions,
                t,
                seat,
                replays=cfg["replays"],
                deals=cfg["deals"],
                deal_batch=cfg["deal_batch"],
            )
            row = dict(turn=t, seat=seat, length=length, **truth)
            row["outcome"] = game.outcome(final)[seat]
            view = seat_view(game, states, length, final, seat)
            return row, jax.tree.map(lambda x: x[t], states), view

        return jax.vmap(one)(keys)

    n, b = cfg["positions"], cfg["position_batch"]
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    parts = []
    for i in range(0, n, b):
        parts.append(jax.device_get(batch(keys[i : i + b])))
        if (i // b) % max(1, n // b // 10) == 0:
            print(f"positions {min(i + b, n)}/{n}", flush=True)
    rows, states, views = jax.tree.map(lambda *x: np.concatenate(x), *parts)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(dict(rows=rows, states=states, views=views), f)
    tmp.replace(out)


def predict_positions(params, cfg, data, obs_dim, batch=64):
    turn = data["rows"]["turn"]
    out = {}
    for name in ("score", *cfg["names"]):
        f = jax.jit(lambda g, name=name: graders.predict(name, params, cfg, g, obs_dim))
        preds = [
            np.asarray(f(jax.tree.map(lambda x: x[i : i + batch], data["views"])))
            for i in range(0, len(turn), batch)
        ]
        out[name] = np.concatenate(preds)[np.arange(len(turn)), turn]
    return out


def player_kind(cfg):
    """A player whose settings name a memory is one with memory."""
    return memory_player if "memory" in cfg["player"] else player


def get_policy(game, cfg, seed, out_dir):
    if "player_from" in cfg:
        from gradelab.catan_player import load_player

        return load_player(game, cfg["player_from"].format(seed=seed))
    # returns at once if training has finished
    kind = player_kind(cfg)
    params = kind.train_player(game, cfg["player"], seed, out_dir)
    return kind.as_policy(game, cfg["player"], params)


def main(config_path, only=()):
    cfg = yaml.safe_load(Path(config_path).read_text())
    game = make_game(cfg)
    root = Path(cfg["out"])
    root.mkdir(parents=True, exist_ok=True)
    g_cfg = {**graders.DEFAULTS, **cfg.get("graders", {})}
    r_cfg = {**REPLAY_DEFAULTS, **cfg.get("replays", {})}

    # with player=N, several jobs can work on one run; make the report when all are done
    picked = [int(a.removeprefix("player=")) for a in only if a.startswith("player=")]
    only = [a for a in only if not a.startswith("player=")]
    if set(picked) - set(cfg["player_seeds"]):
        raise ValueError(f"Unknown player in {picked}")
    if picked and (not only or "report" in only):
        raise ValueError("player=... needs a stage, and does not work with report")

    def wanted(stage):
        return not only or stage in only

    for p in picked or cfg["player_seeds"]:
        d = root / f"player_{p}"
        d.mkdir(exist_ok=True)
        if wanted("player") and "pick" in cfg:
            pick_player(game, cfg, p, d)
        elif wanted("player") and "player_from" not in cfg:
            player_kind(cfg).train_player(game, cfg["player"], p, d)
        if not (wanted("positions") or wanted("graders")):
            continue
        if "pick" in cfg and not (d / "picked.json").exists():
            raise FileNotFoundError(f"no picked player in {d}; run the stage player")
        policy = get_policy(game, cfg, p, d)
        if wanted("positions") and not (d / "positions.pkl").exists():
            # far from the seeds that make the graders' training games
            make_positions(game, policy, r_cfg, 1_000_000 + p, d / "positions.pkl")
        for s in cfg["grader_seeds"]:
            out = d / f"graders_{s}.pkl"
            if not wanted("graders"):
                continue
            # a grader added to the config later joins the ones already trained
            trained = pickle.loads(out.read_bytes()) if out.exists() else {}
            missing = [n for n in g_cfg["names"] if n not in trained]
            if missing:
                trained |= jax.device_get(
                    graders.train_graders(
                        {**g_cfg, "names": missing},
                        game_maker(game, policy),
                        game.obs_dim,
                        1000 * p + s,
                    )
                )
                tmp = out.with_suffix(".tmp")
                tmp.write_bytes(pickle.dumps(trained))
                tmp.replace(out)
    if wanted("report"):
        report(cfg, game, root, g_cfg, r_cfg)


def report(cfg, game, root, g_cfg, r_cfg):
    datas = {}
    for p in cfg["player_seeds"]:
        with open(root / f"player_{p}" / "positions.pkl", "rb") as f:
            datas[p] = pickle.load(f)
    turns = np.concatenate([d["rows"]["turn"] for d in datas.values()])
    edges = evaluate.bins_by_turn(turns, r_cfg["turn_bins"])
    pass_mark = cfg.get("pass_mark", "stage_mean")
    rows, gains, info = [], [], []
    for p, data in datas.items():
        pos = data["rows"]
        assert pos["deals_ok"].all(), "some positions had no valid reshuffle"
        info.append(
            dict(
                player=p,
                mean_outcome=float(pos["outcome"].mean()),
                mean_length=float(pos["length"].mean()),
                median_effective_deals=float(np.median(pos["effective_deals"]))
                if "effective_deals" in pos
                else None,
                share_below_30_deals=float(np.mean(pos["effective_deals"] < 30))
                if "effective_deals" in pos
                else None,
                # mean outcome must match the mean truth, whichever truth it is
                **{
                    f"mean_truth_{t}": float(pos[t].mean())
                    for t in evaluate.TRUTHS
                    if t in pos
                },
                # how far apart the truths are, noise removed
                hidden_cards_matter=evaluate.rmse(
                    pos["hands"], pos["hints"], pos["hands_noise"] + pos["hints_noise"]
                ),
                others_moves_matter=evaluate.rmse(
                    pos["view"], pos["hints"], pos["view_noise"] + pos["hints_noise"]
                )
                if "view" in pos
                else None,
            )
        )
        for s in cfg["grader_seeds"]:
            params = pickle.loads(
                (root / f"player_{p}" / f"graders_{s}.pkl").read_bytes()
            )
            preds = predict_positions(params, g_cfg, data, game.obs_dim)
            preds = {k: v * game.outcome_scale for k, v in preds.items()}
            for r in evaluate.error_table(pos, preds, edges, pass_mark):
                rows.append(dict(player=p, grader_seed=s, **r))
            rng = np.random.default_rng(0)
            for truth in evaluate.TRUTHS:
                if truth not in pos:
                    continue
                for name in g_cfg["names"]:
                    if name == "position" or "position" not in preds:
                        continue
                    g = evaluate.paired_gain(
                        pos, preds[name], preds["position"], truth, rng
                    )
                    gains.append(
                        dict(player=p, grader_seed=s, grader=name, truth=truth, **g)
                    )
    result = dict(
        label=cfg.get("label", ""),
        config=cfg,
        players=info,
        summary=evaluate.summarise(rows),
        gain_over_position=gains,
        gain_over_position_summary=evaluate.summarise_gains(gains, rows),
        rows=rows,
    )
    evaluate.write_json(root / "report.json", result)
    for i in info:
        print(json.dumps(i))
    print(
        f"{'grader':12s} {'truth':6s} {'rmse':>7s} {'ci95':>7s} {'bias':>7s} "
        f"{'f.accept':>8s} {'f.reject':>8s}"
    )
    for r in result["summary"]:
        if r["bin"] == "all":
            ci, fa, fr = (
                "-" if r[k] is None else f"{r[k]:.3f}"
                for k in ("ci95", "false_accept", "false_reject")
            )
            print(
                f"{r['grader']:12s} {r['truth']:6s} {r['rmse']:7.3f} {ci:>7s} "
                f"{r['bias']:7.3f} {fa:>8s} {fr:>8s}"
            )
    print("drop in squared error from position to the grader, paired")
    for r in result["gain_over_position_summary"]:
        ci = "-" if r["ci95"] is None else f"{r['ci95']:.4f}"
        print(
            f"{r['grader']:12s} {r['truth']:6s} {r['gain']:8.4f} {ci:>7s} "
            f"{100 * r['share']:6.1f}% better for {r['players_better']} of {r['players']}"
        )
    try:
        from gradelab.plot import plot_report
    except ImportError:
        print("matplotlib is missing, no figure made")
    else:
        plot_report(result, root / "error_by_turn.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
