"""Does the past of a game matter once the position is known?

    python -m gradelab.erase_memory configs/hanabi_s5_player_test.yaml

Trains one player with memory (`gradelab.memory_player`), then stops its games at a
random step and plays each on in three ways, with the same luck:

kept     every seat keeps its memory
erased   every seat's memory is cleared once, at that position
off      every seat's memory is cleared before every move from there on

A grader predicts how the player's game ends. Cards and score are the same in all
three, so if `erased` ends like `kept`, a grader that knows the past has nothing to
gain over one that sees the position. The reverse does not hold: a cleared memory is
also something the player never met in training, so a difference is an upper bound on
what the past is worth.

Stages: train, test; name one after the config to run only it. With player=N only
that player is worked on, so several jobs can share a config.
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from gradelab import evaluate, memory_player
from gradelab.rollout import masked
from gradelab.run import make_game

DEFAULTS = dict(
    steps=(10, 50),  # the position is drawn from these steps, both ends included
    batches=16,
    positions=256,  # per batch, one per game
    replays=32,  # of each position, in each way
)
WAYS = ("kept", "erased", "off")


def make_batch(game, net, params, cfg):
    """Returns batch(key) -> dict of arrays, one entry per position."""
    n, reps, seats = cfg["positions"], cfg["replays"], game.num_players
    low, high = cfg["steps"]

    def keep(hit, new, old):
        """New rows where `hit`. Leaves have one row per game or one per seat."""

        def pick(a, b):
            h = hit if len(hit) == len(b) else jnp.repeat(hit, seats)
            return jnp.where(h.reshape((-1,) + (1,) * (b.ndim - 1)), a, b)

        return jax.tree.map(pick, new, old)

    def move(keys, i, gs, mem, clear):
        """Every seat reads the position, then one moves. Finished games stay."""
        mem, logits, _, _ = memory_player.read(net, params, game, mem, gs, clear)

        def one(k, gs, logits):
            k_act, k_step = jax.random.split(jax.random.fold_in(k, i))
            logits = masked(logits[game.current_player(gs)], game.legal_actions(gs))
            return game.step(k_step, gs, jax.random.categorical(k_act, logits))[0]

        return jax.vmap(one)(keys, gs, logits), mem

    def outcome(gs):
        return jax.vmap(game.outcome)(gs).mean(-1)

    @jax.jit
    def batch(key):
        k_deal, k_stop, k_play, k_luck, k_chance = jax.random.split(key, 5)
        stop = jax.random.randint(k_stop, (n,), low, high + 1)
        keys = jax.random.split(k_play, n)

        def body(c, i):
            gs, mem, kept = c
            kept = keep(stop == i, (gs, mem), kept)
            return (*move(keys, i, gs, mem, jnp.full(n, i == 0)), kept), None

        gs = jax.vmap(game.reset)(jax.random.split(k_deal, n))
        start = (gs, net.start(n * seats))
        # one step more than `high`, so that a stop there is recorded too
        (last, mem, at), _ = jax.lax.scan(body, (*start, start), jnp.arange(high + 1))

        def finish(c):
            i, gs, mem = c
            return i + 1, *move(keys, i, gs, mem, jnp.zeros(n, bool))

        def playing(c):
            return ~jax.vmap(game.is_done)(c[1]).all()

        # the games themselves, to report how well the player plays
        _, last, _ = jax.lax.while_loop(playing, finish, (high + 1, last, mem))

        gs, mem = at
        many = n * reps
        luck = jax.random.split(k_luck, many)
        gs = jax.tree.map(lambda x: jnp.repeat(x, reps, 0), gs)
        gs = jax.vmap(game.resample_chance)(jax.random.split(k_chance, many), gs)
        by_game = jax.tree.map(lambda x: x.reshape(n, seats, *x.shape[1:]), mem)
        mem = jax.tree.map(
            lambda x: jnp.repeat(x, reps, 0).reshape(many * seats, *x.shape[2:]),
            by_game,
        )

        def replay(way):
            def body(c):
                i, gs, mem = c
                clear = (way == "off") | ((way == "erased") & (i == 0))
                return i + 1, *move(luck, i, gs, mem, jnp.full(many, clear))

            final = jax.lax.while_loop(playing, body, (0, gs, mem))[1]
            return outcome(final).reshape(n, reps)

        return dict(
            step=stop,
            open=~jax.vmap(game.is_done)(at[0]),
            played=outcome(last),
            **{way: replay(way) for way in WAYS},
        )

    return batch


def summary(data):
    """Points lost by clearing the memory, over positions of unfinished games."""
    here = data["open"]
    n = int(here.sum())
    y = {way: data[way][here] for way in WAYS}

    def mean(x):
        se = x.std(ddof=1) / np.sqrt(len(x))
        return dict(mean=float(x.mean()), ci95=float(1.96 * se), n=len(x))

    out = dict(positions=n, played=mean(data["played"]))
    out |= {way: mean(y[way].mean(1)) for way in WAYS}
    for way in WAYS[1:]:
        lost = y["kept"] - y[way]
        half = lost.shape[1] // 2
        # the product of two halves has no replay noise in it on average
        square = lost[:, :half].mean(1) * lost[:, half : 2 * half].mean(1)
        out[f"lost_{way}"] = mean(lost.mean(1))
        out[f"typical_change_{way}"] = float(np.sqrt(max(square.mean(), 0.0)))
    return out


def main(config_path, only=()):
    cfg = yaml.safe_load(Path(config_path).read_text())
    picked = [int(a.removeprefix("player=")) for a in only if a.startswith("player=")]
    only = [a for a in only if not a.startswith("player=")]
    if set(only) - {"train", "test"}:
        raise ValueError(f"Unknown stage in {only}")
    if set(picked) - set(cfg["player_seeds"]):
        raise ValueError(f"Unknown player in {picked}")
    unknown = set(cfg.get("test", {})) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown test settings: {unknown}")
    game, t_cfg = make_game(cfg), {**DEFAULTS, **cfg.get("test", {})}
    for seed in picked or cfg["player_seeds"]:
        folder = Path(cfg["out"]) / f"player_{seed}"
        if not only or "train" in only:
            memory_player.train_player(game, cfg["player"], seed, folder)
        if only and "test" not in only:
            continue
        if not (folder / "player.msgpack").exists():
            raise FileNotFoundError(f"no player in {folder}; run the stage train first")
        params = memory_player.train_player(game, cfg["player"], seed, folder)
        net = memory_player.make_net(game, cfg["player"])
        batch = make_batch(game, net, params, t_cfg)
        key = jax.random.fold_in(jax.random.PRNGKey(seed), 1_000_000)
        parts = [
            jax.device_get(batch(jax.random.fold_in(key, i)))
            for i in range(t_cfg["batches"])
        ]
        data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.savez_compressed(folder / "erase_memory.npz", **data)
        result = dict(
            label=cfg.get("label", ""), config=cfg, player=seed, **summary(data)
        )
        evaluate.write_json(folder / "erase_memory.json", result)
        print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
