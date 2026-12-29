"""Train players until one plays games that are decided.

In a game with a win or a loss, self-play can end with two players who avoid each other,
so that every game is a draw and there is nothing to grade. A config with

    pick: {max_draws: 0.1, games: 2048, candidates: 20}

takes the first candidate that draws at most this share of its games against itself.
Candidates are tried in a fixed order and looked at before any grader exists. All of
them are kept, and picked.json lists what was tried.
"""

import json
import shutil

import jax
import jax.numpy as jnp
import numpy as np

from gradelab import exploit, player


def share_of_draws(game, policy, games, seed):
    k_reset, k_play = jax.random.split(jax.random.PRNGKey(seed))
    start = jax.vmap(game.reset)(jax.random.split(k_reset, games))
    nobody = jnp.full(games, -1)  # one player has both seats

    @jax.jit
    def finish(gs):
        return exploit.play_on(game, policy, policy, k_play, gs, nobody)

    outcome = np.asarray(jax.vmap(game.outcome)(finish(start)))
    return float((outcome == outcome[:, :1]).all(1).mean())


def pick_player(game, cfg, p, folder):
    """Puts the first good candidate into `folder`, where later stages find it."""
    if (folder / "picked.json").exists():
        return
    rule, tried = cfg["pick"], []
    for i in range(rule["candidates"]):
        seed = 100 * (p + 1) + i
        place = folder / f"candidate_{seed}"
        params = player.train_player(game, cfg["player"], seed, place)
        policy = player.as_policy(game, cfg["player"], params)
        draws = share_of_draws(game, policy, rule["games"], seed)
        tried.append(dict(seed=seed, draws=draws))
        print(json.dumps(dict(player=p, **tried[-1])), flush=True)
        if draws <= rule["max_draws"]:
            for name in ("player.msgpack", "player_log.jsonl"):
                shutil.copy(place / name, folder / name)
            found = dict(picked=seed, rule=rule, tried=tried)
            (folder / "picked.json").write_text(json.dumps(found, indent=1))
            return
    raise RuntimeError(f"none of {len(tried)} candidates decides enough games: {tried}")
