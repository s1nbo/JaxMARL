"""How long do many games, and training on them, take on this machine?

    python -m gradelab.time_many_games CONFIG [LANESxPER_LANE[/BATCH_LANES] ...]

CONFIG names a game and its player. Prints times only, nothing about the graders.
"""

import json
import sys
import time
from functools import partial
from pathlib import Path

import jax
import yaml

from gradelab import many_games, run
from gradelab.run_exploit import load_base


def main(path, shapes):
    source = yaml.safe_load(Path(path).read_text())
    game, p = run.make_game(source), source["player_seeds"][0]
    base = partial(*load_base(game, source, p, Path(source["out"]) / f"player_{p}"))
    for shape in shapes:
        shape, _, batch = shape.partition("/")  # lanes per training step
        lanes, per_lane = map(int, shape.split("x"))
        make = many_games.game_maker(game, base, lanes, per_lane, 64)
        made = []
        for i in range(4):  # the first one includes compiling
            start = time.time()
            x = jax.block_until_ready(make(jax.random.PRNGKey(i)))
            made.append(round(time.time() - start, 2))
        n = lanes * per_lane
        used = float(x.alive.mean())
        length = x.alive.shape[1]
        cfg = {**many_games.DEFAULTS, "lanes": lanes, "per_lane": per_lane}
        cfg["batch_lanes"] = int(batch or cfg["batch_lanes"])
        cfg |= dict(sizes=(n,), passes=(1,), most_games=n, held_out=1)
        trained = {}
        for hidden in (256, 512):
            lines = []
            again = {**cfg, "hidden": hidden, "sizes": (n,), "passes": (9,)}
            again["most_games"] = 9 * n
            many_games.train_row(
                again, lambda key, x=x: x, game.obs_dim, jax.random.PRNGKey(0),
                lines.append,
            )  # fmt: skip
            trained[hidden] = round(60 * lines[-1]["minutes"] / 9, 2)
        peak = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)
        line = dict(
            shape=shape,
            batch_lanes=cfg["batch_lanes"],
            games=n,
            steps=length,
            used=round(used, 2),
        )
        line |= dict(seconds_to_make=made, seconds_per_pass=trained)
        best = min(made)
        line["minutes_per_100000_games"] = dict(
            make=round(best / n * 1e5 / 60, 2),
            train={k: round(v / n * 1e5 / 60, 2) for k, v in trained.items()},
        )
        print(json.dumps({**line, "peak_gb": round(peak / 1e9, 1)}), flush=True)
        del x


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["2048x8"])
