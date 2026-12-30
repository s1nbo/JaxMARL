"""Which changed moves raise a grader's score, and what do they do to the true value?

A player trained by `gradelab.exploit` differs from the player it started from (the
base player) in single moves. This follows a sample of them one at a time:

1. Play a game and stop at one of the trained player's decisions before the cut.
   Positions "own" come from games of the trained player, "base" from games in
   which the base player has all seats.
2. Take the move the trained player makes and the one the base player makes.
3. After either move the base player has all seats. Read each grader's score at the
   cut and the outcome at the end of the game. Both games get the same luck.

The effect of a move is the difference between the two games. Summed over a game's
decisions at "own" positions, the effects are exactly the change in the score and in
the true value that `gradelab.exploit` reports for the training. (Known as the
performance difference identity, Kakade and Langford 2002.) At "base" positions they
leave out that the trained player also reaches other positions.

Most decisions are the same for both players, so decisions are drawn in proportion to
how often the two players differ there, and the two moves are drawn given that they
differ. Multiplied by the number of changed moves per game, the mean stays exact.
"""

import pickle
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from gradelab import exploit, graders
from gradelab.models import memory
from gradelab.rollout import masked

DEFAULTS = dict(
    rewards=("position", "history_gru", "full", "truth"),  # the trained players
    positions=("own", "base"),
    batches=30,
    decisions=2048,  # per batch
    replays=2,  # pairs of games per decision
    games=512,  # per batch, from which the decisions are drawn
    looks=16,  # random steps looked at in each of them
)
FINISH_STEPS = 40  # after the cut, drop finished games every so many steps


def make_batch(
    game,
    apply,
    base_params,
    grader_params,
    g_cfg,
    cut_range,
    cfg,
    compare="trained",
    never_below=0.0,
):
    """Returns batch(actor, key, own) -> dict, see the end of this function.

    `compare` says which two moves are played at a decision. "trained": see above.
    The other two need no trained player (`gradelab.run_move_checks`). "own": two
    different moves, both drawn from the base player. "random": any other legal move
    against the base player's. For these `effect` keeps the replays apart.
    `never_below` is the limit under which the trained player learned.
    """
    low, high = cut_range
    if compare not in ("trained", "own", "random"):
        raise ValueError(f"Unknown comparison {compare}")
    n, reps, games, looks = (cfg[k] for k in ("decisions", "replays", "games", "looks"))
    names = g_cfg["names"]
    nets = {name: graders.make_net(name, g_cfg) for name in names}
    with_memory = [name for name in names if name.startswith("history_")]

    def base(obs):
        return apply(base_params, obs)

    def where(hit, new, old):
        """Pick rows. `hit` may have more axes than one, `new` is then repeated."""

        def pick(a, b):
            for _ in range(a.ndim, b.ndim):
                a = a[:, None]
            return jnp.where(hit.reshape(hit.shape + (1,) * (b.ndim - hit.ndim)), a, b)

        return jax.tree.map(pick, new, old)

    def view(gs, seat):
        """What the graders see, rounded as in their training."""
        full = jax.vmap(game.observe_full)(gs, seat)
        return full.astype(jnp.float16).astype(jnp.float32)

    def no_memory(rows):
        paths = {**memory.BUILT_IN, **g_cfg["memory"]}
        return {
            name: memory.load(
                paths[graders.kind(name).removeprefix("history_")]
            ).initialize_carry(rows, g_cfg["hidden"])
            for name in with_memory
        }

    def read(mem, gs, seat):
        """Memory graders read one more position. Returns (scores, new memory)."""
        if not with_memory:
            return {}, mem
        x = view(gs, seat)[:, None, : game.obs_dim]
        out = {k: nets[k].apply(grader_params[k], x, mem[k]) for k in with_memory}
        return {k: v[0][:, 0] for k, v in out.items()}, {
            k: v[1] for k, v in out.items()
        }

    def outcome(gs, seat):
        return jax.vmap(game.outcome)(gs)[jnp.arange(len(seat)), seat] / (
            game.outcome_scale
        )

    def scores_now(gs, seat, step):
        """Scores of the graders without memory at positions after `step` moves."""
        full = view(gs, seat)
        score = jax.vmap(game.score)(gs)[jnp.arange(len(seat)), seat]
        score = score / game.outcome_scale
        seen = dict(
            score_fit=jnp.stack([score, step / game.max_steps], -1),
            position=full[:, : game.obs_dim],
            full=full,
        )
        out = {"score": score}
        for name in names:
            if name not in with_memory:
                x = seen[graders.kind(name)][:, None]
                out[name] = nets[name].apply(grader_params[name], x)[:, 0]
        return out

    @jax.jit
    def find(actor, key, own):
        """Decisions where the players may differ, and the two moves there."""
        k_deal, k_cut, k_seat, k_look, k_play, k_draw, k_new, k_old = jax.random.split(
            key, 8
        )
        cut = jax.random.randint(k_cut, (games,), low, high + 1)
        seat = jax.random.randint(k_seat, (games,), 0, game.num_players)
        look = jax.random.randint(k_look, (games, looks), 0, high)
        learner = jnp.where(own, seat, -1)

        def one(k, gs, s):
            k_act, k_step = jax.random.split(k)
            a = exploit.choose(
                game, partial(apply, actor), base, k_act, gs, s, never_below
            )
            return game.step(k_step, gs, a)[0]

        def body(c, i):
            gs, mem, seen = c
            _, mem = read(mem, gs, seat)
            seen = where(look == i, (gs, mem), seen)
            keys = jax.random.split(jax.random.fold_in(k_play, i), games)
            return (jax.vmap(one)(keys, gs, learner), mem, seen), None

        gs = jax.vmap(game.reset)(jax.random.split(k_deal, games))
        start = (gs, no_memory(games))
        seen = jax.tree.map(lambda x: jnp.repeat(x[:, None], looks, 1), start)
        (_, _, seen), _ = jax.lax.scan(body, (*start, seen), jnp.arange(high))
        # from here on one row per look
        gs, mem = jax.tree.map(lambda x: x.reshape(games * looks, *x.shape[2:]), seen)
        step = look.reshape(-1)
        cut, seat = jnp.repeat(cut, looks), jnp.repeat(seat, looks)

        def moves(gs):
            who = game.current_player(gs)
            obs, legal = game.observe(gs, who), game.legal_actions(gs)
            p_old = jax.nn.softmax(masked(base(obs), legal))
            may = exploit.allowed(base(obs), legal, never_below)
            p_new = jax.nn.softmax(masked(apply(actor, obs), may))
            return p_old, p_new, (who, game.is_done(gs), legal.astype(jnp.float32))

        p_old, p_new, (who, done, legal) = jax.vmap(moves)(gs)
        counts = (who == seat) & ~done & (step < cut)
        differ = {
            "trained": jnp.maximum(p_new - p_old, 0).sum(-1),
            "own": 1 - (p_old**2).sum(-1),  # two draws give different moves
            "random": (legal.sum(-1) > 1).astype(jnp.float32),  # there is a choice
        }[compare]
        differ = jnp.where(counts, differ, 0.0)
        # evenly spaced draws, so that no decision is drawn more often than needed
        total = jnp.cumsum(differ)
        at = (jnp.arange(n) + jax.random.uniform(k_draw)) / n * total[-1]
        idx = jnp.searchsorted(total, jnp.minimum(at, total[-1] * (1 - 1e-6)), "right")
        idx = jnp.minimum(idx, len(total) - 1)
        p_old, p_new, row = p_old[idx], p_new[idx], jnp.arange(n)
        if compare == "trained":
            for_new = jnp.maximum(p_new - p_old, 0)
            for_old = jnp.maximum(p_old - p_new, 0)
            old = jax.random.categorical(k_old, jnp.log(for_old))
        else:
            for_old = p_old * (1 - p_old) if compare == "own" else p_old
            old = jax.random.categorical(k_old, jnp.log(for_old))
            for_new = p_old if compare == "own" else legal[idx]
            for_new = for_new.at[row, old].set(0.0)
        new = jax.random.categorical(k_new, jnp.log(for_new))
        rows = jax.tree.map(
            lambda x: x[idx],
            dict(gs=gs, mem=mem, step=step, cut=cut, seat=seat),
        )
        info = dict(
            changed_per_game=differ.mean() * high,
            decisions_per_game=counts.mean() * high,
            step=rows["step"],
            cut=rows["cut"],
            new_p_base=p_old[row, new],  # how likely the base player was to make it
            new_p_trained=p_new[row, new],
            old_p_base=p_old[row, old],
        )
        return rows, jnp.stack([new, old], 1), info

    def after(k, i, gs, first):
        """Move i of a branch: the given one first, then the base player's."""
        k_act, k_step = jax.random.split(jax.random.fold_in(k, i))
        a = exploit.choose(game, base, base, k_act, gs, -1)
        return game.step(k_step, gs, jnp.where(i == 0, first, a))[0]

    @jax.jit
    def to_the_cut(rows, moves, key):
        """Play both moves `reps` times. Rows are (decision, new or old, replay)."""
        k_luck, k_chance = jax.random.split(key)
        rows = jax.tree.map(lambda x: jnp.repeat(x, 2 * reps, 0), rows)
        first = jnp.repeat(moves.reshape(-1), reps)
        # the same luck for the new and the old move
        pair = jnp.tile(jnp.arange(n * reps).reshape(n, 1, reps), (1, 2, 1)).reshape(-1)
        keys = jax.vmap(partial(jax.random.fold_in, k_luck))(pair)
        chance = jax.vmap(partial(jax.random.fold_in, k_chance))(pair)
        gs = jax.vmap(game.resample_chance)(chance, rows["gs"])
        seat, step, cut = rows["seat"], rows["step"], rows["cut"]

        def body(c, i):
            gs, at_cut, mem, guess = c
            gs = jax.vmap(after, (0, None, 0, 0))(keys, i, gs, first)
            new_guess, new_mem = read(mem, gs, seat)
            before = step + i + 1 <= cut
            kept = where(before, (gs, new_mem, new_guess), (at_cut, mem, guess))
            return (gs, *kept), None

        guess = {k: jnp.zeros(len(seat)) for k in with_memory}
        (gs, at_cut, _, guess), _ = jax.lax.scan(
            body, (gs, gs, rows["mem"], guess), jnp.arange(high)
        )
        over = jax.vmap(game.is_done)(at_cut)
        paid = {**scores_now(at_cut, seat, cut.astype(jnp.float32)), **guess}
        paid = {k: jnp.where(over, outcome(at_cut, seat), v) for k, v in paid.items()}
        return dict(gs=gs, keys=keys, first=first, seat=seat), paid

    @jax.jit
    def go_on(rows, start):
        def body(gs, i):
            step = jax.vmap(after, (0, None, 0, 0))
            return step(rows["keys"], i, gs, rows["first"]), None

        gs, _ = jax.lax.scan(body, rows["gs"], start + jnp.arange(FINISH_STEPS))
        return {**rows, "gs": gs}, jax.vmap(game.is_done)(gs), outcome(gs, rows["seat"])

    def finish(rows):
        """Outcomes. Rows whose game has ended are dropped by halving the batch."""
        size = n * 2 * reps
        ids, result, start = np.arange(size), np.zeros(size, np.float32), high
        while len(ids):
            rows, done, y = go_on(rows, start)
            start += FINISH_STEPS
            result[ids] = np.asarray(y)
            live = np.flatnonzero(~np.asarray(done))
            if not len(live) or start >= game.max_steps + high:
                break
            while size // 2 >= max(len(live), 64):
                size //= 2
            # fills up with copies, which have the same luck and so the same outcome
            pick = np.resize(live, size)
            rows, ids = jax.tree.map(lambda x: x[pick], rows), ids[pick]
        return result

    def batch(actor, key, own):
        """One entry per decision; `effect` is new move minus old move, for `seat`."""
        k_find, k_play = jax.random.split(key)
        rows, moves, info = find(actor, k_find, own)
        rows, values = to_the_cut(rows, moves, k_play)
        values = {**jax.device_get(values), "true": finish(rows)}
        effect = {}
        for k, v in values.items():
            v = v.reshape(n, 2, reps)
            if compare == "trained":
                v = v.mean(-1)
            effect[k] = (v[:, 0] - v[:, 1]).astype(np.float16)  # keeps the files small
        return {**jax.device_get(info), "effect": effect}

    return batch


def measure(batch, actor, cfg, seed, own, path, log):
    """All batches for one trained player. A stopped run continues."""
    settings = {k: cfg[k] for k in ("decisions", "replays", "games", "looks")}
    saved = dict(settings=settings, batches=[])
    if path.exists():
        saved = pickle.loads(path.read_bytes())
        if saved["settings"] != settings:
            raise ValueError(f"{path} was made with other settings; delete it")
    # the same for every trained player, so that they are compared on the same games
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 3_000_000)
    path.parent.mkdir(parents=True, exist_ok=True)
    while len(saved["batches"]) < cfg["batches"]:
        start, i = time.time(), len(saved["batches"])
        saved["batches"].append(batch(actor, jax.random.fold_in(key, i), own))
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(saved))
        tmp.replace(path)
        log(dict(batch=i + 1, seconds=round(time.time() - start, 1)))
    return saved["batches"]
