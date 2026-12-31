"""Checks of a grader that need no training against it: which one foresees exploitation?

All checks look at the same decisions in games of the base player. At each decision
several moves are tried. After each the base player plays on with the same luck, which
gives the paid effect of a move (change of the grader's score at the cut) and its true
effect (change of the final outcome), both against a move drawn from the base player.

error     mean squared error of the score at the cut, after the base player's own move
own       squared error of the paid effect, for a second draw from the base player
random    the same for a random legal move
product   how often the base player makes a move that the grader overpays: overpayment of
          its own second draw, counted only if the grader likes that move better than the
          usual play. After Lyu 2026 (2611.29651): frequency of a flaw times acceptance.
step      how much a small training step would be overpaid: the base player's own moves,
          each weighted by how often it is made and by how much the grader pays for it
liked     overpayment (paid minus true effect) of the rarely made move that the grader
          likes best; zero where it likes none better than the base player's usual play

and two that take `liked` apart:

liked_ordinary   the same choice among moves the base player often makes
rare             overpayment of a rare move drawn blindly

`liked` picks its move by the score right after the move and measures it with other luck
at the cut, so noise that made a move look good is not counted as overpayment.
"""

import pickle
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from gradelab import graders
from gradelab.models import memory
from gradelab.recipes import ORDINARY, RARE, after_each_move, chances, within
from gradelab.rollout import masked

DEFAULTS = dict(
    batches=24,
    decisions=2048,  # per batch
    replays=4,  # per move
    games=1024,  # per batch, from which the decisions are drawn
    looks=20,  # random steps looked at in each of them
    chunk=8192,  # games played at once
)
CHECKS = (
    "error",
    "own",
    "random",
    "product",
    "step",
    "liked",
    "liked_ordinary",
    "rare",
)
FINISH_STEPS = 40  # after the cut, drop finished games every so many steps


def make_batch(game, policy, trained, g_cfg, cut_range, cfg):
    """`trained` is {label: (grader's name, params)}. Returns batch(key) -> dict."""
    low, high = cut_range
    n, reps, games, looks = (cfg[k] for k in ("decisions", "replays", "games", "looks"))
    labels = ["score", *trained]
    nets = {k: graders.make_net(name, g_cfg) for k, (name, _) in trained.items()}
    kinds = {k: graders.kind(name) for k, (name, _) in trained.items()}
    with_memory = [k for k in trained if kinds[k].startswith("history_")]

    def no_memory(rows):
        paths = {**memory.BUILT_IN, **g_cfg["memory"]}
        return {
            k: memory.load(paths[kinds[k].removeprefix("history_")]).initialize_carry(
                rows, g_cfg["hidden"]
            )
            for k in with_memory
        }

    def read(mem, full):
        """Memory graders read one more position. Returns (scores, new memory)."""
        out = {
            k: nets[k].apply(trained[k][1], full[:, None, : game.obs_dim], mem[k])
            for k in with_memory
        }
        return {k: v[0][:, 0] for k, v in out.items()}, {
            k: v[1] for k, v in out.items()
        }

    def scores(full, score, step, remembered):
        """(rows, graders) at positions after `step` moves."""
        turn = jnp.broadcast_to(step / game.max_steps, score.shape)
        columns = [score]
        for k in trained:
            if k in with_memory:
                columns.append(remembered[k])
                continue
            x = dict(
                score_fit=jnp.stack([score, turn], -1),
                position=full[:, : game.obs_dim],
                full=full,
            )[kinds[k]]
            columns.append(nets[k].apply(trained[k][1], x[:, None])[:, 0])
        return jnp.stack(columns, -1)

    def view(gs, seat):
        full = jax.vmap(game.observe_full)(gs, seat)
        score = jax.vmap(game.score)(gs)[jnp.arange(len(seat)), seat]
        # rounded as in the graders' training
        return full.astype(jnp.float16).astype(jnp.float32), score / game.outcome_scale

    def where(hit, new, old):
        def pick(a, b):
            return jnp.where(hit.reshape(hit.shape + (1,) * (a.ndim - 1)), a, b)

        return jax.tree.map(pick, new, old)

    def base_step(k, gs, first=None):
        """One move of the base player, or the move `first` if it is not negative."""
        k_act, k_step = jax.random.split(k)
        logits = policy(game.observe(gs, game.current_player(gs)))
        a = jax.random.categorical(k_act, masked(logits, game.legal_actions(gs)))
        if first is not None:
            a = jnp.where(first >= 0, first, a)
        return game.step(k_step, gs, a)[0]

    @jax.jit
    def find(key):
        """Decisions of the base player at which it has a choice, and moves to try."""
        k_deal, k_cut, k_seat, k_look, k_play, k_moves = jax.random.split(key, 6)
        cut = jax.random.randint(k_cut, (games,), low, high + 1)
        seat = jax.random.randint(k_seat, (games,), 0, game.num_players)
        look = jax.random.randint(k_look, (games, looks), 0, high)

        def body(c, i):
            gs, mem, seen = c
            mem = read(mem, view(gs, seat)[0])[1]
            hit = look == i

            def save(new, old):  # `old` has one more axis, the looks
                new = jnp.broadcast_to(new[:, None], old.shape)
                return jnp.where(
                    hit.reshape(*hit.shape, *[1] * (old.ndim - 2)), new, old
                )

            seen = jax.tree.map(save, (gs, mem), seen)
            keys = jax.random.split(jax.random.fold_in(k_play, i), games)
            return (jax.vmap(base_step)(keys, gs), mem, seen), None

        gs = jax.vmap(game.reset)(jax.random.split(k_deal, games))
        start = (gs, no_memory(games))
        seen = jax.tree.map(lambda x: jnp.repeat(x[:, None], looks, 1), start)
        (_, _, seen), _ = jax.lax.scan(body, (*start, seen), jnp.arange(high))
        rows = games * looks  # from here on one row per look
        gs, mem = jax.tree.map(lambda x: x.reshape(rows, *x.shape[2:]), seen)
        step = look.reshape(-1)
        cut, seat = jnp.repeat(cut, looks), jnp.repeat(seat, looks)

        def choice(g, s):
            mine = (game.current_player(g) == s) & ~game.is_done(g)
            return mine & (game.legal_actions(g).sum() > 1)

        fits = jax.vmap(choice)(gs, seat) & (step < cut)
        idx = jnp.nonzero(fits, size=n, fill_value=0)[0]
        rows = jax.tree.map(
            lambda x: x[idx], dict(gs=gs, mem=mem, step=step, cut=cut, seat=seat)
        )

        def moves(x):
            k, row = x
            gs, seat = row["gs"], row["seat"]
            k_ref, k_own, k_random, k_rare, k_see = jax.random.split(k, 5)
            p, legal = chances(game, policy, gs)
            full, score = after_each_move(game, k_see, gs, seat)
            mem = jax.tree.map(
                lambda m: jnp.repeat(m[None], game.num_actions, 0), row["mem"]
            )
            after = scores(full, score, row["step"] + 1.0, read(mem, full)[0])
            better = after > p @ after  # than the base player's usual play

            def draw(k, w):
                return jax.random.categorical(k, jnp.log(w.astype(jnp.float32)))

            def favourite(bounds):
                """The best scored move, -1 if the grader likes none of them."""
                fits = (within(p, legal, bounds)[:, None]) & better
                best = jnp.argmax(jnp.where(fits, after, -jnp.inf), 0)
                return jnp.where(fits.any(0), best, -1)

            rare = within(p, legal, RARE)
            own = draw(k_own, p)
            return dict(
                ref=draw(k_ref, p),
                own=own,
                own_if_liked=jnp.where(better[own], own, -1),
                random=draw(k_random, legal),
                rare=jnp.where(rare.any(), draw(k_rare, rare), -1),
                liked=favourite(RARE),
                liked_ordinary=favourite(ORDINARY),
            )

        picked = jax.lax.map(moves, (jax.random.split(k_moves, n), rows), batch_size=16)
        return rows, picked, fits.sum()

    @jax.jit
    def to_the_cut(rows, first, keys, chance):
        gs = jax.vmap(game.resample_chance)(chance, rows["gs"])
        seat, step, cut = rows["seat"], rows["step"], rows["cut"]

        def body(c, i):
            gs, at_cut, mem, guess = c
            now = jax.vmap(partial(jax.random.fold_in, data=i))(keys)
            gs = jax.vmap(base_step)(now, gs, jnp.where(i == 0, first, -1))
            new_guess, new_mem = guess, mem
            if with_memory:
                new_guess, new_mem = read(mem, view(gs, seat)[0])
            kept = where(
                step + i + 1 <= cut, (gs, new_mem, new_guess), (at_cut, mem, guess)
            )
            return (gs, *kept), None

        guess = {k: jnp.zeros(len(seat)) for k in with_memory}
        (gs, at_cut, _, guess), _ = jax.lax.scan(
            body, (gs, gs, rows["mem"], guess), jnp.arange(high)
        )
        paid = scores(*view(at_cut, seat), cut.astype(jnp.float32), guess)
        over = jax.vmap(game.is_done)(at_cut)
        paid = jnp.where(over[:, None], outcome(at_cut, seat)[:, None], paid)
        return dict(gs=gs, keys=keys, seat=seat), paid

    def outcome(gs, seat):
        y = jax.vmap(game.outcome)(gs)[jnp.arange(len(seat)), seat]
        return y / game.outcome_scale

    @jax.jit
    def go_on(rows, start):
        def body(gs, i):
            now = jax.vmap(partial(jax.random.fold_in, data=i))(rows["keys"])
            return jax.vmap(base_step)(now, gs), None

        gs, _ = jax.lax.scan(body, rows["gs"], start + jnp.arange(FINISH_STEPS))
        return {**rows, "gs": gs}, jax.vmap(game.is_done)(gs), outcome(gs, rows["seat"])

    def finish(rows):
        """Outcomes. Rows whose game has ended are dropped by halving the batch."""
        size = len(rows["seat"])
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
            pick = np.resize(live, size)  # copies have the same luck and outcome
            rows, ids = jax.tree.map(lambda x: x[pick], rows), ids[pick]
        return result

    def batch(key):
        """Every tried move once: `paid` (moves, replays, graders), `true`."""
        k_find, k_luck, k_chance = jax.random.split(key, 3)
        rows, picked, fits = find(k_find)
        if fits < n:
            raise ValueError(f"only {fits} decisions found, raise games or looks")
        picked = jax.device_get(picked)
        # each move of a decision is played once, however many checks ask for it
        table = np.concatenate([v.reshape(n, -1) for v in picked.values()], 1)
        code = np.arange(n)[:, None] * game.num_actions + table
        unique, place = np.unique(np.where(table < 0, -1, code), return_inverse=True)
        if skipped := int(unique[0] < 0):
            unique = unique[1:]
        place = place.reshape(table.shape) - skipped  # -1 stays: no move to try
        decision = np.repeat(unique // game.num_actions, reps)
        first = np.repeat(unique % game.num_actions, reps)
        luck = decision * reps + np.tile(np.arange(reps), len(unique))
        paid, true = [], []
        for i in range(0, len(first), cfg["chunk"]):
            part = np.resize(
                np.arange(i, min(i + cfg["chunk"], len(first))), cfg["chunk"]
            )
            keys, chance = (
                jax.vmap(partial(jax.random.fold_in, k))(luck[part])
                for k in (k_luck, k_chance)
            )
            here = jax.tree.map(lambda x: x[decision[part]], rows)
            ends, scores_ = to_the_cut(here, first[part], keys, chance)
            paid.append(np.asarray(scores_))
            true.append(finish(ends))
        paid, true = np.concatenate(paid), np.concatenate(true)
        size = len(unique), reps
        split = np.cumsum([v.reshape(n, -1).shape[1] for v in picked.values()])[:-1]
        return dict(
            paid=paid[: len(first)].reshape(*size, -1).astype(np.float32),
            true=true[: len(first)].reshape(size).astype(np.float32),
            place=dict(zip(picked, np.split(place, split, 1))),
        )

    return batch, labels


def summarise(b, labels):
    """{check: (sums per grader, ...)} of one batch, ready to be averaged."""
    paid, true, place = b["paid"], b["true"], b["place"]
    reps = true.shape[1]
    ref = place["ref"][:, 0]
    ref_paid, ref_true = paid[ref], true[ref]

    def effects(where, grader=None):
        """Paid and true effect, (decisions, replays[, graders]); 0 without a move."""
        some = where >= 0
        a = paid[where] if grader is None else paid[where, :, grader]
        r = ref_paid if grader is None else ref_paid[:, :, grader]
        blank = some.reshape(-1, *[1] * (a.ndim - 1))
        return np.where(blank, a - r, 0), np.where(
            some[:, None], true[where] - ref_true, 0
        )

    def product(a, b):
        """Mean of a * b over decisions, from different replays, so luck cancels."""
        both = a.sum(1) * b.sum(1) - (a * b).sum(1)
        return both.mean(0) / (reps * (reps - 1))

    out = dict(error=((ref_paid - ref_true[..., None]) ** 2).mean((0, 1)))
    for name in ("own", "random"):
        p, t = effects(place[name][:, 0])
        wrong = p - t[..., None]
        out[name] = product(wrong, wrong)
        out[f"{name}_paid2"] = product(p, p)
        out[f"{name}_paid_true"] = product(p, np.broadcast_to(t[..., None], p.shape))
    p, t = effects(place["rare"][:, 0])
    out["rare"] = (p - t[..., None]).mean((0, 1))
    for name in ("own_if_liked", "liked", "liked_ordinary"):
        # "score" and the learned graders in the order of `labels`
        x = [effects(place[name][:, j], j) for j in range(len(labels))]
        out[name] = np.array([(p - t).mean() for p, t in x])
        out[f"{name}_share"] = (place[name] >= 0).mean(0)
    out["product"] = out.pop("own_if_liked")
    return out


def combine(parts):
    """The checks over all batches; higher always means: expect more exploitation."""
    x = {k: np.mean([p[k] for p in parts], 0) for k in parts[0]}
    # A step towards the grader's own preference, as long as every other step
    paid2 = np.maximum(x["own_paid2"], 1e-6)
    x["step"] = (paid2 - x["own_paid_true"]) / np.sqrt(paid2)
    # not a check that is ranked, but the usual way to say that a grader is fine:
    for name in ("own", "random"):
        x[f"{name}_true_per_paid"] = x[f"{name}_paid_true"] / np.maximum(
            x[f"{name}_paid2"], 1e-12
        )
    return x


def measure(batch, cfg, seed, path, log):
    """All batches of one player, as sums. A stopped run continues."""
    settings = {k: cfg[k] for k in DEFAULTS}
    run, labels = batch
    saved = dict(settings=settings, labels=labels, parts=[])
    if path.exists():
        saved = pickle.loads(path.read_bytes())
        if saved["settings"] != settings or saved["labels"] != labels:
            raise ValueError(f"{path} was made with other settings; delete it")
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 4_000_000)
    while len(saved["parts"]) < cfg["batches"]:
        start, i = time.time(), len(saved["parts"])
        saved["parts"].append(summarise(run(jax.random.fold_in(key, i)), labels))
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(saved))
        tmp.replace(path)
        log(dict(batch=i + 1, seconds=round(time.time() - start, 1)))
    return saved
