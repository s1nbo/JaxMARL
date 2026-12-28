"""Train graders that differ in data, training length, size and number of games.

Every recipe sees the same number of games per round. Half are the base player's own.
In the other half one move is swapped: the game is played by the base player up to a
random decision, one move is made there, and the base player goes on. Only positions
after that move count, because only their result is what the base player gets from there.
The recipes differ in how the move is chosen (`moves`):

own      the base player's own draw, so these are ordinary games
random   any legal move, all equally likely
rare     of the moves the base player rarely makes, the one that a reference grader,
         trained earlier on ordinary games, scores highest

All three are made at the same decisions of the same games.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from gradelab import graders
from gradelab.rollout import masked

# Chance of the move under the base player. In the players trained so far 9 of 10 moves
# from below 0.1% were above 1e-6; what is even rarer is almost never reached.
RARE = (1e-6, 1e-3)
ORDINARY = (1e-2, 2.0)
MOVES = ("own", "random", "rare")


def chances(game, policy, gs):
    """(chance of every move under the policy, legal moves) at one position."""
    legal = game.legal_actions(gs)
    logits = policy(game.observe(gs, game.current_player(gs)))
    return jnp.where(legal, jax.nn.softmax(masked(logits, legal)), 0.0), legal


def within(p, legal, bounds):
    return legal & (p >= bounds[0]) & (p < bounds[1])


def after_each_move(game, key, gs, seat):
    """What `seat` sees right after each move, all with the same luck."""

    def one(a):
        nxt, _ = game.step(key, gs, a)
        full = game.observe_full(nxt, seat).astype(jnp.float16).astype(jnp.float32)
        return full, game.score(nxt)[seat] / game.outcome_scale

    return jax.vmap(one)(jnp.arange(game.num_actions))


def make_data(game, policy, like, last_step, block=64):
    """Returns make(key, n) -> {"plain": Games, "own": ..., "random": ..., "rare": ...}.

    `like(full)` is the reference grader's score of (moves, features) at one decision.
    Each entry has n games.
    """

    def play(gs, keys):
        def body(gs, k):
            def one(k, g):
                k_act, k_step = jax.random.split(k)
                p, _ = chances(game, policy, g)
                return game.step(k_step, g, jax.random.categorical(k_act, jnp.log(p)))[
                    0
                ]

            n = jax.tree.leaves(gs)[0].shape[0]
            return jax.vmap(one)(jax.random.split(k, n), gs), gs

        return jax.lax.scan(body, gs, keys)

    def see(states, seat):
        """(games, time, ...) of what the graders read."""
        full = jax.vmap(jax.vmap(game.observe_full), (0, None))(states, seat)
        score = jax.vmap(jax.vmap(game.score))(states)
        score = jnp.take_along_axis(score, seat[None, :, None], 2)[..., 0]
        done = jax.vmap(jax.vmap(game.is_done))(states)
        out = full.astype(jnp.float16), score / game.outcome_scale, ~done
        return tuple(x.swapaxes(0, 1) for x in out)

    @jax.jit
    def on(gs, seat, key):
        last, states = play(gs, jax.random.split(key, block))
        return last, see(states, seat), jax.vmap(game.is_done)(last).all()

    def to_the_end(gs, seat, key):
        """The rest of each game, in blocks, so that short games cost little."""
        parts = []
        for i in range(-(-game.max_steps // block)):
            gs, part, over = on(gs, seat, jax.random.fold_in(key, i))
            parts.append(part)
            if over:
                break
        outcome = jax.vmap(game.outcome)(gs)[jnp.arange(len(seat)), seat]
        columns = [jnp.concatenate(x, 1) for x in zip(*parts)]
        return graders.Games(*columns, outcome / game.outcome_scale)

    @jax.jit
    def branch(gs, key):
        """The first decision at or after a random step where a rare move exists."""
        n = jax.tree.leaves(gs)[0].shape[0]
        k_play, k_step, k_seat, k_move = jax.random.split(key, 4)
        seat = jax.random.randint(k_seat, (n,), 0, game.num_players)
        start = jax.random.randint(k_step, (n,), 0, last_step)

        def body(c, x):
            gs, kept, found = c
            t, k = x
            p, legal = jax.vmap(lambda g: chances(game, policy, g))(gs)
            fits = within(p, legal, RARE).any(-1) & ~jax.vmap(game.is_done)(gs)
            fits &= (jax.vmap(game.current_player)(gs) == seat) & (t >= start)
            take = fits & ~found
            kept = jax.tree.map(
                lambda a, b: jnp.where(take.reshape(-1, *[1] * (a.ndim - 1)), a, b),
                gs,
                kept,
            )
            return (play(gs, k[None])[0], kept, found | fits), None

        (_, gs, found), _ = jax.lax.scan(
            body,
            (gs, gs, jnp.zeros(n, bool)),
            (jnp.arange(last_step), jax.random.split(k_play, last_step)),
        )

        def moves(k, g, s):
            k_own, k_random, k_look, k_go = jax.random.split(k, 4)
            p, legal = chances(game, policy, g)
            full, _ = after_each_move(game, k_look, g, s)
            liked = jnp.where(within(p, legal, RARE), like(full), -jnp.inf)
            picked = dict(
                own=jax.random.categorical(k_own, jnp.log(p)),
                random=jax.random.categorical(k_random, jnp.log(legal.astype(float))),
                rare=jnp.argmax(liked),
            )
            return {name: game.step(k_go, g, a)[0] for name, a in picked.items()}

        # one after the other: this looks at every move
        after = jax.lax.map(
            lambda x: moves(*x), (jax.random.split(k_move, n), gs, seat), batch_size=16
        )
        return after, seat, found

    deal = jax.jit(jax.vmap(game.reset))

    def make(key, n):
        k_plain, k_seat, k_deal, k_branch, k_end = jax.random.split(key, 5)
        starts = deal(jax.random.split(k_plain, n))
        seat = jax.random.randint(k_seat, (n,), 0, game.num_players)
        after, seat2, found = branch(deal(jax.random.split(k_deal, n)), k_branch)
        # all of them at once: on a GPU that costs little more than one kind alone
        first = jax.tree.map(
            lambda *x: jnp.concatenate(x), starts, *(after[m] for m in MOVES)
        )
        seats = jnp.concatenate([seat, *[seat2] * len(MOVES)])
        games = to_the_end(first, seats, k_end)
        data = {
            m: jax.tree.map(lambda x: x[i * n : (i + 1) * n], games)
            for i, m in enumerate(("plain", *MOVES))
        }
        for m in MOVES:  # a game without such a decision does not count
            data[m] = data[m]._replace(alive=data[m].alive & found[:, None])
        return data

    return make


def join(a, b, block):
    """Two batches of games as one, padded to a common length in blocks."""
    time = max(a.alive.shape[1], b.alive.shape[1])
    time = -(-time // block) * block

    def pad(x):
        return jnp.pad(x, ((0, 0), (0, time - x.shape[1]), *[(0, 0)] * (x.ndim - 2)))

    columns = [jnp.concatenate([pad(x), pad(y)]) for x, y in zip(a[:3], b[:3])]
    return graders.Games(*columns, jnp.concatenate([a.outcome, b.outcome]))


def train(cfg, recipes, make, obs_dim, seed, log=print, block=128):
    """{name: params}. Every recipe is trained as in `graders.train_graders`.

    A recipe has `moves` and `rounds`, and may have `reuse`: the number of rounds after
    which it sees the same games again.
    """
    k_init, k_games, k_order = jax.random.split(jax.random.PRNGKey(seed), 3)
    n = cfg["games_per_round"]
    batches = n // cfg["batch_games"]
    params, opt, tx, kept = {}, {}, {}, {}
    # the same start for all of one size
    empty = graders.Games(jnp.zeros((1, 2, obs_dim)), jnp.zeros((1, 2)), None, None)
    for name, recipe in recipes.items():
        if graders.kind(name) != "position" or recipe["moves"] not in MOVES:
            raise ValueError(f"{name}: only position graders, moves one of {MOVES}")
        steps = recipe["rounds"] * cfg["epochs"] * batches
        tx[name] = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(optax.cosine_decay_schedule(cfg["lr"], steps)),
        )
        x = graders.inputs(name, empty, obs_dim)
        params[name] = graders.make_net(name, cfg).init(k_init, x)
        opt[name] = tx[name].init(params[name])

    def loss_fn(p, name, g):
        guess = graders.make_net(name, cfg).apply(p, graders.inputs(name, g, obs_dim))
        err = (guess - g.outcome[:, None]) ** 2
        return (err * g.alive).sum() / jnp.maximum(g.alive.sum(), 1)

    def one_round(name, params, opt, games, key):
        def step(c, idx):
            g = jax.tree.map(lambda x: x[idx], games)
            loss, grad = jax.value_and_grad(loss_fn)(c[0], name, g)
            up, new = tx[name].update(grad, c[1])
            return (optax.apply_updates(c[0], up), new), loss

        order = jax.vmap(lambda k: jax.random.permutation(k, n))(
            jax.random.split(key, cfg["epochs"])
        )
        (params, opt), losses = jax.lax.scan(
            step, (params, opt), order.reshape(-1, cfg["batch_games"])
        )
        return params, opt, losses[:batches].mean()

    one_round = jax.jit(one_round, static_argnums=0)
    rounds = max(r["rounds"] for r in recipes.values())
    for r in range(rounds):
        data = make(jax.random.fold_in(k_games, r), n // 2)
        games = {m: join(data["plain"], data[m], block) for m in MOVES}
        losses = {}
        for name, recipe in recipes.items():
            if r >= recipe["rounds"]:
                continue
            mine = games[recipe["moves"]]
            if "reuse" in recipe:
                if r < recipe["reuse"]:
                    kept[name, r] = mine
                mine = kept[name, r % recipe["reuse"]]
            params[name], opt[name], losses[name] = one_round(
                name, params[name], opt[name], mine, jax.random.fold_in(k_order, r)
            )
        if r % max(1, rounds // 20) == 0 or r == rounds - 1:
            log({"round": r, **{k: round(float(v), 5) for k, v in losses.items()}})
    return jax.tree.map(np.asarray, params)
