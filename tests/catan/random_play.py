"""How the comparison tests pick their moves."""

from jaxmarl.environments.catan import catan as C


def choose(rng, env, legal, style):
    """Random actions, tilted towards building so that games get finished."""
    actions = sorted(legal)
    if style == "random":
        return rng.choice(actions)
    kinds = [C.KINDS[env._action_kind[a]] for a in actions]
    weight = {
        "build_city": 50,
        "build_settlement": 50,
        "buy_dev": 8,
        "build_road": 2,
        "bank_trade": 0.5,
        "end_turn": 4,
    }
    if style == "roads":
        weight |= {"build_road": 40, "buy_dev": 3}
    return rng.choices(actions, [weight.get(k, 3) for k in kinds])[0]
