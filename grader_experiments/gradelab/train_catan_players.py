"""Train the Catan players that a grader config asks for:

    python -m gradelab.train_catan_players configs/catan_full.yaml

Uses `train` from baselines/IPPO/ippo_ff_catan.py with that script's settings, so
nothing about the training differs. The rules come from `game_settings`, the
folders from `player_from`; `player` may override settings (names as in the
script). hydra and wandb are not needed. A stopped run continues. Add for example
`player=3` to train only that one, so that several jobs can share the work.
"""

import importlib.util
import sys
import types
from pathlib import Path

import yaml

SCRIPT = Path(__file__).resolve().parents[2] / "baselines/IPPO/ippo_ff_catan.py"


def load_script():
    """Import the script without hydra, omegaconf and wandb: only main() uses them,
    except for wandb.log, which has nothing to log to here."""
    stand_ins = {
        "hydra": dict(main=lambda **_: lambda f: f),
        "omegaconf": dict(OmegaConf=None),
        "wandb": dict(log=lambda *_, **__: None),
    }
    before = {name: sys.modules.get(name) for name in stand_ins}
    for name, content in stand_ins.items():
        sys.modules[name] = types.ModuleType(name)
        vars(sys.modules[name]).update(content)
    try:
        spec = importlib.util.spec_from_file_location("ippo_ff_catan", SCRIPT)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
    finally:
        for name, module in before.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module
    return script


def number(x):
    """PyYAML reads 5e-4 as text."""
    try:
        return float(x) if isinstance(x, str) else x
    except ValueError:
        return x


def settings(cfg, seed):
    base = yaml.safe_load((SCRIPT.parent / "config/ippo_ff_catan.yaml").read_text())
    unknown = set(cfg.get("player", {})) - set(base)
    if unknown:
        raise ValueError(f"Unknown player settings: {unknown}")
    out = {k: number(v) for k, v in {**base, **cfg.get("player", {})}.items()}
    out["ENV_KWARGS"] = {**base["ENV_KWARGS"], **cfg.get("game_settings", {})}
    out["SEED"] = seed
    out["SAVE_DIR"] = cfg["player_from"].format(seed=seed)
    return out


def main(config_path, only=()):
    cfg = yaml.safe_load(Path(config_path).read_text())
    picked = [int(a.removeprefix("player=")) for a in only if a.startswith("player=")]
    if len(picked) != len(only) or set(picked) - set(cfg["player_seeds"]):
        raise ValueError(f"Unknown player in {[*only]}")
    script = load_script()
    for seed in picked or cfg["player_seeds"]:
        print(f"player {seed}", flush=True)
        script.train(settings(cfg, seed))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
