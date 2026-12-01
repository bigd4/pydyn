"""The supported seeded PILE/BZP component state and its preflight checks."""
import math


def seeded_state(operator, pending_seed=None):
    seed = operator.seed if pending_seed is None else pending_seed
    if seed is None:
        raise ValueError("checkpointing an opaque random source requires an explicit seed")
    block = {"seed": int(seed), "stream_id": int(operator.stream_id), "draws": operator.draws}
    checked_draws(operator, block, pending_seed)
    return block


def checked_draws(operator, block, pending_seed=None):
    target_seed = operator.seed if pending_seed is None else pending_seed
    if target_seed is None:
        raise ValueError("the checkpoint records a seeded noise stream but the target is unseeded")
    if type(block.get("seed")) is not int or block["seed"] != target_seed:
        raise ValueError(f"checkpoint seed {block.get('seed')} differs from the target seed {target_seed}")
    stream = getattr(operator, "stream_id", 0)
    if "stream_id" in block and (type(block["stream_id"]) is not int or block["stream_id"] != stream):
        raise ValueError(f"checkpoint stream {block['stream_id']} differs from the target stream {stream}")
    draws = block.get("draws")
    if type(draws) is not int or draws < 0:
        raise ValueError(f"checkpoint draws must be a non-negative int, got {draws!r}")
    return draws


def piston_state(block):
    if "velocity" not in block:
        raise ValueError("the checkpoint has no piston velocity; a complete barostat state is required")
    values = {}
    for name in ("velocity", "mass", "tau_p"):
        value = block.get(name)
        if value is None and name != "velocity":
            values[name] = None
            continue
        try:
            value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"barostat {name} is not a number: {value!r}") from error
        if not math.isfinite(value) or (name != "velocity" and value <= 0):
            condition = "finite" if name == "velocity" else "finite and positive"
            raise ValueError(f"barostat {name} must be {condition}, got {value!r}")
        values[name] = value
    return values
