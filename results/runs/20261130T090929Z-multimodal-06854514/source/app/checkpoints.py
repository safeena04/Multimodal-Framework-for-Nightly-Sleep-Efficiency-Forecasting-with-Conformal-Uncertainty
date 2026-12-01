"""Atomic per-simulation checkpoints, with deterministic input ordering."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Cannot serialize checkpoint value {type(value)}")


def _encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, default=_default).encode()


def _compute(function, args, path, signature):
    result = function(*args)
    if path is not None:
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(_encoded({"signature": signature, "result": result}))
        temporary.replace(path)
    return result


def checkpointed_map(function, arguments, *, directory=None, n_jobs=1, verbose=False):
    """Reuse only identical function inputs and source; workers save each finished study.

    A versioned runner additionally verifies the entire source snapshot and raw
    data hashes before resuming. Returned rows retain original task order even
    though workers can finish in a different order.
    """
    from joblib import Parallel, delayed
    arguments = list(arguments)
    folder = Path(directory) if directory is not None else None
    source = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for part in ["app", "scripts"]:
        for path in sorted((root / part).rglob("*.py")):
            source.update(path.relative_to(root).as_posix().encode())
            source.update(path.read_bytes())
    identity = [function.__module__, function.__qualname__, source.hexdigest()]
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    result, pending = [None] * len(arguments), []
    for i, args in enumerate(arguments):
        signature = hashlib.sha256(_encoded([identity, i, args])).hexdigest()
        path = folder / f"{signature}.json" if folder is not None else None
        if path is not None and path.exists():
            saved = json.loads(path.read_bytes())
            if saved["signature"] != signature:
                raise ValueError(f"Checkpoint signature mismatch: {path}")
            result[i] = saved["result"]
        else:
            pending.append((i, args, path, signature))
    if verbose:
        print(f"Simulation checkpoints: {len(arguments)-len(pending)} cached, {len(pending)} pending", flush=True)
    computed = Parallel(n_jobs=n_jobs, verbose=10 if verbose else 0)(
        delayed(_compute)(function, args, path, signature) for _, args, path, signature in pending)
    for (i, _, _, _), value in zip(pending, computed):
        result[i] = value
    return result
