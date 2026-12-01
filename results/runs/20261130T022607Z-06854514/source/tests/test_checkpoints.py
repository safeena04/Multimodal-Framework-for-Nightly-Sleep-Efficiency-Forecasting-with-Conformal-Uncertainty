import numpy as np
import pytest

from app.checkpoints import checkpointed_map


def test_completed_studies_survive_interruption_and_parameters_invalidate_cache(tmp_path):
    calls = []
    fail = True
    def study(i, seed):
        calls.append((i, seed))
        if i == 2 and fail:
            raise RuntimeError("interrupted")
        return {"i": i, "seed": seed, "detected": np.bool_(True)}
    args = [(i, 42) for i in range(4)]
    with pytest.raises(RuntimeError, match="interrupted"):
        checkpointed_map(study, args, directory=tmp_path)
    assert len(list(tmp_path.glob("*.json"))) == 2
    fail = False
    calls.clear()
    result = checkpointed_map(study, args, directory=tmp_path)
    assert calls == [(2, 42), (3, 42)]
    assert [r["i"] for r in result] == list(range(4))
    calls.clear()
    assert checkpointed_map(study, args, directory=tmp_path) == result
    assert not calls
    checkpointed_map(study, [(0, 43)], directory=tmp_path)
    assert calls == [(0, 43)]


def _square(i):
    return {"i": i, "square": i*i}


def test_parallel_and_resumed_checkpoints_keep_input_order(tmp_path):
    args = [(i,) for i in [3, 1, 8, 0]]
    expected = [_square(*a) for a in args]
    assert checkpointed_map(_square, args, directory=tmp_path, n_jobs=2) == expected
    assert checkpointed_map(_square, args, directory=tmp_path, n_jobs=1) == expected
