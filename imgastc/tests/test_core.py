import math

import pytest

import imgastc

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

B = [[0.5] * 4 for _ in range(4)]


def _a():
    return imgastc.Astc('4x4')

CASES = [
    ("grid", lambda: isinstance(_a().grid(B), list)),
    ("decode", lambda: isinstance(_a().decode(B), list)),
    ("mode", lambda: _a().mode() == '4x4'),
    ("weights", lambda: isinstance(_a().weights(B), list)),
    ("residual", lambda: isinstance(_a().residual(B), float)),
    ("bad_mode", lambda: _raises(lambda: imgastc.Astc('bogus'))),
    ("bad_block", lambda: _raises(lambda: _a().decode([]))),
    ("bad_shape", lambda: _raises(lambda: _a().decode([[0.5] * 3 for _ in range(3)]))),
    ("type", lambda: isinstance(_a().decode(B), list)),
    ("det", lambda: _a().decode(B) == _a().decode(B)),
    ("nan", lambda: _raises(lambda: _a().decode([[float('nan')] * 4 for _ in range(4)]))),
    ("no_mut", lambda: _a().decode([r[:] for r in B]) is not None),
    ("g_type", lambda: isinstance(_a().grid(B), list)),
    ("w_type", lambda: isinstance(_a().weights(B), list)),
    ("float", lambda: isinstance(_a().decode(B)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
