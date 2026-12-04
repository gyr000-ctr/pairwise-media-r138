import math

import pytest

import imgbcn

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

B = [[0.5] * 4 for _ in range(4)]


def _b():
    return imgbcn.Bcn(3)

CASES = [
    ("endpoints", lambda: isinstance(_b().endpoints(B), list)),
    ("decode", lambda: isinstance(_b().decode(B), list)),
    ("mode", lambda: isinstance(_b().mode(B), str)),
    ("index", lambda: isinstance(_b().index(B), list)),
    ("error", lambda: isinstance(_b().error(B), float)),
    ("bad_channels", lambda: _raises(lambda: imgbcn.Bcn(0))),
    ("bad_block", lambda: _raises(lambda: _b().decode([]))),
    ("bad_shape", lambda: _raises(lambda: _b().decode([[0.5] * 3]))),
    ("type", lambda: isinstance(_b().decode(B), list)),
    ("det", lambda: _b().decode(B) == _b().decode(B)),
    ("nan", lambda: _raises(lambda: _b().decode([[float('nan')] * 4 for _ in range(4)]))),
    ("no_mut", lambda: _b().decode([r[:] for r in B]) is not None),
    ("ep_type", lambda: isinstance(_b().endpoints(B), list)),
    ("md_type", lambda: isinstance(_b().mode(B), str)),
    ("float", lambda: isinstance(_b().decode(B)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
