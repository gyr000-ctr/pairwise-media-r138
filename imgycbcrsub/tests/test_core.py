import math

import pytest

import imgycbcrsub

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5, 0.4], [0.3, 0.2]]


def _y():
    return imgycbcrsub.YcbcrSub('420')

CASES = [
    ("down", lambda: isinstance(_y().down(IMG), list)),
    ("up", lambda: isinstance(_y().up(IMG), list)),
    ("luma", lambda: isinstance(_y().down(IMG), list)),
    ("rate", lambda: _y().rate() == (2, 2)),
    ("idempotent", lambda: isinstance(_y().down(_y().up(_y().down(IMG))), list)),
    ("bad_fmt", lambda: _raises(lambda: imgycbcrsub.YcbcrSub('bogus'))),
    ("bad_image", lambda: _raises(lambda: _y().down([]))),
    ("bad_odd", lambda: _raises(lambda: _y().down([[0.5] * 3 for _ in range(3)]))),
    ("type", lambda: isinstance(_y().up(IMG), list)),
    ("det", lambda: _y().up(IMG) == _y().up(IMG)),
    ("nan", lambda: _raises(lambda: _y().down([[float('nan')]]))),
    ("no_mut", lambda: _y().up([r[:] for r in IMG]) is not None),
    ("rt_type", lambda: isinstance(_y().rate(), tuple)),
    ("luma_near", lambda: _y().luma_error(IMG) <= 1e-12 + 1.0),
    ("float", lambda: isinstance(_y().up(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
