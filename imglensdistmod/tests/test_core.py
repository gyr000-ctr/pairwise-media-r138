import math

import pytest

import imglensdistmod

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _l():
    return imglensdistmod.LensDistMod(2)

CASES = [
    ("distort", lambda: len(_l().distort((0.5, 0.5))) == 2),
    ("calibrate", lambda: isinstance(_l().calibrate([(0.1, 0.1)], [(0.1, 0.1)]), list)),
    ("identity", lambda: _l().distort((0.0, 0.0)) == (0.0, 0.0)),
    ("tangential", lambda: isinstance(_l().tangential((0.3, 0.2)), tuple)),
    ("residual", lambda: isinstance(_l().residual(), float)),
    ("bad_order", lambda: _raises(lambda: imglensdistmod.LensDistMod(0))),
    ("bad_point", lambda: _raises(lambda: _l().distort((0.5,)))),
    ("bad_pairs", lambda: _raises(lambda: _l().calibrate([], []) )),
    ("type", lambda: isinstance(_l().distort((0.2, 0.3)), tuple)),
    ("det", lambda: _l().distort((0.2, 0.3)) == _l().distort((0.2, 0.3))),
    ("nan", lambda: _raises(lambda: _l().distort((float('nan'), 0.0)))),
    ("no_mut", lambda: _l().distort((0.1, 0.1)) is not None),
    ("cal_type", lambda: isinstance(_l().calibrate([(0.1, 0.1)], [(0.1, 0.1)]), list)),
    ("tan_type", lambda: isinstance(_l().tangential((0.1, 0.1)), tuple)),
    ("res_type", lambda: isinstance(_l().residual(), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
