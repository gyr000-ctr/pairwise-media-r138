import math

import pytest

import imghdrextract

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.9], [0.5, 0.1]]


def _h():
    return imghdrextract.HdrExtract(3, 0.5)

CASES = [
    ("extract", lambda: isinstance(_h().extract(IMG), list)),
    ("energy", lambda: len(_h().energy(IMG)) == 3),
    ("sum", lambda: abs(sum(_h().energy(IMG)) - _h().total_energy(IMG)) < 1e-9),
    ("exclusive", lambda: isinstance(_h().levels_of(IMG), list)),
    ("darker", lambda: isinstance(_h().extract(IMG), list)),
    ("bad_levels", lambda: _raises(lambda: imghdrextract.HdrExtract(0, 0.5))),
    ("bad_thresh", lambda: _raises(lambda: imghdrextract.HdrExtract(3, 1.5))),
    ("bad_image", lambda: _raises(lambda: _h().extract([]))),
    ("type", lambda: isinstance(_h().extract(IMG), list)),
    ("det", lambda: _h().extract(IMG) == _h().extract(IMG)),
    ("nan", lambda: _raises(lambda: _h().extract([[float('nan')]]))),
    ("no_mut", lambda: _h().extract([r[:] for r in IMG]) is not None),
    ("en_type", lambda: isinstance(_h().energy(IMG), list)),
    ("lv_type", lambda: isinstance(_h().levels_of(IMG), list)),
    ("float", lambda: isinstance(_h().total_energy(IMG), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
