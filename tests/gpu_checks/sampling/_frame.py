"""Compare current MD arrays after stepping, preparation or restoration."""
import cupy as cp


def frame_pairs(actual, expected):
    return (
        ("r", actual.local.r, expected.local.r),
        ("p", actual.local.p, expected.local.p),
        ("box", actual.box, expected.box),
    )


def assert_frame_equal(actual, expected, *, atol=None):
    for name, left, right in frame_pairs(actual, expected):
        if atol is None:
            cp.testing.assert_array_equal(left, right, err_msg=name)
        else:
            cp.testing.assert_allclose(left, right, rtol=0, atol=atol, err_msg=name)
