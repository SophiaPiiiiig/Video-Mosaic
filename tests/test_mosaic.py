from modules.mosaic import clip_box


def test_clip_box():
    assert clip_box((-5, -5, 10, 10), 100, 100) == (0, 0, 5, 5)

# TODO D: test empty boxes, multiple boxes, modes, strength and immutability.
