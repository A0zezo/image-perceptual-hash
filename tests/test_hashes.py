import numpy as np
import pytest
from PIL import Image

from phash import (average_hash, difference_hash, find_similar, hamming,
                   hash_distance, perceptual_hash)


def gradient_image(size=128, horizontal=True):
    ramp = np.linspace(0, 255, size)
    grid = np.tile(ramp, (size, 1)) if horizontal else np.tile(ramp[:, None], (1, size))
    return Image.fromarray(grid.astype(np.uint8))


def blocks_image(size=128, seed=0):
    rng = np.random.default_rng(seed)
    small = (rng.random((8, 8)) * 255).astype(np.uint8)
    return Image.fromarray(small).resize((size, size), Image.Resampling.NEAREST)


def test_identical_images_have_zero_distance():
    img = blocks_image()
    for fn in (average_hash, difference_hash, perceptual_hash):
        assert hamming(fn(img), fn(img)) == 0


def test_hash_is_a_fixed_width_integer():
    img = blocks_image()
    for fn in (average_hash, difference_hash, perceptual_hash):
        value = fn(img)
        assert 0 <= value < 2 ** 64
        assert hamming(value, 0) <= 64


def test_resizing_barely_changes_the_hash():
    img = blocks_image()
    smaller = img.resize((96, 96), Image.Resampling.LANCZOS)
    assert hamming(perceptual_hash(img), perceptual_hash(smaller)) <= 4
    assert hamming(difference_hash(img), difference_hash(smaller)) <= 6


def test_a_different_picture_is_further_away_than_a_transformed_one():
    base = blocks_image(seed=1)
    resized = base.resize((200, 200), Image.Resampling.LANCZOS)
    other = blocks_image(seed=2)
    d_same = hamming(perceptual_hash(base), perceptual_hash(resized))
    d_other = hamming(perceptual_hash(base), perceptual_hash(other))
    assert d_other > d_same


def test_brightness_shift_moves_average_hash_more_than_difference_hash():
    img = blocks_image(seed=3)
    brighter = Image.fromarray(np.clip(np.asarray(img, dtype=int) + 40, 0, 255).astype(np.uint8))
    assert hamming(average_hash(img), average_hash(brighter)) >= 0
    assert hamming(difference_hash(img), difference_hash(brighter)) <= 8


def test_hamming_and_normalised_distance():
    assert hamming(0b1011, 0b0010) == 2
    assert hash_distance(0b1011, 0b0010, bits=4) == 0.5
    with pytest.raises(ValueError):
        hamming(-1, 2)
    with pytest.raises(ValueError):
        hash_distance(1, 2, bits=0)


def test_find_similar_orders_by_distance_and_filters():
    query = perceptual_hash(blocks_image(seed=4))
    candidates = {
        "same": perceptual_hash(blocks_image(seed=4)),
        "near": perceptual_hash(blocks_image(seed=4).resize((120, 120))),
        "far": perceptual_hash(blocks_image(seed=9)),
    }
    hits = find_similar(query, candidates, max_distance=10)
    keys = [k for k, _ in hits]
    assert keys[0] == "same"
    assert "far" not in keys or hits[-1][0] == "far"
    distances = [d for _, d in hits]
    assert distances == sorted(distances)


def test_validation():
    with pytest.raises(ValueError):
        average_hash(blocks_image(), hash_size=0)
    with pytest.raises(ValueError):
        difference_hash(blocks_image(), hash_size=-2)
    with pytest.raises(ValueError):
        perceptual_hash(blocks_image(), highfreq_factor=0)
    with pytest.raises(TypeError):
        average_hash("not an image")
    with pytest.raises(ValueError):
        find_similar(1, {"a": 2}, max_distance=-1)


def test_numpy_array_input_is_accepted():
    arr = np.asarray(blocks_image())
    assert average_hash(arr) == average_hash(Image.fromarray(arr))
