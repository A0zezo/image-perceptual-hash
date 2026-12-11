"""Perceptual image hashes: average, difference and DCT-based, with Hamming distance.

Each hash is a fixed-length bit string packed into an integer, so comparing two
images is one XOR and one popcount. The three hashes disagree about what counts
as "the same picture", which the demo shows rather than hides.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _gray_array(image, size: tuple[int, int]) -> np.ndarray:
    """Resize to `size` (width, height) and return a float grayscale array."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if not isinstance(image, Image.Image):
        raise TypeError("expected a PIL image or a numpy array")
    small = image.convert("L").resize(size, Image.Resampling.LANCZOS)
    return np.asarray(small, dtype=np.float64)


def _bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in bits.ravel():
        value = (value << 1) | int(bool(bit))
    return value


def average_hash(image, hash_size: int = 8) -> int:
    """1 where a pixel is above the mean, 0 where it is below."""
    if hash_size < 1:
        raise ValueError("hash_size must be positive")
    pixels = _gray_array(image, (hash_size, hash_size))
    return _bits_to_int(pixels > pixels.mean())


def difference_hash(image, hash_size: int = 8) -> int:
    """1 where a pixel is brighter than its right-hand neighbour."""
    if hash_size < 1:
        raise ValueError("hash_size must be positive")
    pixels = _gray_array(image, (hash_size + 1, hash_size))
    return _bits_to_int(pixels[:, 1:] > pixels[:, :-1])


def perceptual_hash(image, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """DCT-based hash: compare the low-frequency coefficients against their median.

    The image is reduced to hash_size * highfreq_factor pixels, a 2-D DCT is taken,
    the top-left hash_size block of coefficients is kept, and each is compared with
    the median of that block. This keeps structure instead of raw brightness.
    """
    if hash_size < 1 or highfreq_factor < 1:
        raise ValueError("hash_size and highfreq_factor must be positive")
    n = hash_size * highfreq_factor
    pixels = _gray_array(image, (n, n))
    dct = _dct2(pixels)
    low = dct[:hash_size, :hash_size]
    return _bits_to_int(low > np.median(low))


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    mat = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    mat[0, :] *= 1.0 / np.sqrt(2.0)
    return mat * np.sqrt(2.0 / n)


def _dct2(pixels: np.ndarray) -> np.ndarray:
    n = pixels.shape[0]
    mat = _dct_matrix(n)
    return mat @ pixels @ mat.T


def hamming(a: int, b: int) -> int:
    """Number of differing bits."""
    if a < 0 or b < 0:
        raise ValueError("hashes must be non-negative")
    return int(bin(a ^ b).count("1"))


def hash_distance(a: int, b: int, bits: int = 64) -> float:
    """Hamming distance normalised to 0..1 by the hash length."""
    if bits < 1:
        raise ValueError("bits must be positive")
    return hamming(a, b) / bits


def find_similar(query_hash: int, candidates: dict, max_distance: int = 10):
    """Return (key, distance) pairs within max_distance, nearest first."""
    if max_distance < 0:
        raise ValueError("max_distance must be non-negative")
    hits = [(key, hamming(query_hash, value)) for key, value in candidates.items()]
    return sorted((pair for pair in hits if pair[1] <= max_distance), key=lambda p: p[1])
