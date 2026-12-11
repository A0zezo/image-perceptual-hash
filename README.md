# image-perceptual-hash

Average, difference and DCT perceptual hashes in numpy and Pillow, each packed into a 64-bit
integer so comparing two images is one XOR and one popcount. The demo measures how far each hash
moves under real edits, because that is what decides whether a threshold is usable.

## Layout

```
phash/hashes.py      average_hash, difference_hash, perceptual_hash, hamming, find_similar
tests/test_hashes.py 9 tests: identical images, resize stability, brightness, validation
demo.py              the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
hamming distance from the original (64-bit hashes)
edit                   average  difference         dct
resize to 128                0           0           0
resize to 512                0           0           0
brighten +30                 0           0           0
darken -30                   0           0           0
jpeg quality 40              0           1           0
slight blur                  0           0           0
crop 10% of the edges          12          16          12

separation: same scene after edits vs different scenes
  average     edited: max  2, mean  0.1   different scenes: min  9, mean 31.3
  difference  edited: max  2, mean  0.2   different scenes: min 14, mean 31.3
  dct         edited: max  0, mean  0.0   different scenes: min 18, mean 31.1

nearest-neighbour lookup over the 30 scenes with the dct hash
  query is scene7 resized; hits: [('scene7', 0)]

hashing cost
  average         203 us per 256x256 image
  difference      210 us per 256x256 image
  dct             260 us per 256x256 image
```

`python -m pytest -q`:

```
9 passed in 0.05s
```

## What the numbers say

- Resizing, brightening, darkening, JPEG at quality 40 and a slight blur leave the 64-bit hashes
  almost untouched: distances of 0 or 1 out of 64. The synthetic scenes are high-contrast
  rectangles, so this is the easy case, not a promise about photographs.
- Cropping 10 percent off every edge is the edit that breaks them: 12, 16 and 12 bits for average,
  difference and DCT. That is inside the range produced by genuinely different scenes (minimum 9,
  14 and 18), so a crop is not recognised as the same image by any of the three.
- Separation is wide otherwise: edited versions stay within 2 bits, different scenes sit at 31
  bits on average with a minimum of 9. A threshold around 8 to 10 separates them on this data.
- Cost is about 200 to 270 microseconds per 256x256 image, the DCT hash being the slowest.

## Limits

- Grayscale only, single images. No rotation or flip invariance, no crop resistance, no colour
  histograms, no multi-hash combination.
- The DCT is a plain matrix product, not a fast DCT; it is clear and it is not fast.
- Thresholds here come from 30 synthetic scenes. Real photo libraries need their own calibration,
  and near-duplicate detection at scale wants banded indexing rather than a linear scan.
- Hashes are returned as Python integers; there is no database or index in this repo.
