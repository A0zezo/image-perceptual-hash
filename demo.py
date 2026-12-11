"""How far do the three hashes move under common image edits?"""
import io
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from phash import average_hash, difference_hash, find_similar, hamming, perceptual_hash

HASHES = [("average", average_hash), ("difference", difference_hash), ("dct", perceptual_hash)]


def scene(seed=0, size=256):
    rng = np.random.default_rng(seed)
    img = Image.new("L", (size, size), int(rng.integers(40, 200)))
    draw = ImageDraw.Draw(img)
    for _ in range(6):
        x0, y0 = rng.integers(0, size - 60, size=2)
        w, h = rng.integers(20, 120, size=2)
        draw.rectangle([int(x0), int(y0), int(x0 + w), int(y0 + h)],
                       fill=int(rng.integers(0, 255)))
    return img


def jpeg(img, quality=40):
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer)


base = scene(0)
edits = {
    "resize to 128": base.resize((128, 128), Image.Resampling.LANCZOS),
    "resize to 512": base.resize((512, 512), Image.Resampling.LANCZOS),
    "brighten +30": Image.fromarray(np.clip(np.asarray(base, dtype=int) + 30, 0, 255).astype(np.uint8)),
    "darken -30": Image.fromarray(np.clip(np.asarray(base, dtype=int) - 30, 0, 255).astype(np.uint8)),
    "jpeg quality 40": jpeg(base),
    "slight blur": base.filter(ImageFilter.GaussianBlur(1.2)),
    "crop 10% of the edges": base.crop((26, 26, 230, 230)).resize((256, 256), Image.Resampling.LANCZOS),
}

print("hamming distance from the original (64-bit hashes)")
print(f"{'edit':<18}" + "".join(f"{name:>12}" for name, _ in HASHES))
for label, img in edits.items():
    row = "".join(f"{hamming(fn(base), fn(img)):>12}" for _, fn in HASHES)
    print(f"{label:<18}{row}")

print()
print("separation: same scene after edits vs different scenes")
scenes = [scene(seed=i) for i in range(30)]
edited = [s.resize((180, 180), Image.Resampling.LANCZOS) for s in scenes]
for name, fn in HASHES:
    same = [hamming(fn(s), fn(e)) for s, e in zip(scenes, edited)]
    diff = []
    for i in range(len(scenes)):
        for j in range(i + 1, len(scenes)):
            diff.append(hamming(fn(scenes[i]), fn(scenes[j])))
    print(f"  {name:<11} edited: max {max(same):>2}, mean {np.mean(same):>4.1f}   "
          f"different scenes: min {min(diff):>2}, mean {np.mean(diff):>4.1f}")

print()
print("nearest-neighbour lookup over the 30 scenes with the dct hash")
query = scenes[7].resize((200, 200), Image.Resampling.LANCZOS)
index = {f"scene{i}": perceptual_hash(s) for i, s in enumerate(scenes)}
hits = find_similar(perceptual_hash(query), index, max_distance=8)
print(f"  query is scene7 resized; hits: {hits[:3]}")

print()
print("hashing cost")
for name, fn in HASHES:
    t0 = time.perf_counter()
    for _ in range(200):
        fn(base)
    print(f"  {name:<11}{(time.perf_counter() - t0) / 200 * 1e6:>8.0f} us per 256x256 image")
