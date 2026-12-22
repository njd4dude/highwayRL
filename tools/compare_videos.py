"""Put two models' pre-crash videos side by side, to compare them on the same starts.

Matches videos in two folders by layout and start step (the first part of a
pre-crash video's name), plays each pair side by side, and holds the shorter
one's last frame until the longer ends. Saves one
video per start and one with them all, back to back:
    python -m tools.compare_videos runs/<old>/precrash/heldout runs/<new>/tested_on_<old>/heldout \
        --labels "500k" "580k best" --out runs/<new>/compare_heldout
"""

import argparse
import re
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = ImageFont.load_default(size=16)
HEADER = 30  # pixels above each video for its label and outcome
GAP = 6  # pixels between the two videos
PAUSE = 1.0  # seconds of the last frame between starts in the combined video


def key(path: Path) -> str:
    """`layout-1000019_start8` from `layout-1000019_start8_crash13_avoided-at40.mp4`."""
    return re.match(r"(layout-\d+_start\d+)", path.name).group(1)


def outcome(path: Path) -> str:
    """`avoided`, or `crashed at 13`, from the video's name."""
    kind, step = re.search(r"_(crashed|avoided)-at(\d+)\.mp4$", path.name).groups()
    return "avoided" if kind == "avoided" else f"crashed at step {step}"


def header(width: int, text: str, colour) -> np.ndarray:
    image = Image.new("RGB", (width, HEADER), "black")
    ImageDraw.Draw(image).text((8, 6), text, font=FONT, fill=colour)
    return np.asarray(image)


def side_by_side(left: Path, right: Path, labels: list[str]) -> list[np.ndarray]:
    halves = []
    for path, label in zip((left, right), labels):
        frames = [np.asarray(frame)[..., :3] for frame in imageio.mimread(path, memtest=False)]
        result = outcome(path)
        colour = (120, 255, 140) if result == "avoided" else (255, 110, 110)
        top = header(frames[0].shape[1], f"{label}: {result}", colour)
        halves.append([np.vstack([top, frame]) for frame in frames])
    length = max(len(half) for half in halves)
    height = max(half[0].shape[0] for half in halves)
    gap = np.zeros((height, GAP, 3), dtype=np.uint8)
    out = []
    for i in range(length):
        pair = [half[min(i, len(half) - 1)] for half in halves]
        pair = [np.pad(f, ((0, height - f.shape[0]), (0, 0), (0, 0))) for f in pair]
        out.append(np.hstack([pair[0], gap, pair[1]]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("left", type=Path, help="Folder of the first model's pre-crash videos.")
    parser.add_argument("right", type=Path, help="Folder of the second model's pre-crash videos.")
    parser.add_argument("--labels", nargs=2, default=["before", "after"], help="A label for each side.")
    parser.add_argument("--out", type=Path, required=True, help="Folder for the side-by-side videos.")
    args = parser.parse_args()

    lefts = {key(p): p for p in args.left.glob("*.mp4")}
    rights = {key(p): p for p in args.right.glob("*.mp4")}
    shared = sorted(set(lefts) & set(rights))
    if not shared:
        parser.error("no videos with the same layout and start step in both folders")
    args.out.mkdir(parents=True, exist_ok=True)
    fps = imageio.get_reader(rights[shared[0]]).get_meta_data()["fps"]  # as recorded
    combined = []
    for name in shared:
        frames = side_by_side(lefts[name], rights[name], args.labels)
        imageio.mimsave(args.out / f"{rights[name].stem}.mp4", frames, fps=fps, macro_block_size=1)
        combined += frames + [frames[-1]] * int(PAUSE * fps)
    imageio.mimsave(args.out / "all.mp4", combined, fps=fps, macro_block_size=1)
    print(f"Saved {len(shared)} side-by-side videos and all.mp4 to {args.out}")


if __name__ == "__main__":
    main()
