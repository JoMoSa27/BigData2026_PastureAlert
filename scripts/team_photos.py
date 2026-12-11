"""Turn the team's raw photos into uniform circular portraits for the README and the slides.

    python scripts/team_photos.py

Put each original photo (any size, jpg/png/heic converted to jpg) in docs/team/raw/ with the
member's first name in lower case, e.g. docs/team/raw/josue.jpg. The script:
  1. crops a square around the face: centred horizontally and, for tall photos, taken from
     the upper part (where the head usually is). Pass --zoom 0.6 to crop tighter on the face
     when the person is far from the camera,
  2. resizes it to 400 x 400 px,
  3. cuts a circle with a transparent background (GitHub strips CSS, so the circle must
     be in the image itself),
and writes docs/team/<name>.png. The README Team table already points to those files.

docs/team/raw/ is in .gitignore: only the processed portraits are published.
Needs Pillow (installed with matplotlib).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "docs" / "team" / "raw"
OUT = ROOT / "docs" / "team"
SIZE = 400  # px; sharp on the README and on a 16:9 slide
SUPERSAMPLE = 4  # draw the mask 4x larger, then shrink it, for a smooth edge


def portrait(src: Path, dst: Path, zoom: float = 1.0) -> None:
    from PIL import Image, ImageDraw, ImageOps

    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")  # respect phone rotation
    side = int(min(img.size) * zoom)
    left = (img.width - side) // 2
    # Tall photo: the head is near the top, so start the square 10% down instead of centring it.
    top = int(img.height * 0.10) if img.height > img.width * 1.15 else (img.height - side) // 2
    top = max(0, min(top, img.height - side))
    img = img.crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.LANCZOS)

    big = SIZE * SUPERSAMPLE
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, big - 1, big - 1), fill=255)
    mask = mask.resize((SIZE, SIZE), Image.LANCZOS)

    img.putalpha(mask)
    img.save(dst)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="only these members (default: every photo in docs/team/raw/)")
    ap.add_argument("--zoom", type=float, default=1.0, help="share of the short side kept, e.g. 0.6 = tighter")
    args = ap.parse_args()
    if not RAW.exists():
        RAW.mkdir(parents=True)
        print(f"created {RAW.relative_to(ROOT)}/ - put the photos there (josue.jpg, fabian.jpg, ...)")
        return 1
    photos = sorted(p for p in RAW.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if args.names:
        photos = [p for p in photos if p.stem.lower() in args.names]
    if not photos:
        print(f"no photos in {RAW.relative_to(ROOT)}/")
        return 1
    for p in photos:
        dst = OUT / f"{p.stem.lower()}.png"
        portrait(p, dst, args.zoom)
        print(f"  {p.name} -> {dst.relative_to(ROOT)}")
    expected = {"josue", "fabian", "arturo", "elias", "alan"}
    missing = expected - {p.stem.lower() for p in photos}
    if missing:
        print("still missing:", ", ".join(sorted(missing)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
