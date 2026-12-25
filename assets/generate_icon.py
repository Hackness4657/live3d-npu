"""Generate multi-resolution Windows `.ico` and PNG brand icon for Live 3D NPU."""
from __future__ import annotations

from pathlib import Path


def generate_icons(out_dir: Path = Path("assets")) -> Path:
    from PIL import Image, ImageDraw

    out_dir.mkdir(parents=True, exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Sleek dark gradient-like rounded squircle background
    draw.rounded_rectangle(
        (12, 12, size - 12, size - 12),
        radius=56,
        fill=(18, 24, 38, 255),
        outline=(56, 189, 248, 255),
        width=8,
    )

    # Subtle inner glow frame
    draw.rounded_rectangle(
        (26, 26, size - 26, size - 26),
        radius=44,
        outline=(30, 64, 110, 255),
        width=3,
    )

    # Stylized stereoscopic 3D lenses (Left cyan/coral, Right electric blue)
    draw.rounded_rectangle(
        (40, 82, 118, 166),
        radius=20,
        fill=(244, 63, 94, 255),
        outline=(255, 255, 255, 255),
        width=6,
    )
    draw.rounded_rectangle(
        (138, 82, 216, 166),
        radius=20,
        fill=(14, 165, 233, 255),
        outline=(255, 255, 255, 255),
        width=6,
    )
    # Nose bridge
    draw.line((118, 112, 138, 112), fill=(255, 255, 255, 255), width=10)

    # "NPU" chip pins accent at bottom
    for px in range(72, 192, 24):
        draw.rounded_rectangle((px, 194, px + 12, 212), radius=3, fill=(52, 211, 153, 255))

    png_path = out_dir / "app_icon.png"
    ico_path = out_dir / "app.ico"
    img.save(png_path, format="PNG")
    img.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"[Icon] Generated {ico_path} and {png_path}")
    return ico_path


if __name__ == "__main__":
    generate_icons()
