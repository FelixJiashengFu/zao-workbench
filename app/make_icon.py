import math
from pathlib import Path
from PIL import Image, ImageDraw


def draw_rounded_rect(draw: ImageDraw.ImageDraw, xy, radius: int, fill):
    draw.rounded_rectangle(xy, radius=radius, fill=fill)


def hex_vertices(cx: float, cy: float, r: float, angle_offset_deg: float = -30.0):
    pts = []
    for i in range(6):
        ang = math.radians(angle_offset_deg + i * 60.0)
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def main():
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Lab Teal rounded square base
    margin = 24
    draw_rounded_rect(draw, [margin, margin, size - margin, size - margin], radius=104, fill=(15, 118, 110, 255))

    # Subtle inner border highlight
    draw.rounded_rectangle(
        [margin + 6, margin + 6, size - margin - 6, size - margin - 6],
        radius=98,
        outline=(94, 234, 212, 70),
        width=4,
    )

    cx, cy = size / 2.0, size / 2.0

    # Offset 4D conformer echo ring in #5EEAD4
    echo_pts = hex_vertices(cx + 18, cy - 14, 146.0, -30.0)
    draw.polygon(echo_pts, outline=(94, 234, 212, 165), width=12)

    # Primary crisp white molecular hexagon
    main_pts = hex_vertices(cx - 10, cy + 8, 148.0, -30.0)
    draw.polygon(main_pts, outline=(255, 255, 255, 255), width=22)

    # Inner aromatic-style ring
    inner_pts = hex_vertices(cx - 10, cy + 8, 92.0, -30.0)
    draw.polygon(inner_pts, outline=(204, 251, 241, 180), width=8)

    # Crisp atom nodes on alternating vertices + center
    for idx in (0, 2, 4):
        px, py = main_pts[idx]
        r = 22
        draw.ellipse([px - r, py - r, px + r, py + r], fill=(255, 255, 255, 255))
        r_in = 10
        draw.ellipse([px - r_in, py - r_in, px + r_in, py + r_in], fill=(15, 118, 110, 255))

    # Center 4D conformer node
    draw.ellipse([cx - 26, cy - 10, cx + 6, cy + 22], fill=(94, 234, 212, 255))

    out_path = Path(__file__).resolve().parent / "zao.ico"
    img.save(
        out_path,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"Saved icon: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
