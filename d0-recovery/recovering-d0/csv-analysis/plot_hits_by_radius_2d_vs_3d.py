"""Compare hit counts by transverse and 3D radius."""

from __future__ import annotations

import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent
CSV_PATH = HERE.parent / "full_hits_output" / "full_hits_long.csv"
PLOT_PATH = HERE / "hits_by_2d_and_3d_radius.svg"


def main() -> None:
    transverse: list[float] = []
    radius_3d: list[float] = []
    with CSV_PATH.open(newline="") as source:
        reader = csv.DictReader(source)
        if not {"r", "r_3d"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain r and r_3d columns")
        for row in reader:
            transverse.append(float(row["r"]))
            radius_3d.append(float(row["r_3d"]))
    if any(not (0 <= value < float("inf")) for value in (*transverse, *radius_3d)):
        raise ValueError("Hit radii must be finite and nonnegative")

    max_radius = max(max(transverse), max(radius_3d))
    bin_count = int(max_radius // 2) + 1
    edges = [2 * index for index in range(bin_count + 1)]
    transverse_counts = [0] * bin_count
    counts_3d = [0] * bin_count
    for value in transverse:
        transverse_counts[min(int(value // 2), bin_count - 1)] += 1
    for value in radius_3d:
        counts_3d[min(int(value // 2), bin_count - 1)] += 1

    width, height = 1000, 560
    left, right, top, bottom = 82, 28, 82, 70
    plot_width, plot_height = width - left - right, height - top - bottom
    max_count = max(max(transverse_counts), max(counts_3d))
    y_max = max_count * 1.12
    x_max = edges[-1]
    x = lambda value: left + value / x_max * plot_width
    y = lambda value: top + plot_height - value / y_max * plot_height

    teal, orange = "#4b86a1", "#cc8b4c"
    bar_width = plot_width / bin_count * 0.38
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#243746}.small{font-size:13px}.axis{font-size:15px}.title{font-size:22px;font-weight:bold}</style>',
        f'<text x="{width/2}" y="36" text-anchor="middle" class="title">Hit counts by radius</text>',
    ]
    y_step = max(1, 10 ** max(0, len(str(max_count)) - 1))
    if max_count / y_step < 3:
        y_step = max(1, y_step // 2)
    for tick in range(0, int(y_max) + 1, y_step):
        yy = y(tick)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="#d9e0e5" stroke-width="1"/>')
        parts.append(f'<text x="{left-10}" y="{yy+5:.1f}" text-anchor="end" class="small">{tick:,}</text>')
    for tick in range(0, x_max + 1, 10):
        xx = x(tick)
        parts.append(f'<line x1="{xx:.1f}" y1="{top+plot_height}" x2="{xx:.1f}" y2="{top+plot_height+5}" stroke="#425563"/>')
        parts.append(f'<text x="{xx:.1f}" y="{top+plot_height+24}" text-anchor="middle" class="small">{tick}</text>')
    for index, (count2d, count3d) in enumerate(zip(transverse_counts, counts_3d)):
        center = x((edges[index] + edges[index + 1]) / 2)
        for count, color, offset in ((count2d, teal, -bar_width / 2), (count3d, orange, bar_width / 2)):
            bar_height = top + plot_height - y(count)
            parts.append(f'<rect x="{center+offset-bar_width/2:.2f}" y="{y(count):.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" fill="{color}"/>')
    parts.extend([
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_height}" stroke="#425563"/>',
        f'<line x1="{left}" y1="{top+plot_height}" x2="{width-right}" y2="{top+plot_height}" stroke="#425563"/>',
        f'<text x="{left+plot_width/2}" y="{height-18}" text-anchor="middle" class="axis">Radius (cm), 2 cm bins</text>',
        f'<text transform="translate(22 {top+plot_height/2}) rotate(-90)" text-anchor="middle" class="axis">Number of hits</text>',
        f'<text x="{width-right}" y="58" text-anchor="end" class="small">{len(transverse):,} hit rows</text>',
        f'<rect x="590" y="51" width="13" height="13" fill="{teal}"/><text x="610" y="63" class="small">2D transverse radius (r)</text>',
        f'<rect x="790" y="51" width="13" height="13" fill="{orange}"/><text x="810" y="63" class="small">3D radius (r₃D)</text>',
        '</svg>',
    ])
    PLOT_PATH.write_text("\n".join(parts), encoding="utf-8")
    print(f"Saved {PLOT_PATH}")


if __name__ == "__main__":
    main()
