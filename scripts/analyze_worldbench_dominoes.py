#!/usr/bin/env python3
"""Generate the statistics and figures used by the WorldBench dominoes report."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


FALLEN_COUNTS = {
    0: 0, 1: 9, 2: 0, 3: 3, 4: 0,
    5: 3, 6: 9, 7: 9, 8: 0, 9: 9,
    10: 0, 11: 0, 12: 2, 13: 0, 14: 7,
    15: 0, 16: 0, 17: 5, 18: 6, 19: 9,
    20: 3, 21: 6, 22: 8, 23: 0, 24: 0,
}

# Scene 22 has one nearly upright domino in frame 131, while its VQA label says
# that all dominoes will eventually fall. Keep it separate rather than silently
# forcing either interpretation.
OUTCOME = {
    **{i: "none" for i in (0, 2, 4, 8, 10, 11, 13, 15, 16, 23, 24)},
    **{i: "partial" for i in (3, 5, 12, 14, 17, 18, 20, 21)},
    **{i: "all" for i in (1, 6, 7, 9, 19)},
    22: "boundary",
}

COLORS = {
    "none": "#4C78A8",
    "partial": "#F2A541",
    "all": "#E45756",
    "boundary": "#8F63B8",
}


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def hex_color(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def load_questions(path: Path) -> dict[int, list[dict[str, str]]]:
    by_scene: dict[int, list[dict[str, str]]] = defaultdict(list)
    for item in json.loads(path.read_text(encoding="utf-8")):
        name = item["video_name"]
        if "/dominoes/" not in f"/{name}":
            continue
        scene_id = int(Path(name).stem)
        by_scene[scene_id].append({"question": item["question"], "answer": item["answer"]})
    return by_scene


def collect_rows(root: Path, question_path: Path) -> list[dict]:
    questions = load_questions(question_path)
    rows = []
    for scene_id in range(25):
        scene_dir = root / str(scene_id)
        config = json.loads((scene_dir / "config.json").read_text(encoding="utf-8"))
        ranges = json.loads((scene_dir / "data_ranges.json").read_text(encoding="utf-8"))
        forward = ranges["forward_flow"]
        backward = ranges["backward_flow"]
        rows.append({
            "scene_id": scene_id,
            "num_frames": 132,
            "width": 840,
            "height": 462,
            "num_dominoes": 9,
            "fallen_at_frame_131": FALLEN_COUNTS[scene_id],
            "standing_at_frame_131": 9 - FALLEN_COUNTS[scene_id],
            "outcome_strict": OUTCOME[scene_id],
            "hdr": config["hdr"],
            "floor_friction": float(config["floor_friction"]),
            "forward_flow_min": float(forward["min"]),
            "forward_flow_max": float(forward["max"]),
            "forward_flow_peak_abs": max(abs(float(forward["min"])), abs(float(forward["max"]))),
            "forward_flow_range": float(forward["max"]) - float(forward["min"]),
            "backward_flow_min": float(backward["min"]),
            "backward_flow_max": float(backward["max"]),
            "question_count": len(questions.get(scene_id, [])),
            "questions": " | ".join(q["question"] for q in questions.get(scene_id, [])),
            "answers": " | ".join(q["answer"] for q in questions.get(scene_id, [])),
        })
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_outcomes(rows: list[dict], path: Path) -> None:
    counts = Counter(row["outcome_strict"] for row in rows)
    labels = ["No fall", "Partial", "All fall", "Boundary"]
    keys = ["none", "partial", "all", "boundary"]
    values = [counts[key] for key in keys]
    image = Image.new("RGB", (1400, 820), "white")
    draw = ImageDraw.Draw(image)
    draw.text((80, 45), "WorldBench Dominoes: strict frame-131 outcomes (n=25)",
              fill="#202124", font=font(38, True))
    left, top, right, bottom = 130, 150, 1330, 700
    draw.line((left, top, left, bottom), fill="#333333", width=3)
    draw.line((left, bottom, right, bottom), fill="#333333", width=3)
    max_value = 12
    for tick in range(0, max_value + 1, 2):
        y = bottom - tick / max_value * (bottom - top)
        draw.line((left, y, right, y), fill="#E4E6E8", width=2)
        draw.text((80, y - 12), str(tick), fill="#555555", font=font(22))
    slot = (right - left) / len(labels)
    for idx, (label, key, value) in enumerate(zip(labels, keys, values)):
        x0 = left + idx * slot + 55
        x1 = left + (idx + 1) * slot - 55
        y0 = bottom - value / max_value * (bottom - top)
        draw.rounded_rectangle((x0, y0, x1, bottom), radius=8, fill=COLORS[key])
        text = f"{value} ({value / 25:.0%})"
        tw = draw.textbbox((0, 0), text, font=font(25, True))[2]
        draw.text(((x0 + x1 - tw) / 2, y0 - 40), text, fill="#202124", font=font(25, True))
        lw = draw.textbbox((0, 0), label, font=font(25))[2]
        draw.text(((x0 + x1 - lw) / 2, bottom + 22), label, fill="#202124", font=font(25))
    image.save(path)


def plot_scene_counts(rows: list[dict], path: Path) -> None:
    ids = [row["scene_id"] for row in rows]
    values = [row["fallen_at_frame_131"] for row in rows]
    colors = [COLORS[row["outcome_strict"]] for row in rows]
    image = Image.new("RGB", (2100, 900), "white")
    draw = ImageDraw.Draw(image)
    draw.text((75, 40), "Fallen dominoes per trajectory at frame 131",
              fill="#202124", font=font(40, True))
    left, top, right, bottom = 110, 160, 2030, 740
    for tick in range(10):
        y = bottom - tick / 9 * (bottom - top)
        draw.line((left, y, right, y), fill="#E4E6E8", width=2)
        draw.text((65, y - 12), str(tick), fill="#555555", font=font(21))
    slot = (right - left) / 25
    for scene_id, value, color in zip(ids, values, colors):
        x0 = left + scene_id * slot + 8
        x1 = left + (scene_id + 1) * slot - 8
        y0 = bottom - value / 9 * (bottom - top)
        draw.rectangle((x0, y0, x1, bottom), fill=color)
        if scene_id == 22:
            for offset in range(-500, 500, 16):
                draw.line((x0, bottom + offset, x1, bottom + offset - (x1 - x0)), fill="white", width=2)
        if value:
            draw.text((x0 + 12, y0 - 30), str(value), fill="#202124", font=font(20, True))
        draw.text((x0 + 6, bottom + 15), str(scene_id), fill="#202124", font=font(18))
    draw.line((left, top, left, bottom), fill="#333333", width=3)
    draw.line((left, bottom, right, bottom), fill="#333333", width=3)
    draw.text((960, 800), "Scene ID", fill="#202124", font=font(25))
    legend_x = 115
    for key, label in zip(("none", "partial", "all", "boundary"),
                          ("No fall", "Partial", "All fall", "Boundary")):
        draw.rectangle((legend_x, 105, legend_x + 28, 133), fill=COLORS[key])
        draw.text((legend_x + 38, 105), label, fill="#202124", font=font(21))
        legend_x += 210
    image.save(path)


def plot_hdr_distribution(rows: list[dict], path: Path) -> None:
    hdrs = sorted({row["hdr"] for row in rows})
    keys = ["none", "partial", "all", "boundary"]
    image = Image.new("RGB", (1700, 900), "white")
    draw = ImageDraw.Draw(image)
    draw.text((75, 40), "HDR appearance variation and outcomes",
              fill="#202124", font=font(40, True))
    left, top, right, bottom = 110, 165, 1630, 700
    max_value = 6
    for tick in range(max_value + 1):
        y = bottom - tick / max_value * (bottom - top)
        draw.line((left, y, right, y), fill="#E4E6E8", width=2)
        draw.text((68, y - 12), str(tick), fill="#555555", font=font(21))
    slot = (right - left) / len(hdrs)
    for idx, hdr in enumerate(hdrs):
        x0 = left + idx * slot + 45
        x1 = left + (idx + 1) * slot - 45
        current_bottom = bottom
        for key in keys:
            value = sum(row["hdr"] == hdr and row["outcome_strict"] == key for row in rows)
            height = value / max_value * (bottom - top)
            if value:
                draw.rectangle((x0, current_bottom - height, x1, current_bottom), fill=COLORS[key])
                draw.text((x0 + 8, current_bottom - height + 7), str(value), fill="white", font=font(22, True))
            current_bottom -= height
        short = hdr.replace("_4k", "").replace(".hdr", "").replace(".exr", "")
        tw = draw.textbbox((0, 0), short, font=font(19))[2]
        draw.text(((x0 + x1 - tw) / 2, bottom + 20), short, fill="#202124", font=font(19))
    draw.line((left, top, left, bottom), fill="#333333", width=3)
    draw.line((left, bottom, right, bottom), fill="#333333", width=3)
    legend_x = 110
    for key, label in zip(keys, ("No fall", "Partial", "All fall", "Boundary")):
        draw.rectangle((legend_x, 105, legend_x + 28, 133), fill=COLORS[key])
        draw.text((legend_x + 38, 105), label, fill="#202124", font=font(21))
        legend_x += 220
    image.save(path)


def plot_flow(rows: list[dict], path: Path) -> tuple[float, float]:
    x = np.array([row["forward_flow_peak_abs"] for row in rows])
    y = np.array([row["fallen_at_frame_131"] for row in rows])
    pearson = float(np.corrcoef(x, y)[0, 1])
    # Spearman without requiring scipy; there are no problematic ties in x.
    x_rank = np.argsort(np.argsort(x)).astype(float)
    y_order = {value: np.mean(np.where(np.sort(y) == value)[0]) for value in np.unique(y)}
    y_rank = np.array([y_order[value] for value in y], dtype=float)
    spearman = float(np.corrcoef(x_rank, y_rank)[0, 1])
    image = Image.new("RGB", (1550, 950), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 38), "Rendered motion magnitude is not a sufficient causal parameter",
              fill="#202124", font=font(35, True))
    draw.text((70, 86), f"Pearson r={pearson:.2f}; Spearman rho={spearman:.2f}",
              fill="#555555", font=font(25))
    left, top, right, bottom = 130, 165, 1480, 800
    xmin, xmax = 0.0, 170.0
    for tick in range(0, 171, 20):
        px = left + (tick - xmin) / (xmax - xmin) * (right - left)
        draw.line((px, top, px, bottom), fill="#ECEDEF", width=2)
        draw.text((px - 12, bottom + 15), str(tick), fill="#555555", font=font(19))
    for tick in range(10):
        py = bottom - tick / 9 * (bottom - top)
        draw.line((left, py, right, py), fill="#ECEDEF", width=2)
        draw.text((90, py - 10), str(tick), fill="#555555", font=font(19))
    for row in rows:
        px = left + (row["forward_flow_peak_abs"] - xmin) / (xmax - xmin) * (right - left)
        py = bottom - row["fallen_at_frame_131"] / 9 * (bottom - top)
        draw.ellipse((px - 10, py - 10, px + 10, py + 10),
                     fill=COLORS[row["outcome_strict"]], outline="white", width=2)
        draw.text((px + 11, py - 18), str(row["scene_id"]), fill="#202124", font=font(17))
    draw.line((left, top, left, bottom), fill="#333333", width=3)
    draw.line((left, bottom, right, bottom), fill="#333333", width=3)
    draw.text((520, 875), "Peak absolute forward-flow value (encoded units)",
              fill="#202124", font=font(24))
    image.save(path)
    return pearson, spearman


def fit_image(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def make_overview(root: Path, rows: list[dict], path: Path) -> None:
    cell_w, cell_h, label_h = 350, 193, 36
    canvas = Image.new("RGB", (5 * cell_w, 5 * (cell_h + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    for row in rows:
        scene_id = row["scene_id"]
        col, grid_row = scene_id % 5, scene_id // 5
        x, y = col * cell_w, grid_row * (cell_h + label_h)
        start = fit_image(root / str(scene_id) / "rgba_00000.png", (cell_w // 2, cell_h))
        final = fit_image(root / str(scene_id) / "rgba_00131.png", (cell_w // 2, cell_h))
        canvas.paste(start, (x, y + label_h))
        canvas.paste(final, (x + cell_w // 2, y + label_h))
        label = f"ID {scene_id:02d} | fallen {row['fallen_at_frame_131']}/9 | {row['outcome_strict']}"
        draw.rectangle((x, y, x + cell_w, y + label_h), fill=COLORS[row["outcome_strict"]])
        draw.text((x + 7, y + 10), label, fill="white")
    canvas.save(path, quality=92)


def make_paired_examples(root: Path, path: Path) -> None:
    scene_ids = [2, 20, 3, 22, 10, 19]
    frames = [0, 40, 80, 131]
    frame_w, frame_h, label_h = 294, 162, 34
    canvas = Image.new("RGB", (len(frames) * frame_w, len(scene_ids) * (frame_h + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    for row_idx, scene_id in enumerate(scene_ids):
        y = row_idx * (frame_h + label_h)
        outcome = OUTCOME[scene_id]
        draw.rectangle((0, y, canvas.width, y + label_h), fill=COLORS[outcome])
        draw.text((8, y + 9),
                  f"ID {scene_id:02d} | fallen {FALLEN_COUNTS[scene_id]}/9 | {outcome}",
                  fill="white")
        for col_idx, frame in enumerate(frames):
            image = fit_image(root / str(scene_id) / f"rgba_{frame:05d}.png", (frame_w, frame_h))
            x = col_idx * frame_w
            canvas.paste(image, (x, y + label_h))
            draw.text((x + 5, y + label_h + 5), f"t={frame}", fill="white",
                      stroke_width=2, stroke_fill="black")
    canvas.save(path, quality=94)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worldbench-root", type=Path,
                        default=Path("/villa/wanghao26/worldbench/IntuitivePhysics"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("docs/assets/worldbench_dominoes"))
    args = parser.parse_args()
    domino_root = args.worldbench_root / "scenes/support_rel/dominoes"
    question_path = args.worldbench_root / "textual_questions/support_rel.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_rows(domino_root, question_path)
    write_csv(rows, args.output_dir / "dominoes_scene_statistics.csv")
    plot_outcomes(rows, args.output_dir / "outcome_distribution.png")
    plot_scene_counts(rows, args.output_dir / "fallen_count_by_scene.png")
    plot_hdr_distribution(rows, args.output_dir / "hdr_outcomes.png")
    pearson, spearman = plot_flow(rows, args.output_dir / "flow_vs_fallen.png")
    make_overview(domino_root, rows, args.output_dir / "all_scenes_start_end.jpg")
    make_paired_examples(domino_root, args.output_dir / "paired_examples_timeline.jpg")
    summary = {
        "num_scenes": len(rows),
        "strict_outcomes": dict(Counter(row["outcome_strict"] for row in rows)),
        "total_fallen_at_frame_131": sum(row["fallen_at_frame_131"] for row in rows),
        "mean_fallen_per_scene": float(np.mean([row["fallen_at_frame_131"] for row in rows])),
        "median_fallen_per_scene": float(np.median([row["fallen_at_frame_131"] for row in rows])),
        "pearson_peak_flow_vs_fallen": pearson,
        "spearman_peak_flow_vs_fallen": spearman,
        "hdr_counts": dict(Counter(row["hdr"] for row in rows)),
        "floor_friction_values": sorted({row["floor_friction"] for row in rows}),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
