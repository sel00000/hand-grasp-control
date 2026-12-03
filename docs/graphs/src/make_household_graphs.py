"""Draw the published household figures from results/household, in English and Korean.

    python docs/graphs/src/make_household_graphs.py [output_directory]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[3]


LABELS = {
    "aa_battery": ("강체", "AA 건전지 · 눕힘", "AA battery, lying"),
    "aa_battery_upright": ("강체", "AA 건전지 · 세움", "AA battery, upright"),
    "bottle_cap": ("강체", "페트병 뚜껑", "Bottle cap"),
    "sponge": ("유연체", "스펀지", "Sponge"),
    "tissue_wad": ("유연체", "휴지 뭉치", "Tissue wad"),
    "charging_cable": ("케이블 하네스", "충전 케이블 · 선 중앙", "Cable, mid-span"),
    "potato_chip": ("취성물", "감자칩", "Potato chip"),
}


def korean_font():
    families = ("Malgun Gothic", "Noto Sans KR", "Noto Sans CJK KR", "AppleGothic")
    available = set(font_manager.get_font_names())
    if not available.intersection(families):  # the font cache can predate a user's Korean fonts
        for file in font_manager.findSystemFonts():
            if any(key in Path(file).stem.lower() for key in ("malgun", "notosanskr", "notosanscjk", "applegothic")):
                font_manager.fontManager.addfont(file)
        available = set(font_manager.get_font_names())
    family = next((f for f in families if f in available), None)
    if family:
        plt.rcParams["font.family"] = family
    return family


def plot(cells, sweep, path, korean):
    labels = [v[1 if korean else 2] for v in LABELS.values()]
    by_condition = {(r["object"], r["force_class"], r["mu_set"]): r for r in cells}
    columns = [(cls, mu) for cls in sweep["classes"] for mu in sweep["mu"]]
    cmap = LinearSegmentedColormap.from_list("success", ["#f1f3f4", "#9cd2cd", "#176f72", "#073f48"])
    cmap.set_bad("#e5e8eb")
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.1))
    fig.subplots_adjust(left=0.127, right=0.985, top=0.72, bottom=0.165, wspace=0.10)
    title = "생활 물체를 들어 올리고 옮길 수 있는가" if korean else "Picking up and transferring household objects"
    fig.text(0.035, 0.91, title, fontsize=23, weight="bold", color="#183b41")
    subtitle = ("Wuji Hand 2.2 왼손  ·  MuJoCo  ·  평평한 식탁  ·  물체 자세와 힘·마찰 조합당 10회"
                if korean else "Wuji Hand 2.2 left hand  ·  MuJoCo  ·  bare tabletop  ·  successes / trials per cell")
    fig.text(0.036, 0.854, subtitle, fontsize=11, color="#445a60")
    headings = (("Pick · 들어 올림", "Place · 놓기 시도 중 성공", "Pick-and-place · 전 과정") if korean
                else ("Pickup", "Placement among release attempts", "Drop-free pick-and-place"))
    for ax, field, heading in zip(axes, ("picked_up", "place_success", "clean_transfer"), headings):
        denominator = "release_attempted" if field == "place_success" else "trials"
        grid = [[by_condition[obj, cls, mu] for cls, mu in columns] for obj in LABELS]
        values = np.array([[cell[field] / cell[denominator] if cell[denominator] else np.nan for cell in row]
                           for row in grid])
        ax.imshow(values, vmin=0, vmax=1, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.set_title(heading, fontsize=15, weight="bold", loc="left", pad=16, color="#183b41")
        ax.set_xticks(range(len(columns)), [f"{mu:.1f}" for _, mu in columns], fontsize=10)
        ax.set_yticks(range(len(labels)), labels if ax is axes[0] else [""] * len(labels), fontsize=11)
        ax.tick_params(length=0, pad=6)
        for i, cls in enumerate(sweep["classes"]):
            left = i * len(sweep["mu"])
            center = left + (len(sweep["mu"]) - 1) / 2
            ax.text(center, -0.12, cls, transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=10, weight="bold", color="#344e54")
            if i:
                ax.axvline(left - 0.5, color="white", lw=3)
        ax.set_xticks(np.arange(0.5, len(columns) - 0.5), minor=True)
        ax.set_yticks(np.arange(0.5, len(labels) - 0.5), minor=True)
        ax.grid(which="minor", color="white", lw=1.4)
        ax.tick_params(which="minor", length=0)
        for i, row in enumerate(grid):
            for j, cell in enumerate(row):
                count = f"{cell[field]}/{cell[denominator]}" if cell[denominator] else "—"
                ax.text(j, i, count, ha="center", va="center", fontsize=11,
                        color="white" if values[i, j] >= 0.57 else "#223a41")
        for spine in ax.spines.values():
            spine.set_visible(False)
    note = ("가로축은 설정 마찰계수 µ (시도별 ±10%).  Pick과 전 과정의 분모는 전체 시행, "
            "Place의 분모는 목표에서 손을 열기 시작한 시행이다.  — 는 놓기 단계 미도달."
            if korean else "Nominal friction varies ±10% per trial. Pickup and full task use all trials. "
            "Placement uses release attempts. A dash means release was never reached.")
    fig.text(0.036, 0.027, note, fontsize=10, color="#445a60")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def chip_forces(sweep, path, korean):
    rows = sorted((r for r in sweep["rows"] if r["object"] == "potato_chip_raised" and r["cls"] == "GENTLE"
                   and r["mu_set"] == 0.7), key=lambda r: r["seed"])
    if not rows:
        return
    limit = rows[0]["damage_force"]
    count = sum(r["damaged"] for r in rows)
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.17, top=0.74)
    title = (f"받침 위 감자칩, {len(rows)}회 중 {count}회가 가정한 손상 하중을 넘었다" if korean
             else f"Chip on rests exceeded the assumed load limit in {count} of {len(rows)} trials")
    fig.text(0.04, 0.89, title, fontsize=18, weight="bold", color="#183b41")
    subtitle = "15 mm 받침  ·  GENTLE  ·  설정 마찰계수 0.7" if korean else "15 mm rests  ·  GENTLE  ·  nominal friction 0.7"
    fig.text(0.04, 0.81, subtitle, fontsize=11, color="#445a60")
    seeds = np.array([r["seed"] for r in rows])
    ax.scatter(seeds - 0.10, [r["peak_contact"] for r in rows], s=50, c="#176f72", zorder=3,
               label="손 마디 하나" if korean else "Single hand link")
    ax.scatter(seeds + 0.10, [r["peak_support"] for r in rows], s=49, marker="D", c="#af5733", zorder=3,
               label="받침 전체" if korean else "Support")
    ax.axhline(limit, color="#575f63", linestyle="--", lw=1.3,
               label=f"가정한 손상 하중 {limit:g} N" if korean else f"Assumed damage limit {limit:g} N")
    ax.set_xticks(seeds, [str(seed) for seed in seeds])
    ax.set_xlabel("시드" if korean else "Seed")
    ax.set_ylabel("최대 법선력 [N]" if korean else "Peak normal force [N]")
    ax.set_ylim(bottom=0, top=1.3 * max(limit, max(max(r["peak_contact"], r["peak_support"]) for r in rows)))
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", ncols=3, frameon=False)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", nargs="?", type=Path, default=ROOT / "docs/graphs/household")
    out = parser.parse_args().output_directory
    out.mkdir(parents=True, exist_ok=True)
    records = ROOT / "results/household"
    tabletop = json.loads((records / "sweep.json").read_text(encoding="utf-8"))
    support = json.loads((records / "support/sweep.json").read_text(encoding="utf-8"))
    with (records / "conditions.csv").open(encoding="utf-8-sig", newline="") as fh:
        cells = list(csv.DictReader(fh))
    for cell in cells:
        cell["mu_set"] = float(cell["mu_set"])
        for field in ("trials", "picked_up", "release_attempted", "place_success", "clean_transfer"):
            cell[field] = int(cell[field])
    for korean, suffix in [(False, ""), (True, ".ko")]:
        with plt.rc_context():
            if korean and not korean_font():
                raise SystemExit("A Hangul font is required for the Korean figures (e.g. Noto Sans KR).")
            plot(cells, tabletop, out / f"pick-place{suffix}.png", korean)
            chip_forces(support, out / f"chip-forces{suffix}.png", korean)


if __name__ == "__main__":
    main()
