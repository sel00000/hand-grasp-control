"""The graphs in docs/graphs, in English and Korean, drawn from the evaluation records in results/ only.

    python docs/graphs/src/make_graphs.py [out_dir]     (default docs/graphs)
        -> <name>.png (English) and <name>.ko.png (Korean)

The Korean labels need a font with Hangul. The graphs in this repository were drawn with Malgun Gothic.
Set HANGUL_FONT to one or more font files (separated by the path separator, regular weight first),
or install one of the families listed in KOREAN_FAMILIES.
"""
import json
import os
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

REPO = Path(__file__).resolve().parents[3]          # docs/graphs/src/ -> repository root
RESULTS = REPO / "results"
FILES = {  # record -> file in results/
    "eval_m1/summary.json": "basic-shapes.json",
    "eval_m1_rough/summary.json": "basic-shapes-rough.json",
    "objects/sweep.json": "small-objects-friction-sweep.json",
    "objects/egg_gentle/log.npz": "episodes/grasp-egg/log.npz",
    "inhand/coin_flick/flip_robust.json": "inhand/coin-flick/flip_robust.json",
    "inhand/coin_flick/flip_limited_robust.json": "inhand/coin-flick/flip_limited_robust.json",
    "inhand/baoding/result.json": "inhand/baoding/result.json",
    "inhand/baoding/robustness.json": "inhand/baoding/robustness.json",
    "inhand/baoding_mpc/result.json": "inhand/baoding-feedback/result.json",
    "inhand/baoding_mpc/robustness.json": "inhand/baoding-feedback/robustness.json",
    "inhand/pen_spin/result.json": "inhand/pencil/result.json",
}
KOREAN_FAMILIES = ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "AppleGothic")


def record(rel):
    return RESULTS / FILES[rel]


def korean_family():
    files = [f for f in os.environ.get("HANGUL_FONT", "").split(os.pathsep) if f]
    for f in files:
        font_manager.fontManager.addfont(f)
    if files:
        return font_manager.FontProperties(fname=files[0]).get_name()
    names = {f.name for f in font_manager.fontManager.ttflist}
    for fam in KOREAN_FAMILIES:
        if fam in names:
            return fam
    warnings.warn("no font with Hangul found: the Korean graphs will show empty boxes (set HANGUL_FONT)")
    return "DejaVu Sans"


plt.rcParams.update({
    "font.family": korean_family(), "axes.unicode_minus": False, "font.size": 9.5,
    "axes.edgecolor": "#c8c8c8", "axes.linewidth": 0.8, "axes.labelcolor": "#444444",
    "xtick.color": "#555555", "ytick.color": "#555555", "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": "#191919", "axes.titlelocation": "left", "axes.titlepad": 10,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 100,
    "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.12,
})
TEXT, TEXT2 = "#191919", "#666666"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # validated categorical slots 1-4
ORD = ["#84b9f3", "#2370cd", "#0e3d7e"]                      # validated ordinal blue ramp (light -> dark)


def load(rel):
    return json.load(open(record(rel), encoding="utf-8"))


T = {  # every label, in both languages
    "en": {
        "box": "Box 45 mm", "cylinder": "Cylinder Ø45 mm", "sphere": "Ball Ø55 mm",
        "normal": "Normal conditions", "rough": "Rough conditions (calibration errors, noise)",
        "succ20": "Successful trials (of 20)", "succ10": "Successful trials (of 10)", "succ7": "Successful trials (of 7)",
        "g1_title": "Pick-carry-place of three basic shapes (firm force class)",
        "g1_note": "First reported as 60/60 and 57/60 while the hand-object friction was always 1.0 by mistake;\n"
                   "re-measured with friction 0.6-1.0 applied: {n} and {r}.",
        "g2_title": "Contact force per finger while carrying, by force class",
        "g2_y": "Force per finger [N]", "target": "target", "gentle": "Gentle", "firm": "Firm",
        "power": "Power\n(2.5x heavier objects)",
        "g3_title": "One gentle grasp of an egg, step by step",
        "g3_f": "Fingertip force [N]", "g3_h": "Egg height [mm]\n(above the table)", "g3_t": "Time [s]",
        "thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring",
        "stages": {"P3_REACH": "Reach", "P4_GRASP": "Close", "P5_SECURE": "Test lift", "P6_LIFT": "Lift",
                   "P7_CARRY": "Carry", "P8_PLACE": "Put down", "P9_RELEASE": "Open", "P10_RETREAT": "Retreat"},
        "g4_title": "Fragile and small objects: successful trials by fingertip friction (gentle class)",
        "g4_note": "Lighter part of a bar: the object was dropped once during the carry and picked up again.",
        "mu": "friction {m}", "bulb": "Light bulb", "egg": "Egg", "grape": "Grape", "strawberry": "Strawberry",
        "chop": "Chopstick\n(round, on rests)", "chopsq": "Chopstick\n(square, on rests)",
        "g5_title": "Largest force one fingertip put on the object vs. the assumed damage limit",
        "g5_x": "Force [N] (logarithmic scale)", "g5_gentle": "largest fingertip force, gentle class",
        "g5_firm": "largest fingertip force, firm class", "g5_limit": "assumed damage limit (a low stand-in)",
        "g5_egg": "egg crushed between plates: 38-57 N (measured, literature)",
        "g6_title": "Coin flip with turnover: successes under perturbation",
        "g6_note": "7 trials per friction value; start position shifted by up to 1.5 mm.",
        "g6_full": "Fast flick (thumb up to 20 rad/s)", "g6_lim": "Thumb limited to 15 rad/s", "coinmu": "coin friction {m}",
        "g7_title": "Two balls: how far the pair turned in 20 s",
        "g7_x": "Turned angle [degrees]", "g7_goal": "one full turn",
        "g7_rows": ["Open loop,\nexact start", "Open loop,\nstart ±3 mm", "Feedback,\nexact start",
                    "Feedback,\nstart ±3 mm", "Feedback, ±3 mm and\nother ball properties"],
        "g7_kept": "both balls stayed in the hand for 20 s", "g7_lost": "a ball left the hand",
        "g8_title": "Pencil on the palm: rotation over one minute",
        "g8_y": "Pencil direction [degrees]", "g8_t": "Time [s]", "g8_goal": "one full turn (360°)",
        "g8_end": "stops at {v:.0f}°",
    },
    "ko": {
        "box": "상자 45 mm", "cylinder": "원통 지름 45 mm", "sphere": "공 지름 55 mm",
        "normal": "일반 조건", "rough": "거친 조건(보정 오차·잡음)",
        "succ20": "성공 횟수 (20회 중)", "succ10": "성공 횟수 (10회 중)", "succ7": "성공 횟수 (7회 중)",
        "g1_title": "기본 도형 세 가지 잡아 옮기기 (보통 힘 등급)",
        "g1_note": "처음에는 손과 물체 사이 마찰이 실수로 늘 1.0인 상태에서 60/60, 57/60으로 보고했다.\n"
                   "마찰 0.6–1.0을 실제로 적용해 다시 잰 값: {n}, {r}.",
        "g2_title": "옮기는 동안 손가락 하나가 누른 힘 (힘 등급별)",
        "g2_y": "손가락당 힘 [N]", "target": "목표", "gentle": "약한 등급", "firm": "보통 등급",
        "power": "강한 등급\n(2.5배 무거운 물체)",
        "g3_title": "달걀을 약한 힘으로 한 번 잡아 옮기는 과정",
        "g3_f": "손끝 힘 [N]", "g3_h": "달걀 높이 [mm]\n(식탁 기준)", "g3_t": "시간 [초]",
        "thumb": "엄지", "index": "검지", "middle": "중지", "ring": "약지",
        "stages": {"P3_REACH": "다가가기", "P4_GRASP": "쥐기", "P5_SECURE": "시험 들기", "P6_LIFT": "들기",
                   "P7_CARRY": "옮기기", "P8_PLACE": "내려놓기", "P9_RELEASE": "손 펴기", "P10_RETREAT": "물러나기"},
        "g4_title": "깨지기 쉬운 물체·작은 물체: 손끝 마찰별 성공 횟수 (약한 힘 등급)",
        "g4_note": "막대의 옅은 부분: 옮기다 한 번 떨어뜨린 뒤 다시 집어 끝낸 횟수.",
        "mu": "마찰 {m}", "bulb": "전구", "egg": "달걀", "grape": "포도", "strawberry": "딸기",
        "chop": "젓가락\n(둥근, 받침 위)", "chopsq": "젓가락\n(각진, 받침 위)",
        "g5_title": "손끝 하나가 물체에 준 가장 큰 힘과 가정한 손상 한계",
        "g5_x": "힘 [N] (로그 눈금)", "g5_gentle": "손끝 힘 최대, 약한 등급", "g5_firm": "손끝 힘 최대, 보통 등급",
        "g5_limit": "가정한 손상 한계(낮게 잡은 대용값)", "g5_egg": "달걀이 판 사이에서 깨지는 힘: 38–57 N (문헌 측정값)",
        "g6_title": "동전 뒤집기: 조건을 흔들었을 때 성공 횟수",
        "g6_note": "마찰값마다 7회, 시작 위치를 최대 1.5 mm 옮김.",
        "g6_full": "빠른 튕기기 (엄지 최고 20 rad/s)", "g6_lim": "엄지 속도 15 rad/s 이하", "coinmu": "동전 마찰 {m}",
        "g7_title": "공 두 개: 20초 동안 두 공을 잇는 선이 돈 각도",
        "g7_x": "돈 각도 [도]", "g7_goal": "한 바퀴",
        "g7_rows": ["정해진 동작,\n정확한 시작", "정해진 동작,\n시작 ±3 mm", "피드백 제어,\n정확한 시작",
                    "피드백 제어,\n시작 ±3 mm", "피드백 제어, ±3 mm에\n공의 성질도 다름"],
        "g7_kept": "20초 동안 두 공이 손 안에 있음", "g7_lost": "공이 손을 벗어남",
        "g8_title": "손바닥 위 연필: 1분 동안 돈 각도",
        "g8_y": "연필 방향 [도]", "g8_t": "시간 [초]", "g8_goal": "한 바퀴 (360°)", "g8_end": "{v:.0f}°에서 멈춤",
    },
}


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, zorder=0)
    ax.set_axisbelow(True)


def note(ax, text):
    """A short explanation between the title and the plot."""
    ax.text(0.0, 1.015, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.3, color=TEXT2,
            linespacing=1.35)


def g1(L, out):
    m1, m1r = load("eval_m1/summary.json")["rows"], load("eval_m1_rough/summary.json")["rows"]
    shapes = ["box", "cylinder", "sphere"]
    n = [sum(r["success"] for r in m1 if r["cls"] == "FIRM" and r["object"] == s) for s in shapes]
    r = [sum(r["success"] for r in m1r if r["cls"] == "FIRM" and r["object"] == s) for s in shapes]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    x = np.arange(3)
    w = 0.3
    for k, (vals, lab) in enumerate(((n, L["normal"]), (r, L["rough"]))):
        b = ax.bar(x + (k - 0.5) * w, vals, w, color=CAT[k], edgecolor="white", linewidth=1.5, label=lab, zorder=3)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.4, f"{v}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, [L[s] for s in shapes])
    ax.set_ylim(0, 23)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_ylabel(L["succ20"])
    ax.set_title(L["g1_title"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.8)
    style(ax)
    note(ax, L["g1_note"].format(n=f"{sum(n)}/60", r=f"{sum(r)}/60"))
    ax.set_title(L["g1_title"], pad=34)
    fig.savefig(out)
    plt.close(fig)


def g2(L, out):
    rows = load("eval_m1/summary.json")["rows"]
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    rng = np.random.default_rng(0)
    for k, (cls, lab, target) in enumerate((("GENTLE", L["gentle"], 0.5), ("FIRM", L["firm"], 1.0),
                                             ("POWER", L["power"], None))):
        v = np.array([r["hold_force_finger"] for r in rows if r["cls"] == cls and r.get("hold_force_finger") is not None])
        xs = k + rng.uniform(-0.16, 0.16, len(v))
        ax.scatter(xs, v, s=22, color=ORD[k], edgecolor="white", linewidth=0.8, zorder=3)
        ax.plot([k - 0.26, k + 0.26], [np.mean(v)] * 2, color=TEXT, linewidth=1.6, zorder=4)
        ax.text(k + 0.3, np.mean(v), f"{np.mean(v):.2f} N", va="center", fontsize=8.8, color=TEXT)
        if target:
            ax.plot([k - 0.3, k + 0.3], [target] * 2, color=TEXT2, linewidth=0.9, zorder=2)
            ax.text(k - 0.32, target, L["target"] + f" {target:.1f}", ha="right", va="center", fontsize=8, color=TEXT2)
    ax.set_xticks([0, 1, 2], [L["gentle"], L["firm"], L["power"]])
    ax.set_xlim(-0.8, 2.8)
    ax.set_ylim(0, 1.5)
    ax.set_ylabel(L["g2_y"])
    ax.set_title(L["g2_title"])
    style(ax)
    fig.savefig(out)
    plt.close(fig)


def g3(L, out):
    d = np.load(record("objects/egg_gentle/log.npz"))
    t, f, h = d["t"], d["f_true"], 1e3 * (d["obj"][:, 2] - 0.40)
    ph = np.array([str(p).split("/")[0] for p in d["phase"]])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.0, 4.3), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    for k, name in enumerate(("thumb", "index", "middle", "ring")):
        a1.plot(t, f[:, k], color=CAT[k], linewidth=1.6, label=L[name], zorder=3)
    a2.plot(t, h, color=CAT[0], linewidth=1.8, zorder=3)
    # stage bands
    edges = [0] + [i for i in range(1, len(ph)) if ph[i] != ph[i - 1]] + [len(ph) - 1]
    shade = False
    for i0, i1 in zip(edges[:-1], edges[1:]):
        name = ph[i0]
        if name not in L["stages"]:
            continue
        shade = not shade
        for a in (a1, a2):
            if shade:
                a.axvspan(t[i0], t[i1], color="#f3f5f8", zorder=0)
        if t[i1] - t[i0] > 0.45:
            row = 1.02 if shade else 1.11
            a1.text((t[i0] + t[i1]) / 2, row, L["stages"][name], transform=a1.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=7.8, color=TEXT2)
    a1.set_ylabel(L["g3_f"])
    a2.set_ylabel(L["g3_h"])
    a2.set_xlabel(L["g3_t"])
    a1.set_ylim(bottom=0)
    a1.legend(loc="upper left", ncol=4, fontsize=8.3)
    fig.suptitle(L["g3_title"], x=0.01, y=1.06, ha="left", fontsize=11, fontweight="bold", color=TEXT)
    for a in (a1, a2):
        style(a)
    fig.savefig(out)
    plt.close(fig)


def g4(L, out):
    rows = load("objects/sweep.json")["rows"]
    objs = [("bulb", "bulb"), ("egg", "egg"), ("grape", "grape"), ("strawberry", "strawberry"), ("chopstick", "chop"),
            ("chopstick_square", "chopsq")]
    mus = [0.5, 0.7, 1.0]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.24
    x = np.arange(len(objs))
    for k, mu in enumerate(mus):
        clean, again = [], []
        for o, _ in objs:
            sel = [r for r in rows if r["object"] == o and r["cls"] == "GENTLE" and abs(r["mu_set"] - mu) < 1e-9]
            ok = [r for r in sel if r["success"]]
            a = sum(1 for r in ok if (r.get("carry_drops") or 0) > 0 or r.get("first_failure") in ("grasp lost", "load lost", "seen empty"))
            clean.append(len(ok) - a)
            again.append(a)
        xs = x + (k - 1) * w
        ax.bar(xs, clean, w, color=ORD[k], edgecolor="white", linewidth=1.5, zorder=3, label=L["mu"].format(m=f"{mu:.1f}"))
        ax.bar(xs, again, w, bottom=clean, color=ORD[k], alpha=0.35, edgecolor="white", linewidth=1.5, zorder=3)
        for xi, c, a in zip(xs, clean, again):
            ax.text(xi, c + a + 0.25, f"{c + a}", ha="center", va="bottom", fontsize=7.8, color=TEXT)
    ax.set_xticks(x, [L[k] for _, k in objs], fontsize=8.6)
    ax.set_ylim(0, 11.8)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_ylabel(L["succ10"])
    ax.set_title(L["g4_title"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.6)
    style(ax)
    note(ax, L["g4_note"])
    ax.set_title(L["g4_title"], pad=22)
    fig.savefig(out)
    plt.close(fig)


def g5(L, out):
    rows = load("objects/sweep.json")["rows"]
    objs = ["bulb", "egg", "grape", "strawberry"]
    limits = {"bulb": 10.0, "egg": 20.0, "grape": 5.0, "strawberry": 5.0}
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    y = np.arange(len(objs))[::-1]
    for yi, o in zip(y, objs):
        g = max(r["peak_contact"] for r in rows if r["object"] == o and r["cls"] == "GENTLE")
        f = max(r["peak_contact"] for r in rows if r["object"] == o and r["cls"] == "FIRM")
        ax.plot([g, limits[o]], [yi, yi], color="#d9dde3", linewidth=1.2, zorder=1)
        ax.scatter([g], [yi + 0.12], s=60, color=CAT[0], edgecolor="white", linewidth=1.5, zorder=3,
                   label=L["g5_gentle"] if o == "bulb" else None)
        ax.scatter([f], [yi - 0.12], s=60, color=CAT[1], edgecolor="white", linewidth=1.5, zorder=3,
                   label=L["g5_firm"] if o == "bulb" else None)
        ax.scatter([limits[o]], [yi], s=120, marker="|", color=TEXT, linewidth=2.2, zorder=3,
                   label=L["g5_limit"] if o == "bulb" else None)
        ax.text(g, yi + 0.3, f"{g:.1f}", ha="center", fontsize=7.8, color=TEXT)
        ax.text(f, yi - 0.42, f"{f:.1f}", ha="center", fontsize=7.8, color=TEXT)
    eg = objs.index("egg")
    ax.axvspan(38, 57, ymin=(y[eg] - 0.4 + 0.7) / (len(objs) + 0.4), ymax=(y[eg] + 0.4 + 0.7) / (len(objs) + 0.4),
               color=CAT[2], alpha=0.25, zorder=0, label=L["g5_egg"])
    ax.set_xscale("log")
    ax.set_xlim(0.5, 80)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_yticks(y, [L[o] for o in objs])
    ax.set_ylim(-0.7, len(objs) - 0.3)
    ax.set_xlabel(L["g5_x"])
    ax.set_title(L["g5_title"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=8.2)
    style(ax, grid="x")
    fig.savefig(out)
    plt.close(fig)


def g6(L, out):
    c, cl = load("inhand/coin_flick/flip_robust.json"), load("inhand/coin_flick/flip_limited_robust.json")
    mus = ["0.3", "0.5", "0.8"]
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    x = np.arange(3)
    w = 0.3
    for k, (d, lab) in enumerate(((c, L["g6_full"]), (cl, L["g6_lim"]))):
        vals = [d["per_friction"][m]["successes"] for m in mus]
        b = ax.bar(x + (k - 0.5) * w, vals, w, color=CAT[k], edgecolor="white", linewidth=1.5, label=lab, zorder=3)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.12, f"{v}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, [L["coinmu"].format(m=m) for m in mus])
    ax.set_ylim(0, 7.6)
    ax.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax.set_ylabel(L["succ7"])
    ax.set_title(L["g6_title"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.6)
    style(ax)
    note(ax, L["g6_note"])
    ax.set_title(L["g6_title"], pad=22)
    fig.savefig(out)
    plt.close(fig)


def g7(L, out):
    ol = load("inhand/baoding/result.json")
    olr = load("inhand/baoding/robustness.json")
    fb = load("inhand/baoding_mpc/result.json")
    fbr = load("inhand/baoding_mpc/robustness.json")
    groups = [
        [(abs(ol["rotation_deg"]), bool(ol["both_in_hand_whole_run"]))],
        [(abs(r["rotation_deg"]), bool(r["both_in_hand_whole_run"])) for r in olr],
        [(abs(fb["rotation_deg"]), bool(fb["both_in_hand_whole_run"]))],
        [(abs(r["rotation_signed_deg"]), r["both_in_hand_until"] >= 19.99) for r in fbr["start"]["runs"]],
        [(abs(r["rotation_signed_deg"]), r["both_in_hand_until"] >= 19.99) for r in fbr["mismatch"]["runs"]],
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    rng = np.random.default_rng(1)
    ys = np.arange(len(groups))[::-1]
    shown = set()
    for yi, g in zip(ys, groups):
        for v, kept in g:
            jitter = rng.uniform(-0.17, 0.17) if len(g) > 1 else 0.0
            lab = L["g7_kept"] if kept else L["g7_lost"]
            ax.scatter([v], [yi + jitter], s=46, zorder=3, label=None if lab in shown else lab,
                       color=CAT[0] if kept else "white", edgecolor=CAT[0], linewidth=1.6)
            shown.add(lab)
    ax.axvline(360, color=TEXT2, linewidth=1.0, zorder=1)
    ax.text(366, -0.45, L["g7_goal"], fontsize=8.3, color=TEXT2, va="center")
    ax.set_yticks(ys, L["g7_rows"], fontsize=8.4)
    ax.set_xlim(0, 560)
    ax.set_ylim(-0.7, len(groups) - 0.4)
    ax.set_xlabel(L["g7_x"])
    ax.set_title(L["g7_title"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.4)
    style(ax, grid="x")
    fig.savefig(out)
    plt.close(fig)


def g8(L, out):
    p = load("inhand/pen_spin/result.json")
    yaw = np.array(p["yaw_deg_every_1s_60s"], float)
    t = np.arange(len(yaw))
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    ax.plot(t, yaw, color=CAT[0], linewidth=2.0, zorder=3)
    ax.scatter([t[-1]], [yaw[-1]], s=40, color=CAT[0], edgecolor="white", linewidth=1.5, zorder=4)
    ax.text(t[-1] - 0.5, yaw[-1] + 18, L["g8_end"].format(v=yaw[-1]), ha="right", fontsize=8.6, color=TEXT)
    ax.axhline(360, color=TEXT2, linewidth=1.0, zorder=1)
    ax.text(0.5, 368, L["g8_goal"], fontsize=8.3, color=TEXT2, va="bottom")
    ax.set_ylim(0, 420)
    ax.set_yticks([0, 90, 180, 270, 360])
    ax.set_xlim(0, 60)
    ax.set_xlabel(L["g8_t"])
    ax.set_ylabel(L["g8_y"])
    ax.set_title(L["g8_title"])
    style(ax)
    fig.savefig(out)
    plt.close(fig)


GRAPHS = {"basic-shapes": g1, "force-classes": g2, "egg-timeline": g3, "small-objects-friction": g4,
          "forces-vs-limits": g5, "coin-flip-robustness": g6, "baoding-rotation": g7, "pencil-rotation": g8}

if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "docs" / "graphs"
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in GRAPHS.items():
        for lang in ("en", "ko"):
            path = out / (f"{name}.png" if lang == "en" else f"{name}.ko.png")
            fn(T[lang], path)
            print(path)
