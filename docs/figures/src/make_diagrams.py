"""Architecture, pipeline and stage-sequence diagrams (English and Korean) in the visual language of the
csi-multiperson architecture figure: a bold title with a grey subtitle, rounded panels in mint / lavender / light
grey, small coloured token squares, solid arrows for what runs on the robot, dashed arrows and a dashed panel for
what happens offline, a legend at the bottom right.

    python make_diagrams.py <build_dir>      -> <build_dir>/<name>_<lang>.svg and .html (rendered by Chrome)
"""
import sys
from html import escape
from pathlib import Path

INK, INK2, GRID = "#1b1f24", "#5b6470", "#c6ced8"
MINT, MINT_S = "#e4f6f1", "#8fd3c2"
LAV, LAV_S = "#eeeaf8", "#b6aae8"
GREY, GREY_S = "#f5f7fa", "#c6ced8"
BLOCK = "#f8fafc"
BLOCK_MINT, BLOCK_LAV = "#f3fbf8", "#f6f4fc"
TOK = ["#4fc1ae", "#9b87e8", "#e8b94a"]                    # token squares, as in the reference figure
DONE, DONE_S = "#d7f0e8", "#4fb59e"


def text_width(s, size):
    """Rough rendered width: Hangul about one em, other characters about 0.56 em."""
    return sum(size * (0.95 if "\uac00" <= ch <= "\ud7a3" else 0.56) for ch in s)


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=14, weight=500, fill=INK, anchor="middle", italic=False, halo=False):
        st = ' font-style="italic"' if italic else ""
        if halo:
            st += ' stroke="#ffffff" stroke-width="4" paint-order="stroke"'
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                 f'text-anchor="{anchor}"{st}>{escape(s)}</text>')

    def lines(self, x, y, items, size=12.5, fill=INK2, gap=None, anchor="middle", weight=400):
        gap = gap or size * 1.35
        for k, s in enumerate(items):
            self.text(x, y + k * gap, s, size=size, weight=weight, fill=fill, anchor=anchor)

    def rect(self, x, y, w, h, fill, stroke, rx=12, sw=1.4, dash=False):
        d = ' stroke-dasharray="7 5"' if dash else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def panel(self, x, y, w, h, title, sub=None, fill=GREY, stroke=GREY_S, dash=False, tsize=21):
        self.rect(x, y, w, h, fill, stroke, rx=14, sw=1.6, dash=dash)
        self.text(x + w / 2, y + 34, title, size=tsize, weight=700)
        if sub:
            self.text(x + w / 2, y + 56, sub, size=13, weight=500, fill=INK2)

    def block(self, x, y, w, h, title, items=(), fill=BLOCK, stroke=GRID, dash=False, status=None, tsize=15):
        self.rect(x, y, w, h, fill, stroke, rx=10, sw=1.2, dash=dash)
        n = len(items) + (1 if status else 0)
        top = y + h / 2 - (n * 17.5) / 2 + 4
        self.text(x + w / 2, top, title, size=tsize, weight=650)
        self.lines(x + w / 2, top + 20, list(items), size=12.5)
        if status:
            self.text(x + w / 2, top + 20 + len(items) * 16.9, status, size=11.5, weight=500, fill="#8a929c", italic=True)

    def tokens(self, x, y, n=6, colors=None, size=13, gap=4, dots=True):
        colors = colors or [TOK[0]]
        for k in range(n):
            self.add(f'<rect x="{x + k * (size + gap):.1f}" y="{y:.1f}" width="{size}" height="{size}" rx="2.5" '
                     f'fill="{colors[k % len(colors)]}" opacity="0.92"/>')
        if dots:
            self.text(x + n * (size + gap) + 10, y + size - 1, "…", size=15, weight=700, fill=INK2)

    def arrow(self, pts, dash=False, sw=2.2, color=INK):
        d = "M" + " L".join(f"{px:.1f} {py:.1f}" for px, py in pts)
        st = ' stroke-dasharray="8 6"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{st} '
                 f'marker-end="url(#ah)" stroke-linejoin="round"/>')

    def chip(self, x, y, w, h, s, fill, stroke, size=13, weight=550, dash=False, color=INK):
        self.rect(x, y, w, h, fill, stroke, rx=h / 2 if h < 34 else 9, sw=1.2, dash=dash)
        self.text(x + w / 2, y + h / 2 + size * 0.36, s, size=size, weight=weight, fill=color)

    def image(self, href, x, y, w, h):
        self.add(f'<clipPath id="clipimg"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/></clipPath>')
        self.add(f'<image href="{href}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" '
                 f'clip-path="url(#clipimg)"/>')
        self.rect(x, y, w, h, "none", GRID, rx=10, sw=1.2)

    def legend(self, x, y, items, w=None):
        w = w or 560
        self.rect(x, y, w, 46, "#ffffff", GRID, rx=6, sw=1.2)
        cx = x + 18
        for kind, label in items:
            if kind in ("solid", "dash"):
                self.arrow([(cx, y + 23), (cx + 52, y + 23)], dash=(kind == "dash"))
                self.text(cx + 62, y + 28, label, size=13.5, weight=500, anchor="start")
                cx += 62 + text_width(label, 13.5) + 30
            else:
                self.rect(cx, y + 13, 40, 20, "#ffffff", INK2, rx=4, sw=1.3, dash=(kind == "dashbox"))
                if kind == "donebox":
                    self.rect(cx, y + 13, 40, 20, DONE, DONE_S, rx=4, sw=1.3)
                self.text(cx + 50, y + 28, label, size=13.5, weight=500, anchor="start")
                cx += 50 + text_width(label, 13.5) + 30

    def svg(self):
        defs = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{INK}"/></marker></defs>')
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}">{defs}<rect width="100%" height="100%" fill="#ffffff"/>'
                + "".join(self.parts) + "</svg>")


# ------------------------------------------------------------------------------------------------ labels
L = {
    "en": {
        "a_title": "Grasp–Carry–Place Control for an Anthropomorphic Hand",
        "a_sub": "Architecture · implemented and tested in MuJoCo 4.0.1 simulation",
        "inputs": "Inputs",
        "in_blocks": [("Task instruction", ["e.g. “move the egg", "to the plate”"]),
                      ("RGB-D camera", ["partial point cloud", "object pose · support height"]),
                      ("Hand sensors", ["joint angles · speeds", "motor effort · temperature", "fingertip touch (optional)"]),
                      ("Arm", ["wrist pose", "force estimate"])],
        "planner": "Planner", "planner_sub": "once per attempt",
        "pl_blocks": [("Grasp type", ["tripod · four-finger wrap", "fingertip pinch"]),
                      ("Approach", ["palm first, from above"]),
                      ("Force class", ["gentle 0.5 N · firm 1 N", "power (from the weight)"]),
                      ("Place spot", ["support height", "fingertip clearance"])],
        "plan_out": "grasp plan", "pl_status": "rule-based · implemented",
        "seq": "Sequencer", "seq_sub": "25 Hz · moves on events",
        "stages": ["Ready", "Look", "Plan", "Pre-shape", "Approach & grasp", "Test lift", "Lift", "Carry",
                   "Put down", "Release", "Retreat"],
        "fail": "on failure", "recover": "Recover", "safe": "Safe stop", "implemented": "implemented",
        "cmd": "Commanders", "cmd_sub": "25 Hz · where to move",
        "cmd_blocks": [("Learned grasp policy", ["approach & grasp only", "(GRIT student)"], True, "planned"),
                       ("Scripts", ["pre-shape · approach · lift", "carry · put-down · retreat"], False, "implemented"),
                       ("Teleoperation / imitation", ["same command format"], True, "planned")],
        "cmd_out": "finger & wrist targets",
        "reg": "Regulator & supervisor", "reg_sub": "500 Hz · how hard",
        "reg_blocks": [("Force cap", ["always on, in every state"]),
                       ("Per-finger state", ["MONITOR → DETECT", "→ REGULATE → RETURN"]),
                       ("Force hold", ["closing-torque loop", "force ladder"]),
                       ("Supervisor", ["limits · temperature", "command loss"])],
        "reg_out": "joint targets · torque · caps",
        "hand": "Hand & arm",
        "drv": ("Hand driver · 1 kHz", ["joint impedance (MIT mode)"]),
        "hand_cap": ["Our hand", "Wuji Hand 2.2 format · left · 20 joints"],
        "arm": ("Arm", ["IK + joint servo", "simulation: wrist pose servo"]),
        "e_scene": "scene", "e_plan": "plan", "e_stage": "stage", "e_tgt": "targets", "e_cmd": "commands",
        "feedback": "feedback every cycle: joint angles · effort · temperature · wrist force · finger events",
        "offline": "Offline only",
        "D": "D. Evaluation gates", "gates": ["G0 simulation ✓", "G1 hand bench", "G2 arm, no object",
                                              "G3 sturdy objects", "G4 fragile objects"],
        "A": "A. Policy training (simulation)", "A_blocks": [("Teacher RL", ["privileged information"]),
                                                             ("Student", ["real-hand signals only"])],
        "A_src": "idea: GRIT", "A_edge": "policy file",
        "C": "C. Teleoperation data", "C_blocks": [("Demonstrations", ["through the regulator"]),
                                                  ("Imitation policy", ["other tasks"])],
        "C_src": "idea: Ruka-v2", "C_edge": "commander",
        "B": "B. Calibration (bench)", "B_blocks": [("Force & stiffness", ["load cell, joint friction"]),
                                                   ("Thresholds · delay · heat", ["contact thresholds"])],
        "B_src": "ideas: Fingers as Legs, self-sensing hand", "B_edge": "force model · thresholds",
        "lg_solid": "runtime (on the robot)", "lg_dash": "offline / planned input", "lg_box": "planned, not implemented",
        # pipeline
        "p_title": "From Simulation to the Real Hand — Pipeline",
        "p_sub": "learning · calibration · data · runtime · evaluation",
        "lane1": "Learning (simulation)", "lane1_blocks": [("Assets", ["hand model (Wuji 2.2 format)", "grasp taxonomy"]),
                                                          ("Teacher RL", ["privileged information", "about 150 M steps"]),
                                                          ("Student distillation", ["signals the real", "hand has"]),
                                                          ("Export", ["ONNX + equivalence test"])],
        "lane2": "Calibration (real hand, arm, camera)",
        "lane2_blocks": [("Hand bench", ["stiffness · friction", "torque caps · delay"]),
                         ("Force calibration", ["load cell → force model"]),
                         ("Thresholds & heat", ["contact thresholds", "thermal limits"])],
        "lane3": "Data (teleoperation)", "lane3_blocks": [("Teleoperation", ["through the regulator"]),
                                                         ("Demonstrations", ["about 100 per task"]),
                                                         ("Imitation policy", ["commander for", "other tasks"])],
        "rt": "Runtime (robot)", "rt_chain": ["perceive", "plan", "sequence", "command", "regulate", "actuate"],
        "rt_log": "logs at 500 Hz",
        "pe_policy": "policy file", "pe_model": "actuator model · randomization ranges", "pe_force": "force model · thresholds · limits",
        "pe_cmd": "commander", "pe_rec": "recordings", "pe_thr": "threshold readjustment",
        "gates_t": "Evaluation gates — attach the next hardware only after passing",
        "gates2": [("G0", "simulation regression", True), ("G1", "hand-only bench", False), ("G2", "arm + hand, no object", False),
                   ("G3", "sturdy objects", False), ("G4", "fragile & new objects", False)],
        "ms_t": "Milestones",
        "ms": [("M0", "design documents", True), ("M1", "simulation, scripted", True), ("M2", "learned policy", False),
               ("M3", "hand driver & calibration", False), ("M4", "arm integration", False),
               ("M5", "policy · planner · recovery", False), ("M6", "teleoperation & imitation", False)],
        "lg_done": "done (this repository)", "lg_plan": "planned",
        # stages
        "s_title": "One attempt, stage by stage",
        "s_sub": "each stage ends on an event, not on a clock",
        "s_stages": [("1 Ready", "check passed"), ("2 Look", "object seen"), ("3 Plan", "grasp plan found"),
                     ("4 Pre-shape", "hand above the object"), ("5 Approach & grasp", "grasp established"),
                     ("6 Test lift", "lifted 1 cm: weight felt or seen"), ("7 Lift", "10 cm up, contact kept"),
                     ("8 Carry", "above the place spot"), ("9 Put down", "support contact felt"),
                     ("10 Release", "all fingers open"), ("11 Retreat", "placement confirmed")],
        "s_recover": "Recover", "s_recover_t": ["if it may be holding: put down first,", "release, back off; look again",
                                                 "retry once, re-plan twice"],
        "s_safe": "Safe stop", "s_safe_t": ["never opens the hand in the air;", "holds and calls the operator"],
        "s_fail": "on failure", "s_next": "next attempt",
        "s_bands": ["wrist", "fingers"], "s_who": [("script / arm path", MINT_S), ("learned policy (planned)", "#9b87e8"),
                                                  ("force regulator", "#e8b94a"), ("idle", "#dfe4ea")],
    },
    "ko": {
        "a_title": "사람 손 모양 로봇 손의 잡아 옮기기 제어",
        "a_sub": "아키텍처 · MuJoCo 4.0.1 시뮬레이션에서 구현하고 시험함",
        "inputs": "입력",
        "in_blocks": [("할 일", ["예: “달걀을", "접시로 옮겨”"]),
                      ("RGB-D 카메라", ["물체의 보이는 면", "물체 자세 · 받침 높이"]),
                      ("손 센서", ["관절 각도 · 속도", "모터 힘 · 온도", "손끝 촉각(선택)"]),
                      ("팔", ["손목 자세", "힘 추정"])],
        "planner": "계획", "planner_sub": "시도마다 한 번",
        "pl_blocks": [("쥐는 방식", ["세 손가락 · 네 손가락 감싸기", "손끝 집기"]),
                      ("다가가는 방향", ["손바닥부터, 위에서"]),
                      ("힘 등급", ["약하게 0.5 N · 보통 1 N", "강하게(무게로 계산)"]),
                      ("놓을 자리", ["받침 높이", "손끝 여유"])],
        "plan_out": "쥐기 계획", "pl_status": "규칙 기반 · 구현함",
        "seq": "순서 관리", "seq_sub": "25 Hz · 일이 생기면 넘어감",
        "stages": ["준비", "물체 보기", "계획", "손 모양 잡기", "다가가 쥐기", "시험 들기", "들기", "옮기기",
                   "내려놓기", "손 펴기", "물러나기"],
        "fail": "실패하면", "recover": "다시 시도", "safe": "안전 정지", "implemented": "구현함",
        "cmd": "지휘", "cmd_sub": "25 Hz · 어디로 움직일지",
        "cmd_blocks": [("학습한 쥐기 정책", ["다가가 쥐기만", "(GRIT 학생 정책)"], True, "계획 중"),
                       ("스크립트", ["손 모양 · 다가가기 · 들기", "옮기기 · 내려놓기 · 물러나기"], False, "구현함"),
                       ("원격조작 · 모방학습", ["같은 명령 형식"], True, "계획 중")],
        "cmd_out": "손가락·손목 목표",
        "reg": "힘 조절 · 감시", "reg_sub": "500 Hz · 얼마나 세게",
        "reg_blocks": [("힘 상한", ["모든 상태에서 항상 켜 둠"]),
                       ("손가락마다 상태", ["지켜보기 → 접촉 확인", "→ 힘 유지 → 풀기"]),
                       ("힘 유지", ["닫는 힘을 되먹임으로", "힘 사다리"]),
                       ("감시", ["한계 · 온도", "명령 끊김"])],
        "reg_out": "관절 목표 · 토크 · 상한",
        "hand": "손과 팔",
        "drv": ("손 구동 · 1 kHz", ["관절 임피던스(MIT 모드)"]),
        "hand_cap": ["우리 손", "Wuji Hand 2.2 형식 · 왼손 · 관절 20개"],
        "arm": ("팔", ["역기구학 + 관절 서보", "시뮬레이션: 손목 자세 서보"]),
        "e_scene": "장면", "e_plan": "계획", "e_stage": "단계", "e_tgt": "목표", "e_cmd": "명령",
        "feedback": "매 주기 되먹임: 관절 각도 · 모터 힘 · 온도 · 손목 힘 · 손가락 사건",
        "offline": "실행 전에 따로 하는 일",
        "D": "D. 평가 관문", "gates": ["G0 시뮬레이션 ✓", "G1 손 단독 시험대", "G2 팔과 함께, 물체 없이",
                                    "G3 튼튼한 물체", "G4 깨지기 쉬운 물체"],
        "A": "A. 정책 학습(시뮬레이션)", "A_blocks": [("교사 강화학습", ["특권 정보 사용"]), ("학생 정책", ["실물 신호만"])],
        "A_src": "착안: GRIT", "A_edge": "정책 파일",
        "C": "C. 원격조작 데이터", "C_blocks": [("시연 기록", ["힘 조절을 거쳐"]), ("모방학습 정책", ["다른 과업용"])],
        "C_src": "착안: Ruka-v2", "C_edge": "지휘자",
        "B": "B. 보정(시험대)", "B_blocks": [("힘 · 강성", ["로드셀, 관절 마찰"]), ("문턱 · 지연 · 열", ["접촉 문턱"])],
        "B_src": "착안: Fingers as Legs, 자가감지 손", "B_edge": "힘 모델 · 문턱",
        "lg_solid": "실행 중(로봇에서)", "lg_dash": "실행 전 · 계획된 입력", "lg_box": "계획 중, 아직 구현 안 함",
        "p_title": "시뮬레이션에서 실물 손까지 — 파이프라인",
        "p_sub": "학습 · 보정 · 데이터 · 실행 · 평가",
        "lane1": "학습(시뮬레이션)", "lane1_blocks": [("자산", ["손 모델(Wuji 2.2 형식)", "쥐는 방식 분류"]),
                                                  ("교사 강화학습", ["특권 정보 사용", "약 1억 5천만 걸음"]),
                                                  ("학생 증류", ["실물 손이 가진", "신호만 씀"]),
                                                  ("내보내기", ["ONNX + 일치 시험"])],
        "lane2": "보정(실물 손 · 팔 · 카메라)",
        "lane2_blocks": [("손 시험대", ["강성 · 마찰", "토크 상한 · 지연"]),
                         ("힘 보정", ["로드셀 → 힘 모델"]),
                         ("문턱과 열", ["접촉 문턱", "온도 한계"])],
        "lane3": "데이터(원격조작)", "lane3_blocks": [("원격조작", ["힘 조절을 거쳐"]),
                                                  ("시연 기록", ["과업당 약 100회"]),
                                                  ("모방학습 정책", ["다른 과업의", "지휘자"])],
        "rt": "실행(로봇)", "rt_chain": ["보기", "계획", "순서 관리", "지휘", "힘 조절", "구동"],
        "rt_log": "500 Hz 기록",
        "pe_policy": "정책 파일", "pe_model": "구동 모델 · 무작위화 범위", "pe_force": "힘 모델 · 문턱 · 한계",
        "pe_cmd": "지휘자", "pe_rec": "기록", "pe_thr": "문턱 다시 맞춤",
        "gates_t": "평가 관문 — 통과해야 다음 하드웨어를 붙인다",
        "gates2": [("G0", "시뮬레이션 회귀", True), ("G1", "손 단독 시험대", False), ("G2", "팔 + 손, 물체 없이", False),
                   ("G3", "튼튼한 물체", False), ("G4", "깨지기 쉬운 · 새 물체", False)],
        "ms_t": "이정표",
        "ms": [("M0", "설계 문서", True), ("M1", "시뮬레이션, 스크립트", True), ("M2", "학습 정책", False),
               ("M3", "손 구동 · 보정", False), ("M4", "팔 결합", False), ("M5", "정책 · 계획 · 복구", False),
               ("M6", "원격조작 · 모방학습", False)],
        "lg_done": "완료(이 저장소)", "lg_plan": "계획",
        "s_title": "한 번의 시도, 단계별로",
        "s_sub": "각 단계는 시계가 아니라 일이 일어나야 끝난다",
        "s_stages": [("1 준비", "점검 통과"), ("2 물체 보기", "물체가 보임"), ("3 계획", "쥘 방법이 정해짐"),
                     ("4 손 모양 잡기", "손이 물체 위에 옴"), ("5 다가가 쥐기", "쥐었음이 확인됨"),
                     ("6 시험 들기", "1 cm 들어 무게나 모습 확인"), ("7 들기", "10 cm 들고 접촉 유지"),
                     ("8 옮기기", "놓을 자리 위에 옴"), ("9 내려놓기", "받침에 닿음을 느낌"),
                     ("10 손 펴기", "모든 손가락을 폄"), ("11 물러나기", "제자리에 놓였는지 확인")],
        "s_recover": "다시 시도", "s_recover_t": ["들고 있을지 모르면 먼저 내려놓고", "손을 풀고 물러나 다시 본다",
                                                "다시 쥐기 1번, 다시 계획 2번"],
        "s_safe": "안전 정지", "s_safe_t": ["공중에서 손을 펴지 않는다;", "쥔 채 멈추고 사람을 부른다"],
        "s_fail": "실패하면", "s_next": "다음 시도",
        "s_bands": ["손목", "손가락"], "s_who": [("스크립트 · 팔 경로", MINT_S), ("학습 정책(계획)", "#9b87e8"),
                                               ("힘 조절", "#e8b94a"), ("움직이지 않음", "#dfe4ea")],
    },
}


def architecture(lang):
    t = L[lang]
    g = SVG(1600, 1010)
    g.text(800, 50, t["a_title"], size=33, weight=800)
    g.text(800, 84, t["a_sub"], size=19, weight=600, fill=INK2)
    Y, H = 112, 520
    xs, ws = [20, 284, 548, 812, 1076, 1356], [224, 224, 224, 224, 240, 224]
    # inputs
    x, w = xs[0], ws[0]
    g.panel(x, Y, w, H, t["inputs"], fill=GREY, stroke=GREY_S)
    hs, yy = [86, 100, 118, 90], Y + 58
    for (title, items), h in zip(t["in_blocks"], hs):
        g.block(x + 14, yy, w - 28, h, title, items)
        yy += h + 14
    # planner
    x, w = xs[1], ws[1]
    g.panel(x, Y, w, H, t["planner"], t["planner_sub"], fill=MINT, stroke=MINT_S)
    yy = Y + 74
    for title, items in t["pl_blocks"]:
        h = 66 + (len(items) - 1) * 16
        g.block(x + 14, yy, w - 28, h, title, items, fill=BLOCK_MINT, stroke=MINT_S)
        yy += h + 12
    g.tokens(x + 40, yy + 6, n=7, colors=TOK)
    g.text(x + w / 2, yy + 42, t["plan_out"], size=14, weight=600)
    g.text(x + w / 2, Y + H - 14, t["pl_status"], size=12, weight=500, fill="#8a929c", italic=True)
    # sequencer
    x, w = xs[2], ws[2]
    g.panel(x, Y, w, H, t["seq"], t["seq_sub"], fill=LAV, stroke=LAV_S)
    cy = Y + 72
    for k, s in enumerate(t["stages"]):
        g.chip(x + 14, cy, 140, 30, s, "#ffffff", LAV_S, size=12.8)
        if k < len(t["stages"]) - 1:
            g.add(f'<path d="M{x + 84} {cy + 30} L{x + 84} {cy + 36}" stroke="{LAV_S}" stroke-width="1.6"/>')
        cy += 36
    g.text(x + 192, Y + 230, t["fail"], size=11.5, weight=500, fill=INK2, italic=True)
    g.chip(x + 160, Y + 242, 62, 30, t["recover"], "#ffffff", LAV_S, size=12, dash=True)
    g.chip(x + 160, Y + 284, 62, 30, t["safe"], "#ffffff", "#d39a9a", size=12)
    g.text(x + w / 2, Y + H - 14, t["implemented"], size=12, weight=500, fill="#8a929c", italic=True)
    # commanders
    x, w = xs[3], ws[3]
    g.panel(x, Y, w, H, t["cmd"], t["cmd_sub"], fill=MINT, stroke=MINT_S)
    yy = Y + 74
    for title, items, dash, status in t["cmd_blocks"]:
        h = 96 if len(items) > 1 else 80
        g.block(x + 14, yy, w - 28, h, title, items, fill="#ffffff" if dash else BLOCK_MINT,
                stroke=INK2 if dash else MINT_S, dash=dash, status=status)
        yy += h + 14
    g.tokens(x + 40, Y + H - 82, n=7, colors=[TOK[0], TOK[1]])
    g.text(x + w / 2, Y + H - 46, t["cmd_out"], size=14, weight=600)
    # regulator
    x, w = xs[4], ws[4]
    g.panel(x, Y, w, H, t["reg"], t["reg_sub"], fill=LAV, stroke=LAV_S)
    yy = Y + 74
    for title, items in t["reg_blocks"]:
        h = 64 + (len(items) - 1) * 16
        g.block(x + 14, yy, w - 28, h, title, items, fill=BLOCK_LAV, stroke=LAV_S)
        yy += h + 12
    g.tokens(x + 46, yy + 4, n=7, colors=[TOK[1], TOK[2]])
    g.text(x + w / 2, yy + 40, t["reg_out"], size=14, weight=600)
    g.text(x + w / 2, Y + H - 14, t["implemented"], size=12, weight=500, fill="#8a929c", italic=True)
    # hand & arm
    x, w = xs[5], ws[5]
    g.panel(x, Y, w, H, t["hand"], fill="#ffffff", stroke=GREY_S)
    g.block(x + 14, Y + 56, w - 28, 74, t["drv"][0], t["drv"][1])
    g.image("closeup-egg.png", x + 14, Y + 142, w - 28, 186)
    g.lines(x + w / 2, Y + 348, [t["hand_cap"][0]], size=15, fill=INK, weight=650)
    g.lines(x + w / 2, Y + 368, [t["hand_cap"][1]], size=11.8, fill=INK2)
    g.block(x + 14, Y + 392, w - 28, 108, t["arm"][0], t["arm"][1])
    # runtime arrows between panels
    gap_mid = [(xs[i] + ws[i], xs[i + 1]) for i in range(5)]
    ys = [Y + 300, Y + 444, Y + 160, Y + 466, Y + 93]
    labels = [t["e_scene"], t["e_plan"], t["e_stage"], t["e_tgt"], t["e_cmd"]]
    for (x0, x1), yy, lab in zip(gap_mid, ys, labels):
        g.arrow([(x0 + 2, yy), (x1 - 2, yy)])
        g.text((x0 + x1) / 2, yy - 9, lab, size=11.5, weight=650, fill=INK2, halo=True)
    # feedback loop under the panels
    fy = Y + H + 22
    g.arrow([(xs[5] + ws[5] / 2, Y + H), (xs[5] + ws[5] / 2, fy), (xs[0] + ws[0] / 2, fy), (xs[0] + ws[0] / 2, Y + H + 2)])
    g.text(170, fy - 7, t["feedback"], size=12.5, weight=600, fill=INK2, anchor="start")
    # offline panel
    oy, oh = 680, 236
    g.rect(20, oy, 1560, oh, "#faf9f5", "#9aa3ad", rx=14, sw=1.6, dash=True)
    g.text(40, oy + 32, t["offline"], size=21, weight=700, anchor="start")
    secs = [(20, 500), (500, 880), (880, 1120), (1120, 1580)]
    for xa, xb in secs[1:]:
        g.add(f'<path d="M{xa} {oy + 46} L{xa} {oy + oh - 14}" stroke="#b5bcc4" stroke-width="1.3" stroke-dasharray="6 5"/>')
    # D gates
    g.text(40, oy + 66, t["D"], size=15.5, weight=700, anchor="start")
    gx, gy = 40, oy + 82
    for k, s in enumerate(t["gates"]):
        done = k == 0
        g.chip(gx, gy + k * 27, 230 if k else 200, 23, s, DONE if done else "#ffffff", DONE_S if done else GRID, size=12.2)
    # A training
    xa = 520
    g.text(xa, oy + 66, t["A"], size=15.5, weight=700, anchor="start")
    g.block(xa, oy + 86, 160, 74, *t["A_blocks"][0], fill="#ffffff", stroke=INK2, dash=True, tsize=14)
    g.block(xa + 196, oy + 86, 150, 74, *t["A_blocks"][1], fill="#ffffff", stroke=INK2, dash=True, tsize=14)
    g.arrow([(xa + 162, oy + 123), (xa + 194, oy + 123)], dash=True)
    g.text(xa, oy + 190, t["A_src"], size=12.5, weight=500, fill=INK2, anchor="start", italic=True)
    g.arrow([(842, oy), (842, Y + H + 4)], dash=True)
    g.text(848, oy - 7, t["A_edge"] + " (A)", size=11.5, weight=500, fill=INK2, anchor="start", italic=True)
    # C teleoperation
    xc = 900
    g.text(xc, oy + 66, t["C"], size=15.5, weight=700, anchor="start")
    g.block(xc, oy + 82, 200, 58, *t["C_blocks"][0], fill="#ffffff", stroke=INK2, dash=True, tsize=14)
    g.block(xc, oy + 148, 200, 58, *t["C_blocks"][1], fill="#ffffff", stroke=INK2, dash=True, tsize=14)
    g.text(xc, oy + oh - 10, t["C_src"], size=12.5, weight=500, fill=INK2, anchor="start", italic=True)
    g.arrow([(1006, oy), (1006, Y + H + 4)], dash=True)
    g.text(1012, oy - 7, t["C_edge"] + " (C)", size=11.5, weight=500, fill=INK2, anchor="start", italic=True)
    # B calibration
    xb = 1140
    g.text(xb, oy + 66, t["B"], size=15.5, weight=700, anchor="start")
    g.block(xb, oy + 86, 196, 74, *t["B_blocks"][0], fill="#ffffff", stroke=INK2, dash=True, tsize=14)
    g.block(xb + 226, oy + 86, 196, 74, *t["B_blocks"][1], fill="#ffffff", stroke=INK2, dash=True, tsize=14)
    g.text(xb, oy + 190, t["B_src"], size=12.5, weight=500, fill=INK2, anchor="start", italic=True)
    g.arrow([(1196, oy), (1196, Y + H + 4)], dash=True)
    g.text(1202, oy - 7, t["B_edge"] + " (B)", size=11.5, weight=500, fill=INK2, anchor="start", italic=True)
    g.legend(800, 936, [("solid", t["lg_solid"]), ("dash", t["lg_dash"]), ("dashbox", t["lg_box"])], w=780)
    return g.svg()


def pipeline(lang):
    t = L[lang]
    g = SVG(1600, 1000)
    g.text(800, 50, t["p_title"], size=33, weight=800)
    g.text(800, 84, t["p_sub"], size=19, weight=600, fill=INK2)
    lanes = [(112, 170, t["lane1"], t["lane1_blocks"], MINT, MINT_S, BLOCK_MINT),
             (300, 150, t["lane2"], t["lane2_blocks"], LAV, LAV_S, BLOCK_LAV),
             (470, 150, t["lane3"], t["lane3_blocks"], MINT, MINT_S, BLOCK_MINT)]
    X0, X1 = 20, 1180
    for y, h, title, blocks, fill, stroke, bfill in lanes:
        g.rect(X0, y, X1 - X0, h, fill, stroke, rx=14, sw=1.6)
        g.text(X0 + 22, y + 30, title, size=19, weight=700, anchor="start")
        n = len(blocks)
        bw = 230 if n == 4 else 260
        gap = (X1 - X0 - 40 - n * bw) / (n - 1)
        for k, (bt, items) in enumerate(blocks):
            bx = X0 + 20 + k * (bw + gap)
            g.block(bx, y + 46, bw, h - 62, bt, items, fill=bfill, stroke=stroke)
            if k < n - 1:
                g.arrow([(bx + bw + 3, y + 46 + (h - 62) / 2), (bx + bw + gap - 3, y + 46 + (h - 62) / 2)])
    # runtime panel
    rx, ry, rw, rh = 1220, 112, 360, 508
    g.panel(rx, ry, rw, rh, t["rt"], fill="#ffffff", stroke=GREY_S)
    cy = ry + 58
    for k, s in enumerate(t["rt_chain"]):
        g.chip(rx + 70, cy, 220, 40, s, BLOCK_LAV if k in (4,) else "#ffffff", LAV_S if k == 4 else GRID, size=15)
        if k < len(t["rt_chain"]) - 1:
            g.arrow([(rx + 180, cy + 41), (rx + 180, cy + 57)], sw=1.8)
        cy += 58
    g.tokens(rx + 108, cy + 4, n=7, colors=TOK)
    g.text(rx + 180, cy + 40, t["rt_log"], size=13, weight=600, fill=INK2)
    # flows into the runtime
    g.arrow([(1160, 197), (1218, 197)])
    g.text(1189, 189, t["pe_policy"], size=11, weight=650, fill=INK2, halo=True)
    g.arrow([(1160, 375), (1218, 375)])
    g.text(1189, 367, t["pe_force"].split(" · ")[0], size=11, weight=650, fill=INK2, halo=True)
    g.arrow([(1160, 545), (1218, 545)])
    g.text(1189, 537, t["pe_cmd"], size=11, weight=650, fill=INK2, halo=True)
    # calibration feeds learning
    g.arrow([(600, 300), (600, 284)])
    g.text(612, 296, t["pe_model"], size=11.5, weight=600, fill=INK2, anchor="start")
    # recordings back to data and calibration
    g.arrow([(rx + rw / 2, ry + rh), (rx + rw / 2, 650), (900, 650), (900, 622)])
    g.text(1060, 642, t["pe_rec"], size=11.5, weight=600, fill=INK2)
    # gates
    gy = 680
    g.text(20, gy + 18, t["gates_t"], size=17, weight=700, anchor="start")
    gx = 20
    for k, (code, s, done) in enumerate(t["gates2"]):
        w = 290
        g.chip(gx, gy + 34, w, 44, f"{code}  {s}" + ("  ✓" if done else ""), DONE if done else "#ffffff",
               DONE_S if done else GRID, size=14)
        if k < 4:
            g.arrow([(gx + w + 2, gy + 56), (gx + w + 20, gy + 56)], sw=1.8)
        gx += w + 22
    # milestones
    my = 800
    g.text(20, my + 18, t["ms_t"], size=17, weight=700, anchor="start")
    mx = 20
    for k, (code, s, done) in enumerate(t["ms"]):
        w = 208
        g.rect(mx, my + 34, w, 62, DONE if done else "#ffffff", DONE_S if done else GRID, rx=9, sw=1.2,
               dash=not done)
        g.text(mx + w / 2, my + 58, code + ("  ✓" if done else ""), size=15, weight=700)
        g.text(mx + w / 2, my + 81, s, size=12.5, weight=500, fill=INK2)
        mx += w + 17
    g.legend(1000, 930, [("donebox", t["lg_done"]), ("dashbox", t["lg_plan"])], w=580)
    return g.svg()


def stages(lang):
    t = L[lang]
    g = SVG(1600, 640)
    g.text(800, 46, t["s_title"], size=30, weight=800)
    g.text(800, 78, t["s_sub"], size=18, weight=600, fill=INK2)
    st = t["s_stages"]
    w, h = 220, 92
    w = 212
    top = [(66 + k * 254, 110) for k in range(6)]
    bot = [(66 + (5 - k) * 254, 330) for k in range(5)]
    pos = top + bot[:5]
    # who moves what, per stage (wrist, fingers)
    who = [("idle", "idle"), ("idle", "idle"), ("idle", "idle"), ("script", "script"), ("policy", "policy+reg"),
           ("script", "reg"), ("script", "reg"), ("script", "reg"), ("script", "reg"), ("idle", "script+reg"),
           ("script", "script")]
    col = {"idle": "#dfe4ea", "script": MINT_S, "policy": "#9b87e8", "reg": "#e8b94a"}
    for k, ((x, y), (name, ex)) in enumerate(zip(pos, st)):
        g.rect(x, y, w, h, LAV if k in (4, 5) else "#ffffff", LAV_S if k in (4, 5) else GRID, rx=10, sw=1.3)
        g.text(x + w / 2, y + 32, name, size=16, weight=700)
        g.text(x + w / 2, y + 58, ex, size=12.2, weight=500, fill=INK2)
        for j, part in enumerate(who[k]):
            segs = part.split("+")
            sw_ = w / len(segs)
            for i, sname in enumerate(segs):
                g.rect(x + i * sw_, y + h + 6 + j * 13, sw_ - (2 if i < len(segs) - 1 else 0), 9, col[sname], col[sname], rx=2, sw=0)
    g.text(58, 110 + 92 + 14, t["s_bands"][0], size=10.5, weight=600, fill=INK2, anchor="end")
    g.text(58, 110 + 92 + 27, t["s_bands"][1], size=10.5, weight=600, fill=INK2, anchor="end")
    for k in range(5):
        x0, y0 = top[k]
        g.arrow([(x0 + w + 3, y0 + h / 2), (top[k + 1][0] - 3, y0 + h / 2)])
    g.arrow([(top[5][0] + w / 2, 110 + h + 34), (top[5][0] + w / 2, 328)])
    for k in range(4):
        x0, y0 = bot[k]
        g.arrow([(x0 - 3, y0 + h / 2), (bot[k + 1][0] + w + 3, y0 + h / 2)])
    # next attempt back to the start
    xr, yr = bot[4][0], 330
    x1c = top[0][0] + w / 2
    g.arrow([(xr - 3, yr + h / 2), (x1c, yr + h / 2), (x1c, 110 + h + 36)], dash=True)
    g.text(x1c + 8, 290, t["s_next"], size=12, weight=600, fill=INK2, anchor="start", italic=True)
    # recover and safe stop
    g.rect(300, 482, 470, 118, "#ffffff", INK2, rx=10, sw=1.3, dash=True)
    g.text(320, 510, t["s_recover"], size=17, weight=700, anchor="start")
    g.lines(320, 535, t["s_recover_t"], size=13, anchor="start")
    g.rect(800, 482, 380, 118, "#fff6f6", "#d39a9a", rx=10, sw=1.3)
    g.text(820, 510, t["s_safe"], size=17, weight=700, anchor="start")
    g.lines(820, 535, t["s_safe_t"], size=13, anchor="start")
    g.text(290, 474, t["s_fail"], size=12, weight=600, fill=INK2, anchor="end", italic=True)
    # legend of the bands
    lx = 1220
    for k, (label, c) in enumerate(t["s_who"]):
        g.rect(lx, 486 + k * 26, 26, 11, c, c, rx=2, sw=0)
        g.text(lx + 36, 496 + k * 26, label, size=12.5, weight=500, anchor="start")
    g.text(lx, 476, t["s_bands"][0] + " / " + t["s_bands"][1], size=12, weight=700, anchor="start")
    return g.svg()


def html(svg, lang):
    font = "'Malgun Gothic','맑은 고딕',sans-serif" if lang == "ko" else "'Segoe UI','Malgun Gothic',Arial,sans-serif"
    return ('<!doctype html><html><head><meta charset="utf-8"><meta name="color-scheme" content="light">'
            f'<style>html,body{{margin:0;padding:0;background:#fff}}svg{{display:block}}text{{font-family:{font}}}</style>'
            f'</head><body>{svg}</body></html>')


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("architecture", architecture), ("pipeline", pipeline), ("stages", stages)):
        for lang in ("en", "ko"):
            s = fn(lang)
            (out / f"{name}_{lang}.svg").write_text(s, encoding="utf-8")
            (out / f"{name}_{lang}.html").write_text(html(s, lang), encoding="utf-8")
            print(name, lang, len(s))
