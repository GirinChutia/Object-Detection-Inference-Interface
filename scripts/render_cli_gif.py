"""Render assets/cli-demo.gif showing install, interactive `odii setup`, and CLI usage.

    .venv/bin/python scripts/render_cli_gif.py
    .venv/bin/python scripts/render_cli_gif.py --save-keyframes /path/to/dir

Captures the real `rich` panel and status table output from `odii._setup` so borders and
column spacing match the CLI, renders frames with Menlo via Pillow in the ODII Banknote
dark palette, and encodes a looping GIF with 2-pass ffmpeg palette generation.
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "assets" / "cli-demo.gif"
FONT_PATH = "/System/Library/Fonts/Menlo.ttc"

# Canvas and typography
WIDTH = 960
HEIGHT = 540
FPS = 12
TITLEBAR_H = 38
PAD_X = 28
PAD_Y = 18
FONT_SIZE = 14
LINE_H = 21
MAX_COLS = 96
RADIUS = 12

# ODII Banknote dark palette (matches assets/hero.svg and assets/how-it-works.svg)
BG_OUTER = (10, 29, 23)
BG_TERM = (15, 42, 34)
BG_BAR = (20, 51, 42)
BG_HIGHLIGHT = (23, 60, 49)
BG_PILL = (26, 61, 50)
BORDER = (42, 80, 68)
BORDER_PILL = (53, 98, 84)

FG_TEXT = (236, 246, 240)
FG_DIM = (138, 176, 157)
FG_MINT = (126, 224, 173)
FG_CYAN = (124, 196, 234)
FG_AMBER = (240, 201, 110)
FG_CORAL = (242, 139, 130)
DOT_COLORS = ((242, 139, 130), (240, 201, 110), (126, 224, 173))

SGR_RE = re.compile(r"\x1b\[([0-9;]*)m")
BOX_CHARS = frozenset("─━│┃╭╮╰╯┏┳┓┡╇┩└┴┘")
ANSI_COLOR_MAP = {
    31: FG_CORAL,
    91: FG_CORAL,
    32: FG_MINT,
    92: FG_MINT,
    33: FG_AMBER,
    93: FG_AMBER,
    36: FG_CYAN,
    96: FG_CYAN,
    37: FG_TEXT,
    97: FG_TEXT,
    90: FG_DIM,
}


@dataclass(frozen=True)
class Span:
    text: str
    color: tuple[int, int, int] = FG_TEXT
    bold: bool = False


@dataclass(frozen=True)
class Line:
    spans: tuple[Span, ...]
    bg: tuple[int, int, int] | None = None


def plain(text: str, color: tuple[int, int, int] = FG_TEXT, bold: bool = False) -> Line:
    return Line((Span(text, color, bold),))


def blank() -> Line:
    return Line((Span(""),))


def prompt_line(cmd_text: str, *, cursor: bool = False) -> Line:
    spans = [Span("$ ", FG_MINT, bold=True), Span(cmd_text, FG_TEXT)]
    if cursor:
        spans.append(Span("_", FG_MINT, bold=True))
    return Line(tuple(spans))


def parse_ansi_lines(raw: str) -> list[Line]:
    """Convert ANSI SGR-colored text (as emitted by Rich) into drawable Line spans."""
    lines: list[Line] = []
    for raw_line in raw.splitlines():
        spans: list[Span] = []
        color = FG_TEXT
        bold = False
        dim = False
        pos = 0
        for m in SGR_RE.finditer(raw_line):
            if m.start() > pos:
                chunk = raw_line[pos : m.start()]
                draw_color = FG_DIM if dim and color == FG_TEXT else color
                spans.append(Span(chunk, draw_color, bold))
            pos = m.end()
            codes_str = m.group(1)
            codes = [int(c) for c in codes_str.split(";") if c] if codes_str else [0]
            i = 0
            while i < len(codes):
                code = codes[i]
                if code == 0:
                    color, bold, dim = FG_TEXT, False, False
                elif code == 1:
                    bold = True
                elif code == 2:
                    dim = True
                elif code == 22:
                    bold, dim = False, False
                elif code == 39:
                    color = FG_TEXT
                elif code in ANSI_COLOR_MAP:
                    color = ANSI_COLOR_MAP[code]
                elif code == 38 and i + 2 < len(codes) and codes[i + 1] == 5:
                    idx = codes[i + 2]
                    if idx in (1, 9, 160, 196, 203):
                        color = FG_CORAL
                    elif idx in (2, 10, 34, 42, 46):
                        color = FG_MINT
                    elif idx in (3, 11, 178, 220):
                        color = FG_AMBER
                    elif idx in (6, 14, 37, 45, 51, 80, 81):
                        color = FG_CYAN
                    elif idx in (8, 240, 242, 244, 245):
                        color = FG_DIM
                    else:
                        color = FG_TEXT
                    i += 2
                elif code == 38 and i + 4 < len(codes) and codes[i + 1] == 2:
                    color = (codes[i + 2], codes[i + 3], codes[i + 4])
                    i += 4
                i += 1
        if pos < len(raw_line):
            draw_color = FG_DIM if dim and color == FG_TEXT else color
            spans.append(Span(raw_line[pos:], draw_color, bold))
        lines.append(Line(tuple(spans) if spans else (Span(""),)))
    return lines


def capture_rich_header() -> list[Line]:
    """Capture the real `rich` header panel from `odii._setup._render_interactive_header`."""
    from rich.console import Console

    from odii import _setup

    buf = io.StringIO()
    orig = _setup._make_console
    _setup._make_console = lambda stdout: Console(
        file=buf, width=104, height=40, force_terminal=True, color_system="standard"
    )
    try:
        _setup._render_interactive_header(buf)
    finally:
        _setup._make_console = orig
    return parse_ansi_lines(buf.getvalue())


def capture_rich_table(rows: list[tuple[object, str]]) -> list[Line]:
    """Capture the real `rich` status table from `odii._setup._render_status_table`."""
    from rich.console import Console

    from odii import _setup

    buf = io.StringIO()
    orig = _setup._make_console
    _setup._make_console = lambda stdout: Console(
        file=buf, width=104, height=40, force_terminal=True, color_system="standard"
    )
    try:
        _setup._render_status_table(rows, buf)
    finally:
        _setup._make_console = orig
    return parse_ansi_lines(buf.getvalue())


def wrap_plain_line(text: str, prefix: str = "", color: tuple[int, int, int] = FG_TEXT) -> list[Line]:
    wrapped = textwrap.wrap(
        text,
        width=MAX_COLS - len(prefix),
        break_long_words=True,
        break_on_hyphens=False,
    )
    return [plain(f"{prefix}{part}", color) for part in wrapped]


def checkbox_lines(
    choices: list[tuple[str, str, str]],
    active_idx: int,
    checked: set[str],
    *,
    show_hint: bool = True,
) -> list[Line]:
    out = [
        Line(
            (
                Span("? ", FG_CYAN, bold=True),
                Span(
                    "Select optional groups to install (Space to toggle, Enter to confirm):",
                    FG_TEXT,
                    bold=True,
                ),
            )
        )
    ]
    for idx, (extra, label, status) in enumerate(choices):
        is_active = idx == active_idx
        is_checked = extra in checked
        pointer = "❯ " if is_active else "  "
        marker = "● " if is_checked else "○ "
        text_color = FG_TEXT if (is_active or is_checked) else FG_DIM
        status_color = FG_MINT if status == "installed" else FG_CORAL
        spans = (
            Span(pointer, FG_CYAN, bold=True),
            Span(marker, FG_MINT if is_checked else FG_DIM, bold=is_checked),
            Span(f"{extra:<11} ", FG_CYAN if is_active else text_color, bold=is_active),
            Span(f"{label} ", text_color),
            Span(f"[{status}]", status_color),
        )
        out.append(Line(spans, bg=BG_HIGHLIGHT if is_active else None))
    if show_hint:
        out.append(blank())
        out.append(plain("  Use ↑/↓ to move, Space to toggle, Enter with none selected to skip", FG_DIM))
    return out


class TerminalRenderer:
    def __init__(self) -> None:
        self.font_reg = ImageFont.truetype(FONT_PATH, FONT_SIZE, index=0)
        self.font_bold = ImageFont.truetype(FONT_PATH, FONT_SIZE, index=1)
        self.font_ui = ImageFont.truetype(FONT_PATH, 12, index=0)
        self.font_ui_bold = ImageFont.truetype(FONT_PATH, 12, index=1)
        self.cell_w = self.font_reg.getlength("M")

    def _draw_box_char(
        self,
        draw: ImageDraw.ImageDraw,
        ch: str,
        x: float,
        y: float,
        color: tuple[int, int, int],
    ) -> None:
        x0 = round(x)
        x1 = round(x + self.cell_w)
        xm = round(x + self.cell_w / 2)
        y0 = round(y)
        y1 = round(y + LINE_H)
        ym = round(y + LINE_H / 2)
        thin = 1
        heavy = 2
        if ch == "─":
            draw.line((x0, ym, x1, ym), fill=color, width=thin)
        elif ch == "━":
            draw.line((x0, ym, x1, ym), fill=color, width=heavy)
        elif ch == "│":
            draw.line((xm, y0, xm, y1), fill=color, width=thin)
        elif ch == "┃":
            draw.line((xm, y0, xm, y1), fill=color, width=heavy)
        elif ch == "╭":
            draw.line((xm, ym, x1, ym), fill=color, width=thin)
            draw.line((xm, ym, xm, y1), fill=color, width=thin)
        elif ch == "╮":
            draw.line((x0, ym, xm, ym), fill=color, width=thin)
            draw.line((xm, ym, xm, y1), fill=color, width=thin)
        elif ch == "╰":
            draw.line((xm, ym, x1, ym), fill=color, width=thin)
            draw.line((xm, y0, xm, ym), fill=color, width=thin)
        elif ch == "╯":
            draw.line((x0, ym, xm, ym), fill=color, width=thin)
            draw.line((xm, y0, xm, ym), fill=color, width=thin)
        elif ch == "┏":
            draw.line((xm, ym, x1, ym), fill=color, width=heavy)
            draw.line((xm, ym, xm, y1), fill=color, width=heavy)
        elif ch == "┳":
            draw.line((x0, ym, x1, ym), fill=color, width=heavy)
            draw.line((xm, ym, xm, y1), fill=color, width=heavy)
        elif ch == "┓":
            draw.line((x0, ym, xm, ym), fill=color, width=heavy)
            draw.line((xm, ym, xm, y1), fill=color, width=heavy)
        elif ch == "┡":
            draw.line((xm, ym, x1, ym), fill=color, width=heavy)
            draw.line((xm, y0, xm, ym), fill=color, width=heavy)
            draw.line((xm, ym, xm, y1), fill=color, width=thin)
        elif ch == "╇":
            draw.line((x0, ym, x1, ym), fill=color, width=heavy)
            draw.line((xm, y0, xm, ym), fill=color, width=heavy)
            draw.line((xm, ym, xm, y1), fill=color, width=thin)
        elif ch == "┩":
            draw.line((x0, ym, xm, ym), fill=color, width=heavy)
            draw.line((xm, y0, xm, ym), fill=color, width=heavy)
            draw.line((xm, ym, xm, y1), fill=color, width=thin)
        elif ch == "└":
            draw.line((xm, ym, x1, ym), fill=color, width=thin)
            draw.line((xm, y0, xm, ym), fill=color, width=thin)
        elif ch == "┴":
            draw.line((x0, ym, x1, ym), fill=color, width=thin)
            draw.line((xm, y0, xm, ym), fill=color, width=thin)
        elif ch == "┘":
            draw.line((x0, ym, xm, ym), fill=color, width=thin)
            draw.line((xm, y0, xm, ym), fill=color, width=thin)

    def render(self, lines: list[Line], badge: str) -> Image.Image:
        img = Image.new("RGB", (WIDTH, HEIGHT), BG_OUTER)
        draw = ImageDraw.Draw(img)

        # Rounded terminal window
        draw.rounded_rectangle(
            (0, 0, WIDTH - 1, HEIGHT - 1),
            radius=RADIUS,
            fill=BG_TERM,
            outline=BORDER,
            width=1,
        )

        # Titlebar
        draw.rounded_rectangle(
            (1, 1, WIDTH - 2, TITLEBAR_H),
            radius=RADIUS - 1,
            fill=BG_BAR,
        )
        draw.rectangle((1, TITLEBAR_H - RADIUS, WIDTH - 2, TITLEBAR_H), fill=BG_BAR)
        draw.line((1, TITLEBAR_H, WIDTH - 2, TITLEBAR_H), fill=BORDER, width=1)

        # Window dots
        dot_y = TITLEBAR_H // 2
        for i, col in enumerate(DOT_COLORS):
            cx = 20 + i * 18
            draw.ellipse((cx - 5, dot_y - 5, cx + 5, dot_y + 5), fill=col)

        # Centered title (no em dash)
        title = "odii (zsh)"
        title_w = self.font_ui_bold.getlength(title)
        draw.text(
            ((WIDTH - title_w) / 2, dot_y),
            title,
            fill=FG_DIM,
            font=self.font_ui_bold,
            anchor="lm",
        )

        # Scene badge pill on the right
        pill_text_w = self.font_ui_bold.getlength(badge)
        pill_w = pill_text_w + 20
        pill_x2 = WIDTH - 16
        pill_x1 = pill_x2 - pill_w
        draw.rounded_rectangle(
            (pill_x1, dot_y - 11, pill_x2, dot_y + 11),
            radius=11,
            fill=BG_PILL,
            outline=BORDER_PILL,
            width=1,
        )
        draw.text(
            ((pill_x1 + pill_x2) / 2, dot_y),
            badge,
            fill=FG_MINT,
            font=self.font_ui_bold,
            anchor="mm",
        )

        # Body lines
        y = TITLEBAR_H + PAD_Y
        max_rows = (HEIGHT - TITLEBAR_H - PAD_Y * 2) // LINE_H
        for line in lines[:max_rows]:
            if line.bg is not None:
                draw.rounded_rectangle(
                    (PAD_X - 8, y - 1, WIDTH - PAD_X + 8, y + LINE_H - 2),
                    radius=4,
                    fill=line.bg,
                )
            x = float(PAD_X)
            for span in line.spans:
                if not span.text:
                    continue
                font = self.font_bold if span.bold else self.font_reg
                if any(ch in BOX_CHARS for ch in span.text):
                    # Draw box glyphs seamlessly on the cell grid; keep text glyphs normal.
                    buf: list[str] = []
                    buf_x = x
                    for ch in span.text:
                        if ch in BOX_CHARS:
                            if buf:
                                chunk = "".join(buf)
                                draw.text((buf_x, y + 2), chunk, fill=span.color, font=font)
                                buf = []
                            self._draw_box_char(draw, ch, x, y, span.color)
                            x += self.cell_w
                            buf_x = x
                        else:
                            buf.append(ch)
                            x += font.getlength(ch)
                    if buf:
                        draw.text((buf_x, y + 2), "".join(buf), fill=span.color, font=font)
                else:
                    draw.text((x, y + 2), span.text, fill=span.color, font=font)
                    x += font.getlength(span.text)
            y += LINE_H

        return img


def build_storyboard() -> tuple[list[tuple[list[Line], str, int]], dict[str, int]]:
    """Build (lines, badge, frame_count) segments and named keyframe indices."""
    from odii._setup import CHOICES

    header_panel = capture_rich_header()
    installed_three = [(c, "installed") for c in CHOICES if c.extra in ("onnx", "detr", "export")]
    post_install_table = capture_rich_table(installed_three)
    check_rows = [
        (c, "installed" if c.extra in ("onnx", "torch", "detr", "export") else "not installed")
        for c in CHOICES
    ]
    check_table = capture_rich_table(check_rows)
    choice_items = [(c.extra, c.label, "not installed") for c in CHOICES]

    segments: list[tuple[list[Line], str, int]] = []
    keyframes: dict[str, int] = {}

    def add(lines: list[Line], badge: str, duration_s: float, *, keyframe: str | None = None) -> None:
        count = max(1, round(duration_s * FPS))
        if keyframe is not None:
            keyframes[keyframe] = sum(c for _, _, c in segments)
        segments.append((lines, badge, count))

    def type_cmd(
        prefix_lines: list[Line],
        cmd: str,
        badge: str,
        *,
        step: int = 3,
        char_s: float = 0.045,
        hold_s: float = 0.25,
    ) -> None:
        for i in range(step, len(cmd) + 1, step):
            add([*prefix_lines, prompt_line(cmd[:i], cursor=True)], badge, char_s)
        if len(cmd) % step != 0:
            add([*prefix_lines, prompt_line(cmd, cursor=True)], badge, char_s)
        add([*prefix_lines, prompt_line(cmd)], badge, hold_s)

    # ── Scene 1: Install ──────────────────────────────────────────────────────────
    s1_badge = "1/3 Install"
    install_cmd = (
        'pip install "pyodii @ git+https://github.com/GirinChutia/'
        'Object-Detection-Inference-Interface.git"'
    )
    add([prompt_line("", cursor=True)], s1_badge, 0.35)
    type_cmd([], install_cmd, s1_badge, step=5, char_s=0.04, hold_s=0.25)

    s1_lines = [prompt_line(install_cmd)]
    install_output = [
        plain("Collecting pyodii @ git+https://github.com/GirinChutia/", FG_DIM),
        plain("  Object-Detection-Inference-Interface.git", FG_DIM),
        plain("  Installing build dependencies ... done", FG_DIM),
        plain("  Building wheel for pyodii (pyproject.toml) ... done", FG_DIM),
        blank(),
        Line(
            (
                Span("✓ ", FG_MINT, bold=True),
                Span(
                    "Successfully installed pyodii-0.2.0 numpy opencv-python pillow "
                    "pyyaml rich questionary",
                    FG_MINT,
                ),
            )
        ),
        blank(),
        plain("  Base install stays lightweight (no PyTorch or ONNX Runtime yet).", FG_DIM),
    ]
    for out_line in install_output:
        s1_lines = [*s1_lines, out_line]
        dur = 0.28 if out_line != install_output[-1] else 1.8
        kf = "01_install" if out_line == install_output[-1] else None
        add(s1_lines, s1_badge, dur, keyframe=kf)

    # ── Scene 2: Interactive setup ────────────────────────────────────────────────
    s2_badge = "2/3 Interactive setup"
    type_cmd([], "odii setup", s2_badge, step=2, char_s=0.055, hold_s=0.25)
    s2_top = [prompt_line("odii setup"), *header_panel, blank()]

    checked: set[str] = set()
    add([*s2_top, *checkbox_lines(choice_items, 0, set(checked))], s2_badge, 0.55)
    checked.add("onnx")
    add([*s2_top, *checkbox_lines(choice_items, 0, set(checked))], s2_badge, 0.45)
    add([*s2_top, *checkbox_lines(choice_items, 1, set(checked))], s2_badge, 0.22)
    add([*s2_top, *checkbox_lines(choice_items, 2, set(checked))], s2_badge, 0.30)
    checked.add("detr")
    add(
        [*s2_top, *checkbox_lines(choice_items, 2, set(checked))],
        s2_badge,
        0.55,
        keyframe="02_setup_checkboxes",
    )
    add([*s2_top, *checkbox_lines(choice_items, 3, set(checked))], s2_badge, 0.28)
    checked.add("export")
    add([*s2_top, *checkbox_lines(choice_items, 3, set(checked))], s2_badge, 0.65)

    # Collapsed selection + confirm + pip output + post-install Rich table
    s2_summary = [
        *s2_top,
        Line(
            (
                Span("? ", FG_CYAN, bold=True),
                Span("Select optional groups to install: ", FG_TEXT, bold=True),
                Span("onnx, detr, export", FG_MINT, bold=True),
            )
        ),
        blank(),
        plain("Will run:", FG_TEXT, bold=True),
        *wrap_plain_line(
            ".venv/bin/python -m pip install 'onnx>=1.15' 'onnxruntime>=1.16' "
            "'torch>=2.6' 'torchvision>=0.16' 'transformers<6,>=5.20'",
            prefix="  ",
            color=FG_CYAN,
        ),
        blank(),
    ]
    add(
        [
            *s2_summary,
            Line(
                (
                    Span("? ", FG_CYAN, bold=True),
                    Span("Run this command now? ", FG_TEXT, bold=True),
                    Span("(Y/n)", FG_DIM),
                )
            ),
        ],
        s2_badge,
        0.7,
    )
    s2_running = [
        *s2_summary,
        Line(
            (
                Span("? ", FG_CYAN, bold=True),
                Span("Run this command now? ", FG_TEXT, bold=True),
                Span("Yes", FG_MINT, bold=True),
            )
        ),
        plain("Successfully installed onnx onnxruntime torch torchvision transformers", FG_MINT),
        blank(),
    ]
    add(s2_running, s2_badge, 0.75)
    add(
        [*s2_running, *post_install_table],
        s2_badge,
        2.0,
        keyframe="03_setup_installed",
    )

    # ── Scene 3: CLI usage ────────────────────────────────────────────────────────
    s3_badge = "3/3 CLI usage"
    predict_cmd = "odii predict yolox-s photo.jpg --weights weights/yolox_s.pth --save out.jpg"
    type_cmd([], predict_cmd, s3_badge, step=5, char_s=0.04, hold_s=0.25)

    s3_lines = [
        prompt_line(predict_cmd),
        Line((Span("person           ", FG_TEXT), Span("0.910", FG_AMBER), Span("  134 31 416 604", FG_DIM))),
        Line((Span("car              ", FG_TEXT), Span("0.720", FG_AMBER), Span("  55 45 896 612", FG_DIM))),
        Line((Span("dog              ", FG_TEXT), Span("0.581", FG_AMBER), Span("  109 147 244 353", FG_DIM))),
        plain("3 detections", FG_DIM),
        blank(),
    ]
    add(s3_lines, s3_badge, 0.9)

    export_cmd = (
        "odii export yolox-s --weights weights/yolox_s.pth --out bundle/ --verify-image photo.jpg"
    )
    type_cmd(s3_lines, export_cmd, s3_badge, step=6, char_s=0.038, hold_s=0.25)
    s3_lines = [
        *s3_lines,
        prompt_line(export_cmd),
        plain("bundle", FG_MINT, bold=True),
        blank(),
    ]
    add(s3_lines, s3_badge, 0.7)

    type_cmd(s3_lines, "odii setup --check", s3_badge, step=3, char_s=0.045, hold_s=0.25)
    s3_final = [*s3_lines, prompt_line("odii setup --check"), *check_table]
    add(s3_final, s3_badge, 2.8, keyframe="04_cli_usage")

    return segments, keyframes


def encode_gif(frames_dir: Path, out_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required on PATH to encode assets/cli-demo.gif")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    palette = frames_dir / "palette.png"
    pattern = str(frames_dir / "frame_%05d.png")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            pattern,
            "-vf",
            "palettegen=max_colors=128:stats_mode=diff",
            str(palette),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            pattern,
            "-i",
            str(palette),
            "-lavfi",
            "paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
            "-loop",
            "0",
            str(out_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render ODII CLI demo GIF.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--save-keyframes", type=Path, default=None)
    args = parser.parse_args()

    renderer = TerminalRenderer()
    segments, keyframes = build_storyboard()
    if args.save_keyframes is not None:
        args.save_keyframes.mkdir(parents=True, exist_ok=True)

    kf_by_idx = {idx: name for name, idx in keyframes.items()}
    with tempfile.TemporaryDirectory(prefix="odii_cli_gif_") as tmp:
        frames_dir = Path(tmp)
        frame_idx = 0
        for lines, badge, count in segments:
            img = renderer.render(lines, badge)
            if frame_idx in kf_by_idx and args.save_keyframes is not None:
                img.save(args.save_keyframes / f"{kf_by_idx[frame_idx]}.png")
            for _ in range(count):
                img.save(frames_dir / f"frame_{frame_idx:05d}.png")
                frame_idx += 1
        encode_gif(frames_dir, args.out)

    size_kb = args.out.stat().st_size / 1024
    duration_s = frame_idx / FPS
    print(f"Wrote {args.out} ({frame_idx} frames, {duration_s:.1f}s, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
