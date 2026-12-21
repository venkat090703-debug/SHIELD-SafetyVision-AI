"""S.H.I.E.L.D. Sentinel visual system: fonts, page colours, backgrounds.

Every page has its own accent pair and a line-art "diagram" drawn behind
the content (radar, camera grid, viewfinder, ...). Everything is plain CSS
plus inline SVG data-URIs, so it works offline apart from the web fonts
(which fall back to system fonts).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

APP_NAME = "S.H.I.E.L.D. Sentinel"
APP_SHORT = "S.H.I.E.L.D."
APP_EXPANSION = "Safety Hazard Identification & Equipment Live Detection"
APP_TAGLINE = "AI eyes on every site. Every helmet, vest and zone, scanned."

FONT_HEAD = "'Orbitron', 'Segoe UI', sans-serif"
FONT_BODY = "'Exo 2', 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', Consolas, monospace"


@dataclass(frozen=True)
class PageTheme:
    """Colours and background art of one page."""

    key: str
    code: str          # "MODULE 01"
    tag: str           # short HUD tag
    accent: str
    accent2: str
    bg_from: str
    bg_to: str


THEMES: dict[str, PageTheme] = {t.key: t for t in (
    PageTheme("home", "COMMAND", "HQ", "#ffd000", "#ff9100",
              "#fff36b", "#ff9f00"),
    PageTheme("live", "MODULE 01", "LIVE OPS", "#ff2e63", "#ff9a3c",
              "#1a0610", "#060407"),
    PageTheme("wall", "MODULE 02", "MULTI-CAM", "#00e5ff", "#2979ff",
              "#021a22", "#03060b"),
    PageTheme("image", "MODULE 03", "SCAN", "#b37bff", "#ff6bd6",
              "#150a24", "#06040a"),
    PageTheme("violations", "MODULE 04", "AUDIT", "#ff7a1a", "#ffd000",
              "#1f0f03", "#070504"),
    PageTheme("analytics", "MODULE 05", "INTEL", "#00f5a0", "#00d9f5",
              "#03190f", "#030806"),
    PageTheme("cameras", "MODULE 06", "GRID CONFIG", "#3d8bff", "#7cf3ff",
              "#05112a", "#04060c"),
    PageTheme("system", "MODULE 07", "CORE", "#ff3df2", "#7b61ff",
              "#1a0420", "#07030a"),
    PageTheme("about", "MODULE 08", "BRIEFING", "#c6ff3d", "#3dffb5",
              "#0f1a04", "#050803"),
)}


# --------------------------------------------------------------------------
# Line-art backgrounds (SVG). ``c`` = stroke colour, ``o`` = opacity.
def _svg(body: str, view: str = "0 0 800 800") -> str:
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='{view}' "
           f"fill='none'>{body}</svg>")
    return "data:image/svg+xml;base64," + base64.b64encode(
        svg.encode("utf-8")).decode("ascii")


def _rings(c: str, cx: int = 400, cy: int = 400, n: int = 5,
           step: int = 70, o: float = 0.5) -> str:
    return "".join(
        f"<circle cx='{cx}' cy='{cy}' r='{step * (i + 1)}' stroke='{c}' "
        f"stroke-opacity='{o * (1 - i / (n + 2)):.2f}' stroke-width='1.5'"
        + (" stroke-dasharray='6 10'" if i % 2 else "") + "/>"
        for i in range(n))


def _ticks(c: str, cx: int, cy: int, r: int, n: int = 72,
           o: float = 0.5) -> str:
    import math
    out = []
    for i in range(n):
        a = 2 * math.pi * i / n
        r2 = r + (16 if i % 6 == 0 else 7)
        out.append(
            f"<line x1='{cx + r * math.cos(a):.1f}' "
            f"y1='{cy + r * math.sin(a):.1f}' "
            f"x2='{cx + r2 * math.cos(a):.1f}' "
            f"y2='{cy + r2 * math.sin(a):.1f}' stroke='{c}' "
            f"stroke-opacity='{o}' stroke-width='1.5'/>")
    return "".join(out)


def _home_art(c: str = "#000000") -> str:
    hexagon = ("M400 70 L686 235 L686 565 L400 730 L114 565 L114 235 Z")
    shield = ("M400 190 L560 250 L560 410 C560 520 480 590 400 625 "
              "C320 590 240 520 240 410 L240 250 Z")
    return _svg(
        f"<path d='{hexagon}' stroke='{c}' stroke-opacity='.28' "
        f"stroke-width='3'/>"
        f"<path d='M400 110 L652 255 L652 545 L400 690 L148 545 L148 255 Z'"
        f" stroke='{c}' stroke-opacity='.18' stroke-width='1.5' "
        f"stroke-dasharray='8 8'/>"
        f"<path d='{shield}' stroke='{c}' stroke-opacity='.35' "
        f"stroke-width='4'/>"
        + _rings(c, 400, 410, 4, 95, 0.32)
        + _ticks(c, 400, 410, 330, 90, 0.3)
        + f"<line x1='400' y1='40' x2='400' y2='780' stroke='{c}' "
        f"stroke-opacity='.18'/><line x1='20' y1='410' x2='780' y2='410' "
        f"stroke='{c}' stroke-opacity='.18'/>"
        f"<circle cx='400' cy='410' r='36' stroke='{c}' "
        f"stroke-opacity='.45' stroke-width='3'/>"
        f"<circle cx='400' cy='410' r='9' fill='{c}' fill-opacity='.4'/>")


def _live_art(c: str) -> str:
    return _svg(
        _rings(c, 400, 400, 5, 72, 0.55) + _ticks(c, 400, 400, 372, 72,
                                                   0.45)
        + f"<path d='M400 400 L400 40 A360 360 0 0 1 711 220 Z' "
        f"fill='{c}' fill-opacity='.08'/>"
        f"<line x1='400' y1='400' x2='711' y2='220' stroke='{c}' "
        f"stroke-opacity='.7' stroke-width='2'/>"
        f"<line x1='30' y1='400' x2='770' y2='400' stroke='{c}' "
        f"stroke-opacity='.25'/><line x1='400' y1='30' x2='400' y2='770' "
        f"stroke='{c}' stroke-opacity='.25'/>"
        + "".join(f"<circle cx='{x}' cy='{y}' r='6' fill='{c}' "
                  f"fill-opacity='.6'/>"
                  for x, y in ((560, 250), (300, 520), (470, 610),
                               (250, 300))))


def _wall_art(c: str) -> str:
    cells = []
    for row in range(3):
        for col in range(3):
            x, y = 60 + col * 240, 80 + row * 220
            cells.append(
                f"<rect x='{x}' y='{y}' width='200' height='170' rx='6' "
                f"stroke='{c}' stroke-opacity='.4' stroke-width='1.5'/>"
                f"<path d='M{x + 12} {y + 34} V{y + 12} H{x + 34} "
                f"M{x + 166} {y + 12} H{x + 188} V{y + 34} "
                f"M{x + 188} {y + 136} V{y + 158} H{x + 166} "
                f"M{x + 34} {y + 158} H{x + 12} V{y + 136}' "
                f"stroke='{c}' stroke-opacity='.7' stroke-width='2'/>"
                f"<circle cx='{x + 180}' cy='{y + 20}' r='4' fill='{c}' "
                f"fill-opacity='.7'/>"
                f"<rect x='{x + 70}' y='{y + 50}' width='50' height='95' "
                f"stroke='{c}' stroke-opacity='.35' stroke-dasharray='4 5'/>")
    return _svg("".join(cells))


def _image_art(c: str) -> str:
    return _svg(
        f"<path d='M80 200 V80 H200 M600 80 H720 V200 M720 600 V720 H600 "
        f"M200 720 H80 V600' stroke='{c}' stroke-opacity='.7' "
        f"stroke-width='4'/>"
        f"<rect x='300' y='210' width='200' height='420' rx='8' "
        f"stroke='{c}' stroke-opacity='.5' stroke-width='2'/>"
        f"<rect x='350' y='170' width='100' height='90' rx='8' "
        f"stroke='{c}' stroke-opacity='.75' stroke-width='2'/>"
        f"<rect x='320' y='300' width='160' height='170' rx='6' "
        f"stroke='{c}' stroke-opacity='.4' stroke-dasharray='6 6'/>"
        f"<line x1='80' y1='430' x2='720' y2='430' stroke='{c}' "
        f"stroke-opacity='.6' stroke-width='2'/>"
        f"<rect x='80' y='400' width='640' height='60' fill='{c}' "
        f"fill-opacity='.06'/>"
        f"<circle cx='400' cy='400' r='14' stroke='{c}' stroke-opacity='.6'"
        f"/><line x1='370' y1='400' x2='430' y2='400' stroke='{c}' "
        f"stroke-opacity='.6'/><line x1='400' y1='370' x2='400' y2='430' "
        f"stroke='{c}' stroke-opacity='.6'/>")


def _violations_art(c: str) -> str:
    chevrons = "".join(
        f"<path d='M400 {120 + i * 46} L{700 - i * 10} {660 - i * 8} "
        f"H{100 + i * 10} Z' stroke='{c}' stroke-opacity='"
        f"{0.55 - i * 0.12:.2f}' stroke-width='2'/>" for i in range(4))
    return _svg(
        chevrons
        + f"<rect x='388' y='330' width='24' height='170' rx='8' "
        f"fill='{c}' fill-opacity='.35'/>"
        f"<circle cx='400' cy='560' r='16' fill='{c}' fill-opacity='.35'/>"
        + "".join(f"<line x1='{x}' y1='730' x2='{x + 40}' y2='690' "
                  f"stroke='{c}' stroke-opacity='.35' stroke-width='10'/>"
                  for x in range(60, 760, 60)))


def _analytics_art(c: str) -> str:
    bars = "".join(
        f"<rect x='{110 + i * 80}' y='{700 - h}' width='44' height='{h}' "
        f"rx='5' stroke='{c}' stroke-opacity='.45' fill='{c}' "
        f"fill-opacity='.05'/>"
        for i, h in enumerate((160, 260, 200, 340, 300, 430, 380, 520)))
    grid = "".join(f"<line x1='80' y1='{y}' x2='760' y2='{y}' "
                   f"stroke='{c}' stroke-opacity='.15' "
                   f"stroke-dasharray='4 8'/>" for y in range(160, 700, 90))
    pts = "100,560 190,470 270,500 350,360 430,390 510,250 590,290 700,140"
    dots = "".join(f"<circle cx='{p.split(',')[0]}' cy='{p.split(',')[1]}' "
                   f"r='7' fill='{c}' fill-opacity='.7'/>"
                   for p in pts.split())
    return _svg(
        grid + bars
        + f"<polyline points='{pts}' stroke='{c}' stroke-opacity='.8' "
        f"stroke-width='3'/>" + dots
        + f"<path d='M80 80 V700 H770' stroke='{c}' stroke-opacity='.5' "
        f"stroke-width='2'/>")


def _cameras_art(c: str) -> str:
    return _svg(
        f"<rect x='60' y='60' width='680' height='680' stroke='{c}' "
        f"stroke-opacity='.35' stroke-width='2'/>"
        f"<path d='M60 300 H360 V60 M360 300 V520 H740 M520 520 V740' "
        f"stroke='{c}' stroke-opacity='.3' stroke-width='2'/>"
        f"<path d='M420 90 L700 120 L690 360 L430 330 Z' stroke='{c}' "
        f"stroke-opacity='.7' stroke-width='2' fill='{c}' "
        f"fill-opacity='.07' stroke-dasharray='10 6'/>"
        f"<path d='M110 560 L330 540 L360 700 L120 710 Z' stroke='{c}' "
        f"stroke-opacity='.6' stroke-width='2' fill='{c}' "
        f"fill-opacity='.05'/>"
        + "".join(
            f"<rect x='{x - 16}' y='{y - 10}' width='32' height='20' rx='4' "
            f"stroke='{c}' stroke-opacity='.8' stroke-width='2'/>"
            f"<path d='M{x} {y} L{x + dx} {y + dy - 60} L{x + dx} "
            f"{y + dy + 60} Z' fill='{c}' fill-opacity='.08' stroke='{c}' "
            f"stroke-opacity='.3'/>"
            for x, y, dx, dy in ((90, 90, 220, 120), (710, 450, -230, 0),
                                 (90, 420, 200, 40))))


def _system_art(c: str) -> str:
    layers = [(150, [200, 330, 460, 590]), (330, [140, 270, 400, 530, 660]),
              (510, [200, 330, 460, 590]), (680, [330, 460])]
    lines, nodes = [], []
    for (x1, ys1), (x2, ys2) in zip(layers, layers[1:]):
        for y1 in ys1:
            for y2 in ys2:
                lines.append(f"<line x1='{x1}' y1='{y1}' x2='{x2}' "
                             f"y2='{y2}' stroke='{c}' "
                             f"stroke-opacity='.18'/>")
    for x, ys in layers:
        for y in ys:
            nodes.append(f"<circle cx='{x}' cy='{y}' r='18' stroke='{c}' "
                         f"stroke-opacity='.75' stroke-width='2.5' "
                         f"fill='{c}' fill-opacity='.08'/>")
    return _svg("".join(lines) + "".join(nodes))


def _about_art(c: str) -> str:
    boxes = []
    for i, y in enumerate(range(80, 720, 130)):
        x = 160 if i % 2 == 0 else 420
        boxes.append(f"<rect x='{x}' y='{y}' width='220' height='80' "
                     f"rx='12' stroke='{c}' stroke-opacity='.6' "
                     f"stroke-width='2'/>"
                     f"<circle cx='{x + 30}' cy='{y + 40}' r='10' "
                     f"fill='{c}' fill-opacity='.5'/>"
                     f"<line x1='{x + 55}' y1='{y + 32}' x2='{x + 190}' "
                     f"y2='{y + 32}' stroke='{c}' stroke-opacity='.4' "
                     f"stroke-width='4'/>"
                     f"<line x1='{x + 55}' y1='{y + 50}' x2='{x + 150}' "
                     f"y2='{y + 50}' stroke='{c}' stroke-opacity='.25' "
                     f"stroke-width='4'/>")
        if i < 4:
            nx = 420 if i % 2 == 0 else 160
            boxes.append(f"<path d='M{x + 110} {y + 80} C{x + 110} "
                         f"{y + 115} {nx + 110} {y + 95} {nx + 110} "
                         f"{y + 130}' stroke='{c}' stroke-opacity='.45' "
                         f"stroke-width='2' stroke-dasharray='6 6'/>")
    return _svg("".join(boxes))


ART = {"home": lambda t: _home_art(), "live": lambda t: _live_art(t.accent),
       "wall": lambda t: _wall_art(t.accent),
       "image": lambda t: _image_art(t.accent),
       "violations": lambda t: _violations_art(t.accent),
       "analytics": lambda t: _analytics_art(t.accent),
       "cameras": lambda t: _cameras_art(t.accent),
       "system": lambda t: _system_art(t.accent),
       "about": lambda t: _about_art(t.accent)}


# Small module icons for the home cards and headers (48 x 48).
def icon(key: str, c: str) -> str:
    """Data-URI of a small line icon for a module."""
    s = f"stroke='{c}' stroke-width='2.5' stroke-linecap='round'"
    body = {
        "live": f"<circle cx='24' cy='24' r='18' {s}/><circle cx='24' "
                f"cy='24' r='9' {s}/><circle cx='24' cy='24' r='3' "
                f"fill='{c}'/><line x1='24' y1='24' x2='37' y2='11' {s}/>",
        "wall": f"<rect x='5' y='7' width='16' height='14' rx='2' {s}/>"
                f"<rect x='27' y='7' width='16' height='14' rx='2' {s}/>"
                f"<rect x='5' y='27' width='16' height='14' rx='2' {s}/>"
                f"<rect x='27' y='27' width='16' height='14' rx='2' {s}/>",
        "image": f"<path d='M5 15V5h10M33 5h10v10M43 33v10H33M15 43H5V33' "
                 f"{s}/><rect x='16' y='14' width='16' height='22' rx='2' "
                 f"{s}/><line x1='8' y1='24' x2='40' y2='24' {s}/>",
        "violations": f"<path d='M24 5L44 41H4Z' {s} stroke-linejoin="
                      f"'round'/><line x1='24' y1='18' x2='24' y2='29' "
                      f"{s}/><circle cx='24' cy='35' r='1.8' fill='{c}'/>",
        "analytics": f"<path d='M6 6v36h36' {s}/><rect x='12' y='26' "
                     f"width='6' height='12' {s}/><rect x='22' y='18' "
                     f"width='6' height='20' {s}/><rect x='32' y='10' "
                     f"width='6' height='28' {s}/>",
        "cameras": f"<rect x='5' y='14' width='24' height='18' rx='3' {s}/>"
                   f"<path d='M29 20l13-7v22l-13-7' {s} stroke-linejoin="
                   f"'round'/><circle cx='17' cy='23' r='4' {s}/>",
        "system": f"<rect x='12' y='12' width='24' height='24' rx='3' {s}/>"
                  f"<rect x='19' y='19' width='10' height='10' {s}/>"
                  + "".join(f"<line x1='{p}' y1='5' x2='{p}' y2='12' {s}/>"
                            f"<line x1='{p}' y1='36' x2='{p}' y2='43' {s}/>"
                            f"<line x1='5' y1='{p}' x2='12' y2='{p}' {s}/>"
                            f"<line x1='36' y1='{p}' x2='43' y2='{p}' {s}/>"
                            for p in (18, 24, 30)),
        "about": f"<circle cx='24' cy='24' r='19' {s}/><line x1='24' "
                 f"y1='21' x2='24' y2='34' {s}/><circle cx='24' cy='14' "
                 f"r='1.8' fill='{c}'/>",
        "home": f"<path d='M24 4L41 10V24C41 34 33 41 24 44C15 41 7 34 7 24"
                f"V10Z' {s} stroke-linejoin='round'/><circle cx='24' "
                f"cy='23' r='7' {s}/><circle cx='24' cy='23' r='2' "
                f"fill='{c}'/>",
    }[key]
    return _svg(body, "0 0 48 48")


# --------------------------------------------------------------------------
def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


GLOBAL_CSS = f"""
<style>
:root {{
  --accent:#ffd000; --accent2:#ff9100; --ink:#eef2f7; --ink2:#a3adbb;
  --panel:rgba(10,12,18,.72); --line:rgba(255,255,255,.08);
  --gap:1.1rem; --radius:14px;
  --f-head:{FONT_HEAD}; --f-body:{FONT_BODY}; --f-mono:{FONT_MONO};
}}
html, body, .stApp {{font-family:var(--f-body);}}
[data-testid="stHeader"] {{background:transparent;}}
[data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stBottomBlockContainer"] {{background:transparent;}}
[data-testid="stMainBlockContainer"], .block-container {{
  max-width:1280px; padding:4.4rem 2.2rem 4rem;}}
[data-testid="stVerticalBlock"] {{gap:var(--gap);}}
[data-testid="stHorizontalBlock"] {{gap:var(--gap);}}

/* grid + scan line overlays */
.stApp::before {{content:""; position:fixed; inset:0; pointer-events:none;
  background-image:linear-gradient(var(--line) 1px, transparent 1px),
    linear-gradient(90deg, var(--line) 1px, transparent 1px);
  background-size:46px 46px;
  -webkit-mask-image:radial-gradient(ellipse 90% 70% at 50% 0%,
    #000 20%, transparent 80%);
  mask-image:radial-gradient(ellipse 90% 70% at 50% 0%, #000 20%,
    transparent 80%);}}
.stApp::after {{content:""; position:fixed; left:0; right:0; top:-160px;
  height:160px; pointer-events:none;
  background:linear-gradient(180deg, transparent,
    color-mix(in srgb, var(--accent) 9%, transparent), transparent);
  animation:sv-scan 8s linear infinite;}}
@keyframes sv-scan {{to {{transform:translateY(calc(100vh + 160px));}}}}
@keyframes sv-blink {{50% {{opacity:0;}}}}
@keyframes sv-pulse {{50% {{box-shadow:0 0 0 6px transparent;}}}}
@media (prefers-reduced-motion: reduce) {{
  .stApp::after {{display:none;}} .sv-blink {{animation:none;}}}}

/* sidebar */
[data-testid="stSidebar"] {{background:rgba(5,7,11,.88);
  backdrop-filter:blur(10px);
  border-right:1px solid color-mix(in srgb, var(--accent) 30%,
    transparent);}}
[data-testid="stSidebarNav"] a p {{font-family:var(--f-body);
  font-weight:600; letter-spacing:.02em;}}
[data-testid="stSidebarContent"] {{display:flex; flex-direction:column;}}
[data-testid="stSidebarUserContent"] {{order:-1; padding-bottom:0;}}
[data-testid="stSidebarNav"] a[aria-current="page"] {{
  background:color-mix(in srgb, var(--accent) 16%, transparent);
  box-shadow:inset 3px 0 0 var(--accent);}}
[data-testid="stNavSectionHeader"] {{font-family:var(--f-mono);
  letter-spacing:.18em; text-transform:uppercase; font-size:.68rem;
  color:var(--accent) !important;}}
.sv-brand {{display:flex; align-items:center; gap:.7rem;
  padding:.2rem 0 .4rem;}}
.sv-brand .emb {{width:42px; height:42px; flex:none;
  background-size:contain; background-repeat:no-repeat;}}
.sv-brand .n {{font-family:var(--f-head); font-weight:900;
  font-size:1.05rem; letter-spacing:.08em; color:#fff; line-height:1.1;}}
.sv-brand .x {{font-family:var(--f-mono); font-size:.6rem;
  letter-spacing:.22em; color:var(--accent);}}
.sv-telemetry {{font-family:var(--f-mono); font-size:.74rem;
  color:var(--ink2); border:1px solid var(--line); border-radius:10px;
  padding:.7rem .8rem; background:rgba(255,255,255,.02);}}
.sv-telemetry b {{color:var(--ink); font-weight:600;}}
.sv-telemetry .row {{display:flex; justify-content:space-between;
  padding:.18rem 0; border-bottom:1px dashed var(--line);}}
.sv-telemetry .row:last-child {{border-bottom:none;}}
.sv-dot {{display:inline-block; width:8px; height:8px; border-radius:50%;
  background:#00f5a0; margin-right:6px;
  box-shadow:0 0 0 0 rgba(0,245,160,.6);
  animation:sv-pulse 1.6s infinite;}}

/* page header */
.sv-head {{position:relative; padding:.2rem 0 .3rem;}}
.sv-code {{font-family:var(--f-mono); font-size:.74rem;
  letter-spacing:.24em; color:var(--accent); text-transform:uppercase;}}
.sv-blink {{animation:sv-blink 1s steps(1) infinite;}}
.sv-title {{font-family:var(--f-head); font-weight:900;
  font-size:clamp(1.55rem, 3.4vw, 2.6rem); letter-spacing:.06em;
  line-height:1.15; margin:.25rem 0 .2rem; color:#fff;
  text-transform:uppercase;
  text-shadow:0 0 24px color-mix(in srgb, var(--accent) 45%,
    transparent);}}
.sv-title .ic {{display:inline-block; width:.95em; height:.95em;
  vertical-align:-.1em; margin-right:.45em; background-size:contain;
  background-repeat:no-repeat;}}
.sv-sub {{color:var(--ink2); font-size:1.02rem; max-width:760px;}}
.sv-bar {{height:3px; margin-top:.9rem; border-radius:3px;
  background:linear-gradient(90deg, var(--accent), var(--accent2) 40%,
    transparent);}}

/* stat tiles (one responsive grid) */
.sv-tiles {{display:grid; gap:var(--gap);
  grid-template-columns:repeat(auto-fit, minmax(170px, 1fr));}}
.sv-tiles.c3 {{grid-template-columns:repeat(3, minmax(0, 1fr));}}
.sv-tile {{position:relative; background:var(--panel);
  border:1px solid var(--line); border-radius:var(--radius);
  padding:.95rem 1.05rem; overflow:hidden; min-height:104px;}}
.sv-tile::before {{content:""; position:absolute; left:0; top:0;
  width:100%; height:2px; background:linear-gradient(90deg,
  var(--accent), transparent);}}
.sv-tile::after {{content:""; position:absolute; right:8px; top:8px;
  width:12px; height:12px; border-top:2px solid var(--accent);
  border-right:2px solid var(--accent); opacity:.7;}}
.sv-tile .k {{font-family:var(--f-mono); color:var(--ink2);
  font-size:.7rem; letter-spacing:.18em; text-transform:uppercase;}}
.sv-tile .v {{font-family:var(--f-head); color:#fff; font-weight:700;
  font-size:clamp(1.2rem, 2.2vw, 1.7rem); line-height:1.3;
  margin-top:.3rem; word-break:break-word;}}
.sv-tile .s {{color:var(--ink2); font-size:.82rem;}}

/* panels = keyed containers */
[class*="st-key-panel"] {{background:var(--panel);
  border:1px solid var(--line); border-radius:var(--radius);
  padding:1rem 1.1rem; position:relative;
  backdrop-filter:blur(6px);}}
[class*="st-key-panel"]::before {{content:""; position:absolute;
  left:-1px; top:-1px; width:18px; height:18px;
  border-left:2px solid var(--accent); border-top:2px solid var(--accent);
  border-top-left-radius:var(--radius);}}
[class*="st-key-panel"]::after {{content:""; position:absolute;
  right:-1px; bottom:-1px; width:18px; height:18px;
  border-right:2px solid var(--accent2);
  border-bottom:2px solid var(--accent2);
  border-bottom-right-radius:var(--radius);}}
.sv-ptitle {{font-family:var(--f-head); font-size:.82rem; font-weight:700;
  letter-spacing:.16em; text-transform:uppercase; color:#fff;}}
.sv-ptitle::before {{content:"▍"; color:var(--accent); margin-right:.3rem;}}

/* widgets */
.stButton button, .stDownloadButton button, .stFormSubmitButton button {{
  font-family:var(--f-head); font-weight:700; letter-spacing:.1em;
  text-transform:uppercase; font-size:.78rem; border-radius:10px;
  min-height:2.75rem; border:1px solid color-mix(in srgb, var(--accent)
  55%, transparent); background:rgba(255,255,255,.03); color:#fff;
  transition:all .18s ease;}}
.stButton button:hover, .stDownloadButton button:hover {{
  border-color:var(--accent); color:var(--accent);
  box-shadow:0 0 18px -4px var(--accent);}}
.stButton button[kind="primary"], .stButton button[data-testid*="Primary"]
{{background:linear-gradient(100deg, var(--accent), var(--accent2));
  color:#07080b; border:none;}}
.stButton button[kind="primary"]:hover,
.stButton button[data-testid*="Primary"]:hover {{color:#07080b;
  filter:brightness(1.1); box-shadow:0 0 26px -4px var(--accent);}}
[data-baseweb="select"] > div, [data-baseweb="input"] > div,
.stTextArea textarea, [data-testid="stNumberInputContainer"] {{
  background:rgba(255,255,255,.035) !important;
  border-color:color-mix(in srgb, var(--accent) 28%, transparent)
  !important; border-radius:10px !important;}}
[data-baseweb="tag"] {{background:color-mix(in srgb, var(--accent)
  22%, transparent) !important; border:1px solid var(--accent);}}
[data-baseweb="tag"] span {{color:#fff !important;}}
[data-testid="stWidgetLabel"] p {{font-family:var(--f-mono);
  font-size:.72rem !important; letter-spacing:.16em;
  text-transform:uppercase; color:var(--ink2);}}
.stTabs [data-baseweb="tab-list"] {{gap:.4rem; flex-wrap:wrap;}}
.stTabs [data-baseweb="tab"] {{font-family:var(--f-head);
  font-size:.74rem; letter-spacing:.12em; text-transform:uppercase;
  padding:.5rem .9rem; border-radius:8px 8px 0 0;}}
.stTabs [aria-selected="true"] {{color:var(--accent) !important;
  background:color-mix(in srgb, var(--accent) 10%, transparent);}}
.stTabs [data-baseweb="tab-highlight"] {{background:var(--accent);}}
[data-testid="stExpander"] details {{background:var(--panel);
  border:1px solid var(--line); border-radius:var(--radius);}}
[data-testid="stExpander"] summary p {{font-family:var(--f-head);
  font-size:.8rem; letter-spacing:.12em; text-transform:uppercase;}}
[data-testid="stImage"] img {{border-radius:12px;
  border:1px solid color-mix(in srgb, var(--accent) 35%, transparent);}}
[data-testid="stDataFrame"] {{border-radius:12px; overflow:hidden;
  border:1px solid var(--line);}}
[data-testid="stCaptionContainer"] {{font-family:var(--f-mono);
  font-size:.74rem; letter-spacing:.04em;}}
[data-testid="stToast"] {{font-family:var(--f-body);
  border-left:4px solid var(--accent); background:#0d0f14;}}

/* alert cards */
.sv-badge {{display:inline-block; padding:2px 9px; border-radius:6px;
  font-family:var(--f-mono); font-size:.68rem; font-weight:600;
  letter-spacing:.08em;}}
.sv-alert {{border-left:4px solid; background:var(--panel);
  border-radius:10px; padding:.6rem .8rem; margin-bottom:.55rem;
  font-size:.9rem; border-top:1px solid var(--line);
  border-right:1px solid var(--line); border-bottom:1px solid var(--line);}}
.sv-alert .t {{font-weight:700; color:#fff;}}
.sv-alert .m {{color:var(--ink2); font-size:.84rem; margin-top:.15rem;}}
.sv-note {{font-family:var(--f-mono); font-size:.78rem; color:var(--ink2);
  border:1px dashed color-mix(in srgb, var(--accent) 40%, transparent);
  border-radius:10px; padding:.65rem .8rem;}}
.sv-slow {{font-family:var(--f-mono); font-size:.78rem; color:#ffd000;
  border:1px solid rgba(255,208,0,.45); background:rgba(255,208,0,.08);
  border-radius:10px; padding:.55rem .8rem;}}

/* review table with hover / tap tips */
.sv-table {{width:100%; border-collapse:separate; border-spacing:0 6px;
  font-size:.9rem;}}
.sv-table th {{font-family:var(--f-mono); font-size:.68rem;
  letter-spacing:.16em; text-transform:uppercase; color:var(--ink2);
  text-align:left; padding:.2rem .7rem; font-weight:500;}}
.sv-table td {{background:var(--panel); padding:.6rem .7rem;
  border-top:1px solid var(--line); border-bottom:1px solid var(--line);
  color:var(--ink); vertical-align:middle;}}
.sv-table td:first-child {{border-left:1px solid var(--line);
  border-radius:10px 0 0 10px; font-family:var(--f-mono);
  color:var(--accent);}}
.sv-table td:last-child {{border-right:1px solid var(--line);
  border-radius:0 10px 10px 0;}}
.sv-table tr:hover td {{background:color-mix(in srgb, var(--accent) 8%,
  rgba(10,12,18,.85));}}
.sv-mono {{font-family:var(--f-mono); font-size:.8rem;}}
.sv-tip {{position:relative; cursor:help; outline:none;
  display:inline-flex; align-items:center; gap:.35rem;
  border-bottom:1px dotted currentColor;}}
.sv-tip .tip {{visibility:hidden; opacity:0; position:absolute;
  z-index:50; right:0; top:calc(100% + 8px); width:min(300px, 80vw);
  background:#0b0d12; color:var(--ink); font-family:var(--f-body);
  font-size:.84rem; line-height:1.4; text-transform:none;
  letter-spacing:0; padding:.7rem .8rem; border-radius:10px;
  border:1px solid var(--accent);
  box-shadow:0 14px 40px -10px rgba(0,0,0,.8);
  transition:opacity .15s ease;}}
.sv-tip .tip b {{color:var(--accent);}}
.sv-tip:hover .tip, .sv-tip:focus .tip, .sv-tip:focus-within .tip {{
  visibility:visible; opacity:1;}}
.sv-open {{color:#ffb020; font-family:var(--f-mono); font-size:.76rem;
  font-weight:600; letter-spacing:.08em;}}
.sv-done {{color:#00f5a0; font-family:var(--f-mono); font-size:.76rem;
  font-weight:600; letter-spacing:.08em;}}

/* mobile */
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"], .block-container {{
    padding:3.6rem .85rem 3rem;}}
  :root {{--gap:.8rem;}}
  .sv-tiles {{grid-template-columns:repeat(2, minmax(0, 1fr));}}
  .sv-tiles.c3 {{grid-template-columns:repeat(3, minmax(0, 1fr));}}
  .sv-tile {{min-height:92px; padding:.8rem .85rem;}}
  [class*="st-key-panel"] {{padding:.8rem .75rem;
    backdrop-filter:none;}}
  .sv-table thead {{display:none;}}
  .sv-table, .sv-table tbody, .sv-table tr, .sv-table td {{
    display:block; width:100%;}}
  .sv-table tr {{margin-bottom:.7rem; border:1px solid var(--line);
    border-radius:12px; overflow:visible; background:var(--panel);}}
  .sv-table td {{border:none !important; border-radius:0 !important;
    background:transparent !important; padding:.35rem .8rem;
    display:flex; justify-content:space-between; gap:.6rem;}}
  .sv-table td::before {{content:attr(data-label);
    font-family:var(--f-mono); font-size:.66rem; letter-spacing:.14em;
    text-transform:uppercase; color:var(--ink2);}}
  .sv-tip .tip {{position:fixed; left:4vw; right:4vw; top:auto;
    bottom:1rem; width:auto; z-index:1000;}}
}}
</style>
"""


def page_css(key: str) -> str:
    """CSS for one page: accent colours + gradient + background diagram."""
    t = THEMES[key]
    art = ART[key](t)
    if key == "home":
        background = (
            f"url('{art}') no-repeat center 46% / min(1000px, 120vw) auto,"
            "radial-gradient(900px 600px at 50% 38%, rgba(255,250,225,.45),"
            " transparent 70%),"
            "linear-gradient(135deg, #e6dfbd 0%, #d4c587 34%, #c2b06a 62%, "
            "#9a927a 100%)")
        extra = HOME_CSS
    else:
        background = (
            f"url('{art}') no-repeat right -6vw top 9vh / "
            "min(760px, 70vw) auto,"
            f"radial-gradient(1100px 700px at 88% -12%, "
            f"{_rgba(t.accent, .26)}, transparent 62%),"
            f"radial-gradient(900px 640px at -12% 112%, "
            f"{_rgba(t.accent2, .16)}, transparent 62%),"
            f"linear-gradient(165deg, {t.bg_from} 0%, {t.bg_to} 70%)")
        extra = ""
    return (f"<style>:root {{--accent:{t.accent}; --accent2:{t.accent2};}}"
            f".stApp {{background:{background}; background-attachment:fixed;"
            f"}}"
            "@media (max-width:640px) {.stApp {background-size:"
            "130vw auto, auto, auto, auto; background-position:"
            "center 30vh, 0 0, 0 0, 0 0; background-attachment:scroll;}}"
            f"{_transition_css(key)}{extra}</style>")


def _transition_css(key: str) -> str:
    """Page-change animation.

    The keyframe names are unique per page, so the browser restarts the
    animation only when the page changes, not on every widget click. The
    last frame uses ``transform:none`` / ``filter:none`` so nothing is left
    that would trap fixed-position elements (like the mobile tooltip).
    """
    k = key.replace("-", "_")
    main = '[data-testid="stMainBlockContainer"]'
    return (
        f"@keyframes sv-in-{k} {{from {{opacity:0; transform:translateY(18px);"
        "filter:blur(6px);} to {opacity:1; transform:none; filter:none;}}"
        f"@keyframes sv-sweep-{k} {{0% {{transform:scaleX(0);"
        "transform-origin:left; opacity:1;} 55% {transform:scaleX(1);"
        "transform-origin:left; opacity:1;} 100% {transform:scaleX(1);"
        "transform-origin:left; opacity:0;}}"
        f"@keyframes sv-flash-{k} {{0% {{opacity:.55;}} 100% {{opacity:0;}}}}"
        f"{main} {{animation:sv-in-{k} .6s cubic-bezier(.2,.75,.2,1) both;}}"
        f"{main} [class*='st-key-panel'], {main} .sv-tiles,"
        f"{main} [class*='st-key-card_'] {{"
        f"animation:sv-in-{k} .7s cubic-bezier(.2,.75,.2,1) .12s both;}}"
        f"{main} [data-testid='stHorizontalBlock'] > div:nth-child(2) "
        f"[class*='st-key-'] {{animation-delay:.2s;}}"
        f"{main} [data-testid='stHorizontalBlock'] > div:nth-child(3) "
        f"[class*='st-key-'] {{animation-delay:.28s;}}"
        f"{main} [data-testid='stHorizontalBlock'] > div:nth-child(4) "
        f"[class*='st-key-'] {{animation-delay:.36s;}}"
        # accent scan bar across the top + a soft flash of the page colour
        "[data-testid='stMain']::before {content:''; position:fixed; left:0;"
        " right:0; top:0; height:3px; z-index:999990; pointer-events:none;"
        " background:linear-gradient(90deg, transparent, var(--accent),"
        " var(--accent2), transparent); box-shadow:0 0 18px var(--accent);"
        f" animation:sv-sweep-{k} .9s ease-out both;}}"
        "[data-testid='stMain']::after {content:''; position:fixed; inset:0;"
        " z-index:999989; pointer-events:none; background:radial-gradient("
        "circle at 50% 0%, color-mix(in srgb, var(--accent) 35%,"
        f" transparent), transparent 60%); animation:sv-flash-{k} .7s"
        " ease-out both;}"
        "@media (prefers-reduced-motion: reduce) {"
        f"{main}, {main} * {{animation:none !important;}}"
        "[data-testid='stMain']::before, [data-testid='stMain']::after"
        " {display:none;}}")


HOME_CSS = """
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"] {display:none !important;}
.stApp::before {--line:rgba(0,0,0,.09);}
.stApp::after {background:linear-gradient(180deg, transparent,
  rgba(255,255,255,.35), transparent);}
[data-testid="stHeader"] button, [data-testid="stHeader"] a,
[data-testid="stToolbar"] * {color:#151515 !important;}
.sv-hazard {height:14px; border-radius:4px; background:
  repeating-linear-gradient(-45deg, #0b0b0b 0 18px, transparent 18px 36px);
  opacity:.85;}
.sv-hero {text-align:center; padding:1.2rem 0 .6rem;}
.sv-hero .emb {width:96px; height:96px; margin:0 auto .6rem;
  background-size:contain; background-repeat:no-repeat;
  filter:drop-shadow(0 6px 18px rgba(0,0,0,.25));}
.sv-hero .sys {font-family:var(--f-mono); font-size:.76rem;
  letter-spacing:.34em; color:#1d1d1d; text-transform:uppercase;}
.sv-hero .name {font-family:var(--f-head); font-weight:900;
  font-size:clamp(2.5rem, 8.5vw, 5.6rem); letter-spacing:.12em;
  color:#0b0b0b; line-height:1.05; margin:.35rem 0 0;
  text-shadow:0 2px 0 rgba(255,255,255,.35);}
.sv-hero .sub {font-family:var(--f-head); font-weight:700;
  font-size:clamp(.9rem, 2.4vw, 1.35rem); letter-spacing:.62em;
  color:#0b0b0b; margin:.1rem 0 .5rem; padding-left:.62em;}
.sv-hero .exp {font-family:var(--f-mono); font-size:clamp(.66rem, 1.6vw,
  .82rem); letter-spacing:.14em; color:#2a2a2a; text-transform:uppercase;}
.sv-hero .tag {font-family:var(--f-body); font-weight:600;
  font-size:1.05rem; color:#1b1b1b; margin-top:.5rem;}
[class*="st-key-card_"] {position:relative; background:rgba(8,8,10,.9);
  border:1px solid rgba(0,0,0,.65); border-radius:18px;
  padding:1.15rem 1.15rem .9rem; min-height:236px; overflow:hidden;
  box-shadow:0 18px 40px -20px rgba(0,0,0,.75);
  transition:transform .2s ease, box-shadow .2s ease;}
[class*="st-key-card_"]:hover {transform:translateY(-5px);
  box-shadow:0 0 0 1px var(--c), 0 26px 50px -18px var(--c);}
[class*="st-key-card_"]::before {content:""; position:absolute; left:0;
  top:0; right:0; height:3px; background:linear-gradient(90deg, var(--c),
  transparent);}
.hc-top {display:flex; justify-content:space-between; align-items:center;
  font-family:var(--f-mono); font-size:.68rem; letter-spacing:.2em;
  color:#8b8f98;}
.hc-top .no {color:var(--c); font-weight:600;}
.hc-icon {width:46px; height:46px; margin:.85rem 0 .55rem;
  background-size:contain; background-repeat:no-repeat;
  filter:drop-shadow(0 0 10px var(--c));}
.hc-title {font-family:var(--f-head); font-weight:700; font-size:1.02rem;
  letter-spacing:.08em; color:#fff; text-transform:uppercase;}
.hc-desc {font-size:.9rem; color:#a8adb7; margin-top:.3rem;
  min-height:2.6em; line-height:1.35;}
[class*="st-key-card_"] [data-testid="stPageLink"] a {
  justify-content:center; border:1px solid var(--c); border-radius:10px;
  background:color-mix(in srgb, var(--c) 12%, transparent);
  padding:.45rem .6rem; margin-top:.2rem;}
[class*="st-key-card_"] [data-testid="stPageLink"] a::after {content:"";
  position:absolute; inset:0; z-index:2;}
[class*="st-key-card_"] [data-testid="stPageLink"] a p {
  font-family:var(--f-head) !important; font-size:.74rem !important;
  letter-spacing:.2em; color:var(--c) !important; font-weight:700;}
[class*="st-key-card_"] [data-testid="stPageLink"] a
[data-testid="stIconMaterial"] {display:none;}
[class*="st-key-card_"] [data-testid="stPageLink"],
[class*="st-key-card_"] [data-testid="stPageLink"] * {position:static;}
[class*="st-key-card_"] .stElementContainer,
[class*="st-key-card_"] [data-testid="stVerticalBlock"] {position:static;}
.sv-foot {text-align:center; font-family:var(--f-mono); font-size:.7rem;
  letter-spacing:.24em; color:#2b2b2b; text-transform:uppercase;}
@media (max-width: 1100px) {
  .st-key-homegrid [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
  .st-key-homegrid [data-testid="stColumn"] {
    min-width:calc(50% - var(--gap)) !important;
    flex:1 1 calc(50% - var(--gap)) !important;}
}
@media (max-width: 640px) {
  .st-key-homegrid [data-testid="stColumn"] {min-width:100% !important;}
  [class*="st-key-card_"] {min-height:0;}
  .sv-hero .emb {width:72px; height:72px;}
}
"""
