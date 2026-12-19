"""Generate assets/hero.svg, the animated header artwork. Deterministic: same output every run."""

# ruff: noqa: E501  (SVG markup literals)
from __future__ import annotations

import math
import random
from pathlib import Path

WIDTH, HEIGHT = 1200, 420
OUT = Path(__file__).resolve().parents[1] / "assets" / "hero.svg"
FIBRES = [  # (baseline y, amplitude, phase, colour, seconds)
    (190, 52, 0.0, "url(#fibre-a)", 11), (218, 46, 0.7, "url(#fibre-b)", 14),
    (246, 58, 1.4, "url(#fibre-a)", 17), (274, 42, 2.1, "url(#fibre-b)", 12),
    (302, 54, 2.8, "url(#fibre-c)", 19), (330, 40, 3.5, "url(#fibre-a)", 15),
    (358, 50, 4.2, "url(#fibre-c)", 21), (386, 36, 5.0, "url(#fibre-b)", 18),
]


def wave(base: float, amp: float, phase: float) -> str:
    points = [(x, base + amp * math.sin(x / 190 + phase) * math.cos(x / 520 + phase / 2))
              for x in range(-40, WIDTH + 81, 40)]
    path = f"M{points[0][0]} {points[0][1]:.1f}"
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        path += f" C{x0 + 20} {y0:.1f} {x1 - 20} {y1:.1f} {x1} {y1:.1f}"
    return path


def network(rng: random.Random) -> tuple[list[tuple[float, float]], list[tuple[int, int]]]:
    nodes = [(rng.uniform(560, 1160), rng.uniform(40, 215)) for _ in range(22)]
    edges = set()
    for i, (x, y) in enumerate(nodes):
        near = sorted(range(len(nodes)), key=lambda j: math.hypot(nodes[j][0] - x, nodes[j][1] - y))
        edges |= {tuple(sorted((i, j))) for j in near[1:3]}
    return nodes, sorted(edges)


def build() -> str:
    rng = random.Random(7)
    nodes, edges = network(rng)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        'preserveAspectRatio="xMidYMid slice">',
        """<defs>
<linearGradient id="fibre-a" x1="0" x2="1"><stop offset="0" stop-color="#2563EB" stop-opacity="0"/>
<stop offset=".5" stop-color="#60A5FA"/><stop offset="1" stop-color="#6366F1" stop-opacity="0"/></linearGradient>
<linearGradient id="fibre-b" x1="0" x2="1"><stop offset="0" stop-color="#6366F1" stop-opacity="0"/>
<stop offset=".5" stop-color="#8B5CF6"/><stop offset="1" stop-color="#2563EB" stop-opacity="0"/></linearGradient>
<linearGradient id="fibre-c" x1="0" x2="1"><stop offset="0" stop-color="#93C5FD" stop-opacity="0"/>
<stop offset=".5" stop-color="#A5B4FC"/><stop offset="1" stop-color="#8B5CF6" stop-opacity="0"/></linearGradient>
<radialGradient id="glow-a"><stop offset="0" stop-color="#2563EB" stop-opacity=".55"/>
<stop offset="1" stop-color="#2563EB" stop-opacity="0"/></radialGradient>
<radialGradient id="glow-b"><stop offset="0" stop-color="#8B5CF6" stop-opacity=".45"/>
<stop offset="1" stop-color="#8B5CF6" stop-opacity="0"/></radialGradient>
<filter id="soft" x="-5%" y="-30%" width="110%" height="160%"><feGaussianBlur stdDeviation="3.5"/></filter>
</defs>
<style>
.glow{animation:drift 16s ease-in-out infinite alternate}
.glow.b{animation-duration:21s;animation-direction:alternate-reverse}
.flow{fill:none;stroke-linecap:round;stroke-dasharray:240 560;animation:run 14s linear infinite}
.base{fill:none;stroke:#3B5BDB;stroke-opacity:.3;stroke-width:1}
.edge{stroke:#6D83F2;stroke-opacity:.28;stroke-width:1}
.node{fill:#93C5FD;animation:twinkle 5s ease-in-out infinite}
.pulse{fill:#fff;offset-rotate:0deg;animation:travel 7s linear infinite;opacity:.9}
.cite{fill:none;stroke:#C7D2FE;stroke-width:3;stroke-linecap:round;stroke-linejoin:round;
animation:bob 9s ease-in-out infinite}
@keyframes drift{to{transform:translate(60px,-24px)}}
@keyframes run{from{stroke-dashoffset:0}to{stroke-dashoffset:-800}}
@keyframes twinkle{0%,100%{opacity:.35}50%{opacity:1}}
@keyframes travel{0%{offset-distance:0%;opacity:0}12%{opacity:1}88%{opacity:1}100%{offset-distance:100%;opacity:0}}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-9px)}}
@media (prefers-reduced-motion:reduce){*{animation:none!important}}
</style>""",
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#0F1B35"/>',
        '<ellipse class="glow" cx="180" cy="330" rx="420" ry="230" fill="url(#glow-a)"/>',
        '<ellipse class="glow b" cx="1020" cy="120" rx="380" ry="220" fill="url(#glow-b)"/>',
    ]
    for base, amp, phase, colour, seconds in FIBRES:
        path = wave(base, amp, phase)
        parts.append(f'<path class="base" d="{path}"/>')
        parts.append(
            f'<path class="flow" stroke="{colour}" stroke-width="3.6" filter="url(#soft)" '
            f'style="animation-duration:{seconds}s;animation-delay:-{seconds * phase / 4:.1f}s" '
            f'd="{path}"/>')
        parts.append(
            f'<path class="flow" stroke="{colour}" stroke-width="1.5" '
            f'style="animation-duration:{seconds}s;animation-delay:-{seconds * phase / 4:.1f}s" '
            f'd="{path}"/>')
    for a, b in edges:
        (x0, y0), (x1, y1) = nodes[a], nodes[b]
        parts.append(f'<line class="edge" x1="{x0:.0f}" y1="{y0:.0f}" x2="{x1:.0f}" y2="{y1:.0f}"/>')
    for i, (x, y) in enumerate(nodes):
        parts.append(f'<circle class="node" cx="{x:.0f}" cy="{y:.0f}" r="{1.6 + (i % 3) * 0.8}" '
                     f'style="animation-delay:-{(i * 0.37) % 5:.1f}s"/>')
    for i, (a, b) in enumerate(edges[:6]):
        (x0, y0), (x1, y1) = nodes[a], nodes[b]
        parts.append(
            f'<circle class="pulse" r="2.2" style="offset-path:path(\'M{x0:.0f} {y0:.0f} '
            f'L{x1:.0f} {y1:.0f}\');animation-delay:-{i * 1.3:.1f}s"/>')
    # Citation brackets that drift gently, echoing the logo mark.
    for x, y, scale, delay in ((1040, 250, 1.0, 0), (880, 330, 0.62, -3), (1120, 340, 0.5, -6)):
        parts.append(
            f'<g class="cite" style="animation-delay:{delay}s" '
            f'transform="translate({x} {y}) scale({scale})">'
            '<path d="M-6 -26h-14v52h14M6 -26h14v52H6"/><circle cx="0" cy="0" r="4" '
            'fill="#C7D2FE" stroke="none"/></g>')
    parts.append("</svg>")
    return "\n".join(parts)


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
