"""Design tokens, icons and the global stylesheet. Styles live here and in styles.css."""

from __future__ import annotations

import base64
import functools
import re
import urllib.parse
from pathlib import Path
from string import Template

import streamlit as st

from src.config import ROOT

TOKENS = {
    "navy": "#0F1B35", "navy_soft": "#1B2A4D", "blue": "#2563EB", "indigo": "#6366F1",
    "purple": "#8B5CF6", "background": "#F8FAFC", "surface": "#FFFFFF", "success": "#059669",
    "warning": "#B45309", "danger": "#DC2626", "text": "#0F1B35", "muted": "#51607A",
    "border": "#E2E8F0", "radius": "14px", "radius_small": "9px",
    "shadow": "0 1px 2px rgba(15,27,53,.06), 0 6px 18px rgba(15,27,53,.06)",
    "shadow_lift": "0 2px 4px rgba(15,27,53,.08), 0 12px 28px rgba(37,99,235,.16)",
}
TONES = {  # tone name -> (foreground, background)
    "success": ("#047857", "#D1FAE5"), "warning": ("#92400E", "#FEF3C7"),
    "danger": ("#B91C1C", "#FEE2E2"), "info": ("#1D4ED8", "#DBEAFE"),
    "violet": ("#6D28D9", "#EDE9FE"), "neutral": ("#334155", "#E2E8F0"),
}
_STYLESHEET = Path(__file__).with_name("styles.css")

# 24x24 stroke icons (Lucide-style paths), drawn with the text colour via CSS masks.
ICONS = {
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
    "compass": '<circle cx="12" cy="12" r="9"/><path d="m15.5 8.5-2 5-5 2 2-5z"/>',
    "shield": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="m9 12 2 2 4-4"/>',
    "message": '<path d="M21 12a8 8 0 0 1-11.5 7.2L4 20l1-4.5A8 8 0 1 1 21 12z"/>',
    "file": ('<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>'
             '<path d="M14 3v5h5M9 13h6M9 17h6"/>'),
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8.5 12.5 2.5 2.5 4.5-5"/>',
    "dot": '<circle cx="12" cy="12" r="4"/>',
    "cpu": ('<rect x="6" y="6" width="12" height="12" rx="2"/>'
            '<path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/>'),
    "layers": '<path d="m12 3 9 5-9 5-9-5z"/><path d="m3 13 9 5 9-5"/>',
    "lock": '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
}


def _icon_rules() -> str:
    rules = []
    for name, body in ICONS.items():
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
               'stroke="#000" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
               f"{body}</svg>")
        uri = urllib.parse.quote(svg)
        rules.append(f'.cl-i-{name}{{--cl-icon:url("data:image/svg+xml,{uri}")}}')
    return "\n".join(rules)


@functools.cache
def _hero_art() -> str:
    svg = re.sub(r">\s+<", "><", (ROOT / "assets" / "hero.svg").read_text(encoding="utf-8"))
    return base64.b64encode(svg.encode()).decode()


@functools.cache
def stylesheet() -> str:
    """The full CSS text, with tokens substituted."""
    values = {**TOKENS, "hero_art": f"data:image/svg+xml;base64,{_hero_art()}"}
    return Template(_STYLESHEET.read_text(encoding="utf-8")).safe_substitute(values) + _icon_rules()


def apply() -> None:
    """Inject the stylesheet. The text is identical on every rerun, so nothing restarts."""
    st.html(f"<style>{stylesheet()}</style>")
