"""The first screen. It needs nothing but the logo, so it can be sent before anything heavy."""

from __future__ import annotations

import base64
import functools
import re

from src.config import ROOT


@functools.cache
def boot_screen() -> str:
    """Logo, a soft pulse and a thin moving bar. Motion stops for reduced-motion settings."""
    logo = (ROOT / "assets" / "logo.svg").read_text(encoding="utf-8")
    logo = base64.b64encode(re.sub(r"\s+", " ", logo).replace("> <", "><").encode()).decode()
    return (
        "<style>"
        ".cl-boot{min-height:62vh;display:flex;flex-direction:column;align-items:center;"
        "justify-content:center;gap:22px;font-family:Inter,-apple-system,'Segoe UI',sans-serif}"
        ".cl-boot-logo{width:min(240px,62vw);aspect-ratio:232/48;animation:cl-boot-pulse 2.2s "
        "ease-in-out infinite;background:center/contain no-repeat "
        f'url("data:image/svg+xml;base64,{logo}")}}'
        ".cl-boot-text{color:#51607A;font-size:.95rem;letter-spacing:.01em}"
        ".cl-boot-bar{width:min(180px,50vw);height:3px;border-radius:3px;background:#E2E8F0;"
        "overflow:hidden}"
        ".cl-boot-bar::after{content:'';display:block;height:100%;width:40%;border-radius:3px;"
        "background:linear-gradient(90deg,#2563EB,#6366F1);animation:cl-boot-slide 1.4s "
        "ease-in-out infinite}"
        "@keyframes cl-boot-pulse{0%,100%{opacity:.78;transform:scale(.985)}"
        "50%{opacity:1;transform:scale(1)}}"
        "@keyframes cl-boot-slide{0%{transform:translateX(-110%)}100%{transform:translateX(260%)}}"
        "@media (prefers-reduced-motion:reduce){.cl-boot-logo,.cl-boot-bar::after{animation:none}}"
        "</style>"
        '<div class="cl-boot" role="status" aria-live="polite">'
        '<div class="cl-boot-logo" role="img" aria-label="Citeluma"></div>'
        '<div class="cl-boot-bar" aria-hidden="true"></div>'
        '<div class="cl-boot-text">Loading Citeluma…</div></div>'
    )
