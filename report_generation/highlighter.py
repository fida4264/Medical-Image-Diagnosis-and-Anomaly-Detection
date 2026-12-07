"""
report_generation/highlighter.py
================================
Shared disease-name and alternative-condition highlighting utilities
for both HTML/web reports and ReportLab PDF reports.

Medical Safety:
  - Highlights are visual readability aids only.
  - Primary AI-predicted conditions use subtle amber (#FEF3C7 / #F59E0B) with dark navy text (#0F172A).
  - Alternative predicted conditions use distinct subtle sky/teal (#E0F2FE / #7DD3FC) so they are
    never confused with the primary prediction.
  - Never alters underlying model predictions or numerical confidence scores.
"""

from __future__ import annotations

import html
import re
from typing import Iterable, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape


def format_condition_label(raw_name: Optional[str]) -> str:
    """Convert snake_case class identifier into clean title-cased display label."""
    if not raw_name:
        return "Unavailable"
    s = str(raw_name).strip()
    if s.upper().startswith("ABSTAINED"):
        return s
    return s.replace("_", " ").title()


def _expand_variants(condition: Optional[str]) -> List[str]:
    """Return raw and human-readable variants for matching, longest first."""
    if not condition:
        return []
    raw = str(condition).strip()
    if not raw or raw.upper().startswith("ABSTAINED") or raw.upper() == "UNAVAILABLE":
        return []
    variants = {raw, raw.replace("_", " "), format_condition_label(raw)}
    return sorted((v for v in variants if len(v) >= 2), key=len, reverse=True)


def _compile_matcher(
    primary_condition: Optional[str],
    alternative_conditions: Optional[Iterable[str]] = None,
) -> Tuple[Optional[re.Pattern], set]:
    """Build a single-pass regex matching primary and alternative condition names."""
    prim_variants = _expand_variants(primary_condition)
    prim_lower = {v.lower() for v in prim_variants}

    alt_variants: List[str] = []
    for alt in (alternative_conditions or []):
        for v in _expand_variants(alt):
            if v.lower() not in prim_lower:
                alt_variants.append(v)

    all_variants = sorted(set(prim_variants + alt_variants), key=len, reverse=True)
    if not all_variants:
        return None, prim_lower

    escaped = [re.escape(v) for v in all_variants]
    pattern = re.compile(r"(?<!\w)(" + "|".join(escaped) + r")(?!\w)", re.IGNORECASE)
    return pattern, prim_lower


def highlight_html(
    text: Optional[str],
    primary_condition: Optional[str],
    alternative_conditions: Optional[Iterable[str]] = None,
) -> str:
    """Escape HTML and highlight primary and alternative conditions in a single pass."""
    safe = html.escape(str(text or ""))
    pattern, prim_lower = _compile_matcher(primary_condition, alternative_conditions)
    if pattern is None:
        return safe

    def _repl(match: re.Match) -> str:
        matched = match.group(0)
        if matched.lower() in prim_lower:
            return (
                '<span class="ai-pred-highlight" '
                'style="background:#FEF3C7;color:#0F172A;font-weight:700;'
                'padding:1px 6px;border-radius:4px;border:1px solid #F59E0B;">'
                f"{matched}</span>"
            )
        return (
            '<span class="ai-alt-highlight" '
            'style="background:#E0F2FE;color:#0F172A;font-weight:600;'
            'padding:1px 5px;border-radius:4px;border:1px solid #7DD3FC;">'
            f"{matched}</span>"
        )

    return pattern.sub(_repl, safe)


def highlight_reportlab_xml(
    text: Optional[str],
    primary_condition: Optional[str],
    alternative_conditions: Optional[Iterable[str]] = None,
) -> str:
    """Escape XML and wrap primary/alternative conditions in ReportLab Paragraph markup."""
    safe = xml_escape(str(text or ""))
    pattern, prim_lower = _compile_matcher(primary_condition, alternative_conditions)
    if pattern is None:
        return safe

    def _repl(match: re.Match) -> str:
        matched = match.group(0)
        if matched.lower() in prim_lower:
            return f'<font backColor="#FEF3C7" color="#0F172A"><b> {matched} </b></font>'
        return f'<font backColor="#E0F2FE" color="#0F172A"><b> {matched} </b></font>'

    return pattern.sub(_repl, safe)
