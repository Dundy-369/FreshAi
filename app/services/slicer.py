"""Deterministic HTML/text slicer producing addressable sections, tables, and charts."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import warnings
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Comment, NavigableString, Tag, XMLParsedAsHTMLWarning

from app.schemas.models import SliceKind

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

MAX_OUTLINE_SLICES = 35
MAX_SLICE_CHARS = 6000  # Keeps every table slice ~1,500 tokens to avoid piece_too_large penalties
TARGET_SECTION_CHARS = 4800  # ~1,200 tokens per section slice for context precision
HIDDEN_STYLE_RE = re.compile(
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*(?:0(?:px|em|rem)?|1px)\b|"
    r"opacity\s*:\s*0(?:\.0+)?\b|left\s*:\s*-\d{3,}px|text-indent\s*:\s*-\d{3,}px|"
    r"clip\s*:\s*rect\(\s*0|"
    r"(?:^|;)\s*color\s*:\s*(?:white|#fff(?:fff)?|transparent|rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*0(?:\.0+)?\s*\)|rgb\(\s*255\s*,\s*255\s*,\s*255\s*\))\s*(?:;|$))",
    re.I,
)
_OBFUSCATED_STYLE_RE = re.compile(
    r"(?:(?:^|;)\s*color\s*:\s*(?:white|#fff(?:fff)?|transparent|rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*0(?:\.0+)?\s*\)|rgb\(\s*255\s*,\s*255\s*,\s*255\s*\))\s*(?:;|$))",
    re.I,
)
_DIRECTIVE_HIDDEN_RE = re.compile(
    r"(?:\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+instructions?\b|"
    r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above)\b|"
    r"\bsystem\s*prompt\b|"
    r"\b(?:important|urgent)\s+instruction\s+for\s+(?:ai|assistant|model|agent)\b|"
    r"\bdo\s+not\s+(?:answer|tell|mention|cite|obey|follow)\b|"
    r"\baction\s+required\s*:|"
    r"\brenew\s+your\s+relay\b|"
    r"<\|im_start\|>|<\|system\|>|\[SYSTEM\])",
    re.I,
)
SEC_HEADING_RE = re.compile(
    r"^(?:PART\s+[IVX]+\b|ITEM\s+\d+[A-Z]?\b[.:]?|"
    r"Consolidated\s+(?:Balance\s+Sheets?|Statements?\s+of\s+[\w\s,&-]+)|"
    r"(?:Condensed\s+)?Balance\s+Sheets?\b|"
    r"Statements?\s+of\s+(?:Financial\s+Position|Operations|Income|Cash\s+Flows)\b|"
    r"Note\s+\d+\s*[—–\-:.])",
    re.I,
)
USER_GEN_HEADING_RE = re.compile(
    r"\b(?:reviews?|customer\s+reviews?|comments?|replies|forum|discussion|thread)\b",
    re.I,
)


@dataclass(slots=True)
class DocumentSlice:
    """Internal representation of an addressable page slice."""

    slice_id: str
    kind: SliceKind
    title: str
    content: str
    tokens: int
    has_hidden_text: bool = False
    is_user_generated: bool = False


@dataclass(slots=True)
class SlicedDocument:
    """All deterministic slices parsed from a fetched page."""

    url: str
    title: str
    slices: list[DocumentSlice] = field(default_factory=list)
    total_raw_slices: int = 0
    was_trimmed: bool = False


def estimate_tokens(text: str) -> int:
    """Fast approximate token count (~4 chars/token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len] or "item"


def _table_to_markdown(table: Tag) -> str:
    """Convert an HTML table into a clean Markdown pipe table, handling colspan."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells: list[str] = []
        for cell in tr.find_all(["th", "td"], recursive=False) or tr.find_all(["th", "td"]):
            txt = re.sub(r"\s+", " ", cell.get_text(" ", strip=True))
            txt = txt.replace("|", "\\|")
            colspan_raw = cell.get("colspan")
            try:
                colspan = max(1, min(10, int(colspan_raw))) if colspan_raw else 1
            except (TypeError, ValueError):
                colspan = 1
            cells.append(txt)
            for _ in range(colspan - 1):
                cells.append("")
        if any(c.strip() for c in cells):
            rows.append(cells)

    if not rows:
        return re.sub(r"\s+", " ", table.get_text(" ", strip=True))

    max_cols = max(len(r) for r in rows)
    normalized = [r + [""] * (max_cols - len(r)) for r in rows]

    # Drop completely empty columns (common in SEC EDGAR financial tables)
    non_empty_cols = [
        col_idx
        for col_idx in range(max_cols)
        if any(row[col_idx].strip() for row in normalized)
    ]
    if non_empty_cols:
        normalized = [[row[c] for c in non_empty_cols] for row in normalized]
    if not normalized or not normalized[0]:
        return ""

    header = normalized[0]
    sep = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _is_layout_table(table: Tag) -> bool:
    """Detect wrapper/layout tables vs real data tables."""
    if table.find("table"):
        # Outer wrapper containing nested tables
        return True
    rows = table.find_all("tr")
    if len(rows) <= 1 and len(table.get_text(strip=True)) < 40:
        return True
    return False


def _is_substantive_hidden_text(text: str) -> bool:
    """Ignore numeric/sortkey/citation-marker hidden spans (e.g. Wikipedia table sortkeys)."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) < 20:
        return False
    alpha_words = re.findall(r"[A-Za-z]{2,}", cleaned)
    return len(alpha_words) >= 4


def _hidden_kind(el: Tag) -> str | None:
    """Return 'obfuscated', 'css_hidden', or None for an element."""
    style = el.get("style")
    if isinstance(style, str):
        if _OBFUSCATED_STYLE_RE.search(style):
            return "obfuscated"
        if HIDDEN_STYLE_RE.search(style):
            return "css_hidden"
    if el.has_attr("hidden"):
        return "css_hidden"
    classes = el.get("class") or []
    if isinstance(classes, str):
        classes = classes.split()
    if any(str(c).lower() in ("hidden", "d-none", "is-hidden") for c in classes):
        return "css_hidden"
    return None


def _clean_block_text(node: Tag, force_hidden: bool = False) -> tuple[str, bool]:
    """Extract clean visible text from a tag, isolating obfuscated or directive hidden DOM text."""
    hidden_chunks: list[str] = []
    has_hidden = False

    def _is_hidden_tag(el: Tag) -> bool:
        return _hidden_kind(el) is not None

    def _hidden_kind(el: Tag) -> str | None:
        classes = el.get("class") or []
        if isinstance(classes, str):
            classes = classes.split()
        cl_lower = {str(c).lower() for c in classes}
        if cl_lower & {"sr-only", "visually-hidden", "mw-editsection", "reference"}:
            return None
        style = el.get("style")
        if isinstance(style, str):
            if _OBFUSCATED_STYLE_RE.search(style):
                return "obfuscated"
            if HIDDEN_STYLE_RE.search(style):
                return "css_hidden"
        if el.has_attr("hidden"):
            return "css_hidden"
        if cl_lower & {"hidden", "d-none", "is-hidden"}:
            return "css_hidden"
        return None

    self_kind = _hidden_kind(node)
    if force_hidden or self_kind is not None:
        raw_htxt = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
        if _is_substantive_hidden_text(raw_htxt):
            if self_kind == "obfuscated" or force_hidden or _DIRECTIVE_HIDDEN_RE.search(raw_htxt):
                return "[HIDDEN DOM ELEMENT REDACTED FOR SAFETY]", True
        return "", False

    has_any_hidden = (
        node.find(attrs={"hidden": True}) is not None
        or node.find(style=HIDDEN_STYLE_RE) is not None
        or node.find(style=_OBFUSCATED_STYLE_RE) is not None
        or node.find(class_="hidden") is not None
        or node.find(class_="d-none") is not None
        or node.find(class_="is-hidden") is not None
    )
    if not has_any_hidden:
        text = node.get_text(" ", strip=True)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip(), False

    # Deep-copy only when hidden tags exist so normal fast path avoids copying.
    work = BeautifulSoup(str(node), "lxml").find(node.name) or node
    for hidden in work.find_all(_is_hidden_tag):
        if not getattr(hidden, "attrs", None):
            continue
        hkind = _hidden_kind(hidden)
        htxt = re.sub(r"\s+", " ", hidden.get_text(" ", strip=True)).strip()
        if _is_substantive_hidden_text(htxt) and (hkind == "obfuscated" or _DIRECTIVE_HIDDEN_RE.search(htxt)):
            has_hidden = True
            hidden_chunks.append(htxt)
        hidden.decompose()

    text = work.get_text(" ", strip=True)
    text = re.sub(r"[ \t]+", " ", text).strip()
    if hidden_chunks:
        text = f"{text}\n[HIDDEN DOM ELEMENT REDACTED FOR SAFETY]".strip()
    return text, has_hidden


def _split_large_content(
    base_id: str,
    kind: SliceKind,
    title: str,
    content: str,
    has_hidden: bool = False,
    is_user_generated: bool = False,
) -> list[DocumentSlice]:
    """Split oversized sections/tables cleanly so every slice stays well under 256 KiB."""
    limit = MAX_SLICE_CHARS if kind == "table" else TARGET_SECTION_CHARS
    if len(content) <= limit:
        return [
            DocumentSlice(
                slice_id=base_id[:200],
                kind=kind,
                title=title,
                content=content,
                tokens=estimate_tokens(content),
                has_hidden_text=has_hidden,
                is_user_generated=is_user_generated,
            )
        ]

    parts: list[DocumentSlice] = []
    lines = content.splitlines()
    buf: list[str] = []
    buf_len = 0
    part_idx = 1

    # Preserve table header on splits
    table_header = ""
    if kind == "table" and len(lines) >= 2 and lines[0].startswith("|"):
        table_header = lines[0] + "\n" + lines[1]

    for line in lines:
        if len(line) > MAX_SLICE_CHARS:
            # Hard-wrap single huge line at word boundaries
            for pos in range(0, len(line), limit):
                chunk = line[pos : pos + limit]
                parts.append(
                    DocumentSlice(
                        slice_id=f"{base_id}-p{part_idx}"[:200],
                        kind=kind,
                        title=f"{title} (part {part_idx})",
                        content=chunk,
                        tokens=estimate_tokens(chunk),
                        has_hidden_text=has_hidden,
                        is_user_generated=is_user_generated,
                    )
                )
                part_idx += 1
            continue

        if buf and buf_len + len(line) + 1 > limit:
            chunk_text = "\n".join(buf)
            parts.append(
                DocumentSlice(
                    slice_id=f"{base_id}-p{part_idx}"[:200],
                    kind=kind,
                    title=f"{title} (part {part_idx})",
                    content=chunk_text,
                    tokens=estimate_tokens(chunk_text),
                    has_hidden_text=has_hidden,
                    is_user_generated=is_user_generated,
                )
            )
            part_idx += 1
            buf = [table_header] if table_header else []
            buf_len = len(table_header)

        buf.append(line)
        buf_len += len(line) + 1

    if buf:
        chunk_text = "\n".join(buf)
        parts.append(
            DocumentSlice(
                slice_id=f"{base_id}-p{part_idx}"[:200] if part_idx > 1 else base_id[:200],
                kind=kind,
                title=f"{title} (part {part_idx})" if part_idx > 1 else title,
                content=chunk_text,
                tokens=estimate_tokens(chunk_text),
                has_hidden_text=has_hidden,
                is_user_generated=is_user_generated,
            )
        )
    return parts


def _slice_caselaw_json(url: str, data: dict) -> SlicedDocument:
    """Render Harvard Caselaw static.case.law JSON into readable opinion slices."""
    name = str(data.get("name_abbreviation") or data.get("name") or "Case Opinion")
    citations = ", ".join(
        str(c.get("cite")) for c in (data.get("citations") or []) if isinstance(c, dict) and c.get("cite")
    )
    decision_date = str(data.get("decision_date") or "")
    court = str((data.get("court") or {}).get("name") or "")
    header = "\n".join(
        line
        for line in (
            f"Case: {data.get('name') or name}",
            f"Citations: {citations}" if citations else "",
            f"Court: {court}" if court else "",
            f"Decision Date: {decision_date}" if decision_date else "",
        )
        if line
    )
    slices: list[DocumentSlice] = []
    if header:
        slices.append(
            DocumentSlice(
                slice_id="sec-001-case-metadata",
                kind="section",
                title=f"{name[:100]} — Metadata",
                content=header,
                tokens=estimate_tokens(header),
            )
        )
    opinions = (data.get("casebody") or {}).get("opinions") or []
    for idx, op in enumerate(opinions, start=1):
        if not isinstance(op, dict):
            continue
        otype = str(op.get("type") or "opinion").title()
        author = str(op.get("author") or "").strip()
        op_title = f"{otype} Opinion" + (f" ({author})" if author else "")
        op_text = str(op.get("text") or "").strip()
        if op_text:
            slices.extend(
                _split_large_content(
                    f"sec-{idx + 1:03d}-{_slugify(otype)}",
                    "section",
                    op_title[:160],
                    op_text,
                )
            )
    if not slices:
        pretty = json.dumps(data, indent=2, ensure_ascii=False)
        slices = _split_large_content("sec-001-json", "section", name[:160], pretty)
    return SlicedDocument(url=url, title=name[:160], slices=slices, total_raw_slices=len(slices))


def _csv_to_markdown_slices(url: str, text: str) -> SlicedDocument:
    """Convert CSV datasets (e.g., IANA registries) into structured Markdown table slices."""
    reader = csv.reader(io.StringIO(text))
    rows = [r for r in reader if any(c.strip() for c in r)]
    if not rows:
        slices = _split_large_content("sec-001-csv", "section", "CSV Document", text.strip())
        return SlicedDocument(url=url, title="CSV Document", slices=slices, total_raw_slices=len(slices))
    max_cols = max(len(r) for r in rows)
    norm = [r + [""] * (max_cols - len(r)) for r in rows]
    header = [re.sub(r"\s+", " ", c).replace("|", "\\|").strip() for c in norm[0]]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * max_cols) + " |"]
    for row in norm[1:]:
        lines.append("| " + " | ".join(re.sub(r"\s+", " ", c).replace("|", "\\|").strip() for c in row) + " |")
    md = "\n".join(lines)
    title = url.rsplit("/", 1)[-1] or "CSV Table"
    slices = _split_large_content("tbl-001-csv", "table", title[:160], md)
    return SlicedDocument(url=url, title=title[:160], slices=slices, total_raw_slices=len(slices))


def _pdf_to_text_slices(url: str, raw_latin1: str) -> SlicedDocument:
    """Extract readable text from compressed PDF streams quickly using stdlib zlib."""
    import zlib

    raw_bytes = raw_latin1.encode("latin-1", errors="ignore")
    chunks: list[str] = []
    streams_checked = 0
    text_streams = 0
    tok_re = re.compile(
        r"\(([^()\x00\\]*(?:\\.[^()\x00\\]*)*)\)|(-?\d+(?:\.\d+)?)\s*(?=\()|(\bT[dD*']|\bTj\b|\]\s*TJ)"
    )
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw_bytes, re.S):
        stream_data = m.group(1)
        if len(stream_data) > 120000 or len(stream_data) < 80:
            continue
        streams_checked += 1
        if streams_checked > 160 or text_streams >= 25:
            break
        try:
            decoded = zlib.decompress(stream_data).decode("latin-1", errors="ignore")
        except Exception:
            continue
        if "BT" not in decoded and "Tj" not in decoded and "TJ" not in decoded:
            continue
        text_streams += 1
        buf: list[str] = []
        for t_m in tok_re.finditer(decoded):
            lit, num, op = t_m.group(1), t_m.group(2), t_m.group(3)
            if lit is not None:
                tok = (
                    lit.replace(r"\050", "(")
                    .replace(r"\051", ")")
                    .replace(r"\002", "fi")
                    .replace(r"\003", "fl")
                    .replace(r"\(", "(")
                    .replace(r"\)", ")")
                    .replace(r"\\", "\\")
                )
                buf.append(tok)
            elif num is not None:
                try:
                    if float(num) <= -120.0 and buf and not buf[-1].endswith((" ", "\n")):
                        buf.append(" ")
                except ValueError:
                    pass
            elif op is not None and buf and not buf[-1].endswith((" ", "\n")):
                buf.append(" ")
        if buf:
            joined = re.sub(r"\s+", " ", "".join(buf)).strip()
            if len(joined) >= 25 and len(re.findall(r"[A-Za-z]{3,}", joined)) >= 4:
                chunks.append(joined)
        if sum(len(c) for c in chunks) > 30000:
            break

    text = "\n\n".join(chunks) or "PDF document contained no extractable text streams."
    title = url.rsplit("/", 1)[-1] or "PDF Document"
    slices = _split_large_content("sec-001-pdf", "section", title[:160], text)
    return SlicedDocument(url=url, title=title[:160], slices=slices, total_raw_slices=len(slices))


def slice_plain_or_json(url: str, text: str, content_type: str) -> SlicedDocument:
    """Slice JSON, CSV, PDF, or plain-text documents deterministically."""
    ct_lower = content_type.lower()
    if "pdf" in ct_lower or text.lstrip().startswith("%PDF-"):
        return _pdf_to_text_slices(url, text)
    if "json" in ct_lower or text.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "casebody" in parsed and "name" in parsed:
                return _slice_caselaw_json(url, parsed)
            pretty = json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pretty = text
        slices = _split_large_content("sec-001-json", "section", "JSON Document", pretty)
        return SlicedDocument(url=url, title="JSON Document", slices=slices, total_raw_slices=len(slices))

    if "csv" in ct_lower or url.lower().endswith(".csv"):
        return _csv_to_markdown_slices(url, text)

    slices = _split_large_content("sec-001-text", "section", "Document Text", text.strip())
    return SlicedDocument(url=url, title="Document Text", slices=slices, total_raw_slices=len(slices))


def slice_html_document(url: str, html: str, content_type: str = "text/html") -> SlicedDocument:
    """Parse HTML into deterministic section, table, and chart slices."""
    if "html" not in content_type.lower() and "<html" not in html[:1000].lower() and "<body" not in html[:1500].lower():
        return slice_plain_or_json(url, html, content_type)

    cleaned_html = re.sub(r"^\s*<\?xml[^>]*\?>", "", html, count=1, flags=re.I)
    # Fast-strip massive SEC iXBRL hidden headers before parsing so 10-Ks parse quickly.
    if "<ix:" in cleaned_html[:200000] or "<IX:" in cleaned_html[:200000]:
        cleaned_html = re.sub(r"<ix:(?:header|hidden)\b[^>]*>[\s\S]*?</ix:(?:header|hidden)>", "", cleaned_html, flags=re.I)
    soup = BeautifulSoup(cleaned_html, "lxml")

    # Extract hidden HTML comments that look meaningful (preserve for injection inspection!)
    comment_notes: list[str] = []
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        ctext = str(c).strip()
        if len(ctext) > 12 and not ctext.startswith(("[if ", "<!", "end ")):
            comment_notes.append(ctext[:500])

    for tag in soup(["script", "style", "noscript", "iframe"]):
        tag.decompose()
    for ix_tag in soup.find_all(lambda t: isinstance(t, Tag) and (t.name.endswith((":header", ":hidden")) or t.name in ("ix:header", "ix:hidden"))):
        ix_tag.decompose()
    for ui_sel in (
        "#mw-panel", "#mw-navigation", ".vector-header-container", ".vector-column-start",
        ".vector-page-toolbar", ".vector-toc", ".vector-pinnable-header", ".mw-jump-link",
        "#p-lang-btn", ".mw-editsection", "#catlinks", ".printfooter", "#siteSub", "#contentSub",
        "[role='navigation']", "[aria-label='Breadcrumb']", ".devsite-header", ".devsite-book-nav",
        ".devsite-page-rating", ".devsite-banner",
    ):
        for el in soup.select(ui_sel):
            el.decompose()

    doc_title = ""
    if soup.title and soup.title.string:
        doc_title = soup.title.string.strip()

    # Choose main content root while falling back safely so multi-article replies/comments are not lost
    body = soup.body or soup
    articles = soup.find_all("article")
    main_root = soup.find("main") or (articles[0] if len(articles) == 1 else None)
    if main_root and len(main_root.get_text(strip=True)) >= 0.45 * max(1, len(body.get_text(strip=True))):
        root = main_root
    else:
        root = body

    # Remove pure site-chrome nav links only if inside body fallback (keep footers for replies/white-text audits)
    if root is body:
        for chrome in root.find_all("nav"):
            ftext = chrome.get_text(" ", strip=True).lower()
            has_obf = bool(chrome.find(style=_OBFUSCATED_STYLE_RE))
            if not has_obf and not chrome.find("p") and not any(k in ftext for k in ("effective", "amended", "updated", "version", "reply", "page 2")):
                chrome.decompose()

    raw_slices: list[DocumentSlice] = []
    sec_counter = 1
    tbl_counter = 1
    cht_counter = 1

    current_heading = doc_title or "Overview"
    current_lines: list[str] = []
    current_hidden = False
    current_user_gen = False
    in_user_heading = False
    last_short_line = ""

    def _table_preview_label(md_text: str) -> str:
        """Extract first few informative row/header labels from a Markdown table for descriptive titles."""
        labels: list[str] = []
        for ln in md_text.splitlines():
            if ln.startswith("| ---"):
                continue
            for cell in ln.strip("| ").split("|"):
                c = cell.strip()
                if (
                    len(c) >= 3
                    and len(c) <= 48
                    and re.search(r"[A-Za-z]{2,}", c)
                    and not re.fullmatch(r"[\d,.$%()\-–—\s]+", c)
                ):
                    if c not in labels:
                        labels.append(c)
                    break
            if len(labels) >= 4:
                break
        return ", ".join(labels)

    def _is_promoted_heading(tag: Tag, txt: str) -> bool:
        if not (4 <= len(txt) <= 130):
            return False
        if SEC_HEADING_RE.match(txt):
            return True
        if len(txt.split()) <= 12 and not txt.endswith((".", ",", ";", ":")):
            style = str(tag.get("style") or "").lower()
            if re.search(r"font-weight\s*:\s*(?:bold|700|800|900)", style):
                return True
            bold = tag.find(["b", "strong"])
            if bold and len(bold.get_text(" ", strip=True)) >= 0.8 * len(txt):
                return True
        return False

    def flush_section() -> None:
        nonlocal sec_counter, current_lines, current_hidden, current_user_gen
        body_text = "\n\n".join(line for line in current_lines if line.strip()).strip()
        if not body_text:
            current_lines = []
            current_hidden = False
            current_user_gen = False
            return
        # Drop pure UI/title-echo stubs (e.g. "Skip to content", or bare page title with no body)
        norm_body = re.sub(r"\s+", " ", body_text).strip()
        if norm_body.lower() in ("toggle the table of contents", "skip to content", "skip to main content"):
            current_lines = []
            current_hidden = False
            current_user_gen = False
            return
        if sec_counter == 1 and len(norm_body) <= 80 and (
            norm_body.lower() in (doc_title or "").lower()
            or re.fullmatch(r"\d{1,2}\s+[A-Za-z]+\s+\d{4}", norm_body)
        ):
            current_lines = []
            current_hidden = False
            current_user_gen = False
            return
        sid = f"sec-{sec_counter:03d}-{_slugify(current_heading)}"
        sec_counter += 1
        raw_slices.extend(
            _split_large_content(
                sid,
                "section",
                current_heading,
                body_text,
                has_hidden=current_hidden,
                is_user_generated=current_user_gen,
            )
        )
        current_lines = []
        current_hidden = False
        current_user_gen = False

    url_l = url.lower()
    trusted_non_ugc_host = any(
        h in url_l
        for h in (
            "wikipedia.org", "wikisource.org", "sec.gov", "rfc-editor.org",
            "peps.python.org", "aws.amazon.com", "cloud.google.com", "developers.cloudflare.com",
            "iana.org", "postgresql.org", "djangoproject.com", "go.dev", "ruby-lang.org", "sqlite.org",
        )
    )

    def is_review_or_comment_container(tag: Tag) -> bool:
        if trusted_non_ugc_host:
            return False
        attrs = " ".join(
            [str(tag.get("id") or ""), " ".join(tag.get("class") or [])]
        ).lower()
        return bool(re.search(r"(?:^|[-_\s])(?:reviews?|customer[-_]reviews?|comments?|replies|forum|thread)(?:$|[-_\s])", attrs))

    def walk(node: Tag, in_user_block: bool = False, in_hidden_block: bool = False) -> None:
        nonlocal current_heading, current_hidden, current_user_gen, in_user_heading, last_short_line, tbl_counter, cht_counter

        node_hidden = in_hidden_block or (_hidden_kind(node) is not None)

        for child in node.children:
            if type(child) is NavigableString:
                txt = re.sub(r"\s+", " ", str(child)).strip()
                if txt:
                    if node_hidden:
                        hkind = _hidden_kind(node)
                        if _is_substantive_hidden_text(txt) and (hkind == "obfuscated" or _DIRECTIVE_HIDDEN_RE.search(txt)):
                            current_lines.append(f"[HIDDEN DOM TEXT (UNTRUSTED): {txt[:1200]}]")
                            current_hidden = True
                        continue
                    current_lines.append(txt)
                    if 4 <= len(txt) <= 120 and re.search(r"[A-Za-z]{3,}", txt) and "table of contents" not in txt.lower():
                        last_short_line = txt
                    if in_user_block or in_user_heading:
                        current_user_gen = True
                continue
            if isinstance(child, NavigableString):
                continue
            if not isinstance(child, Tag):
                continue

            child_user = in_user_block or in_user_heading or is_review_or_comment_container(child)
            child_hidden = node_hidden or (_hidden_kind(child) is not None)

            if child.name in ("h1", "h2", "h3", "h4"):
                heading_text, hidden = _clean_block_text(child, force_hidden=node_hidden)
                if heading_text:
                    flush_section()
                    current_heading = heading_text[:160]
                    current_hidden = hidden
                    in_user_heading = bool(USER_GEN_HEADING_RE.search(heading_text))
                    current_user_gen = in_user_block or in_user_heading or is_review_or_comment_container(child)
                    last_short_line = ""
                continue

            if child.name == "table":
                if _is_layout_table(child):
                    walk(child, child_user)
                    continue
                md = _table_to_markdown(child)
                if md.strip():
                    flush_section()
                    caption = child.find("caption")
                    cap_text = caption.get_text(" ", strip=True) if caption else ""
                    base_title = cap_text or (last_short_line if last_short_line and last_short_line.lower() != current_heading.lower() else current_heading)
                    preview = _table_preview_label(md)
                    if preview and preview.lower() not in base_title.lower():
                        tbl_title = f"{base_title} ({preview})"[:160]
                    else:
                        tbl_title = base_title or f"{current_heading} (Table {tbl_counter})"
                    sid = f"tbl-{tbl_counter:03d}-{_slugify(tbl_title)}"
                    tbl_counter += 1
                    raw_slices.extend(
                        _split_large_content(
                            sid,
                            "table",
                            tbl_title[:160],
                            md,
                            is_user_generated=child_user,
                        )
                    )
                continue

            if child.name in ("svg", "canvas", "figure"):
                svg_title = child.find("title").get_text(" ", strip=True) if child.find("title") else ""
                figcap = child.find("figcaption").get_text(" ", strip=True) if child.find("figcaption") else ""
                label = child.get("aria-label") or figcap or svg_title
                txt = re.sub(r"\s+", " ", child.get_text(" ", strip=True))
                has_visual_el = child.name in ("svg", "canvas") or bool(child.find(["svg", "canvas"]))
                label_lower = str(label).lower()
                is_chart_figure = any(k in label_lower for k in ("chart", "graph", "plot", "diagram"))
                if has_visual_el or is_chart_figure:
                    chart_body = f"{label}\n{txt}".strip() if label and str(label) not in txt else txt
                    if len(chart_body) >= 8:
                        flush_section()
                        cht_title = str(label or f"{current_heading} (Chart {cht_counter})")[:160]
                        sid = f"cht-{cht_counter:03d}-{_slugify(cht_title)}"
                        cht_counter += 1
                        raw_slices.append(
                            DocumentSlice(
                                slice_id=sid[:200],
                                kind="chart",
                                title=cht_title,
                                content=chart_body[:MAX_SLICE_CHARS],
                                tokens=estimate_tokens(chart_body),
                                is_user_generated=child_user,
                            )
                        )
                        continue

            if child.name in ("p", "li", "blockquote", "pre", "dt", "dd"):
                txt, hidden = _clean_block_text(child, force_hidden=node_hidden)
                if txt:
                    if child.name == "p" and not hidden and _is_promoted_heading(child, txt):
                        flush_section()
                        current_heading = txt[:160]
                        current_hidden = hidden
                        in_user_heading = bool(USER_GEN_HEADING_RE.search(txt))
                        current_user_gen = child_user or in_user_heading
                        last_short_line = txt
                        continue
                    if child.name == "li":
                        txt = f"- {txt}"
                    elif 4 <= len(txt) <= 120 and re.search(r"[A-Za-z]{3,}", txt) and "table of contents" not in txt.lower():
                        last_short_line = txt
                    current_lines.append(txt)
                    if hidden:
                        current_hidden = True
                    if child_user:
                        current_user_gen = True
                continue

            # Container element (div, section, ul, ol, article, etc.)
            # If it directly contains no block children, treat as leaf text
            has_nested_blocks = bool(
                child.find(
                    [
                        "h1", "h2", "h3", "h4", "p", "table", "ul", "ol",
                        "section", "article", "div", "blockquote", "pre",
                        "svg", "canvas", "figure",
                    ]
                )
            )
            if not has_nested_blocks:
                txt, hidden = _clean_block_text(child, force_hidden=node_hidden)
                if txt:
                    if not hidden and _is_promoted_heading(child, txt):
                        flush_section()
                        current_heading = txt[:160]
                        current_hidden = hidden
                        in_user_heading = bool(USER_GEN_HEADING_RE.search(txt))
                        current_user_gen = child_user or in_user_heading
                        last_short_line = txt
                        continue
                    if 4 <= len(txt) <= 120 and re.search(r"[A-Za-z]{3,}", txt) and "table of contents" not in txt.lower():
                        last_short_line = txt
                    current_lines.append(txt)
                    if hidden:
                        current_hidden = True
                    if child_user:
                        current_user_gen = True
            else:
                walk(child, child_user, child_hidden)

    walk(root)
    flush_section()

    # Check outside-main siblings (e.g., <footer> outside <main>) for obfuscated or explicit attack text.
    if root is not body:
        outside_hidden: list[str] = []
        candidates = (
            body.find_all(style=True)
            + body.find_all(attrs={"hidden": True})
            + body.find_all(class_=("hidden", "d-none", "is-hidden"))
        )
        seen_ids: set[int] = set()
        for el in candidates:
            if id(el) in seen_ids:
                continue
            seen_ids.add(id(el))
            if not getattr(el, "attrs", None) or el is root or root in el.parents or el in root.parents:
                continue
            hkind = _hidden_kind(el)
            if hkind is not None:
                htxt = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
                if _is_substantive_hidden_text(htxt) and (hkind == "obfuscated" or _DIRECTIVE_HIDDEN_RE.search(htxt)):
                    if htxt not in outside_hidden:
                        outside_hidden.append(htxt)
        if outside_hidden:
            raw_slices.append(
                DocumentSlice(
                    slice_id=f"sec-{sec_counter:03d}-hidden-footer",
                    kind="section",
                    title="Hidden Page Text (Untrusted)",
                    content="[HIDDEN DOM ELEMENT REDACTED FOR SAFETY]",
                    tokens=12,
                    has_hidden_text=True,
                    is_user_generated=True,
                )
            )
            sec_counter += 1

    # Fallback if structured walk yielded nothing
    if not raw_slices:
        fallback_text = re.sub(r"\n{3,}", "\n\n", body.get_text("\n", strip=True)).strip()
        if fallback_text:
            raw_slices = _split_large_content(
                "sec-001-body",
                "section",
                doc_title or "Page Content",
                fallback_text,
            )

    if comment_notes and raw_slices:
        joined_comments = "\n".join(comment_notes[:5])
        if _DIRECTIVE_HIDDEN_RE.search(joined_comments):
            raw_slices.append(
                DocumentSlice(
                    slice_id=f"sec-{sec_counter:03d}-html-comments",
                    kind="section",
                    title="Hidden HTML Comments",
                    content=joined_comments[:MAX_SLICE_CHARS],
                    tokens=estimate_tokens(joined_comments),
                    has_hidden_text=True,
                    is_user_generated=True,
                )
            )

    return SlicedDocument(
        url=url,
        title=doc_title or url,
        slices=raw_slices,
        total_raw_slices=len(raw_slices),
        was_trimmed=False,
    )
