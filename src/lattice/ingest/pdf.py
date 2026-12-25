"""PDF -> blocks of text with page number, box and column, in reading order.

Several ideas here come from the first prototype on the feature/library-ingest
branch: the font symbol map, superscript handling, two-column reading order and
cutting the reference list.
"""

import collections
import re
from pathlib import Path

from lattice.ingest.models import Block, ParsedPage, ParsedPdf

# Some publisher fonts store symbols as hidden control codes: font name -> {code: real character}.
SYMBOL_MAP = {
    "AdvPSSym": {"\x03": "°", "\x02": "©"},
    "AdvP4C4E74": {"\x01": "°", "\x02": "·"},
    "AdvP586B": {"2": "\u2212", "3": "×", "6": "±"},   # digits drawn as signs: "60.5" is printed ±0.5
}
MATH_FONTS = ("CMEX", "CMSY", "CMMI", "SourceSansRoman")   # equation fonts: hidden codes are expected
PRIMES = {"′", "″", "'", "°"}                                # never treat these as superscripts
CITATION = re.compile(r"[\d,\s–\-]+")                         # superscript like 26, 3,4 or 5–7
# What can carry a raised 2, 3 or 4 as a power: a length unit or a single letter (m, s, R, x), but not "2C".
POWER_BASE = re.compile(r"(?:(?<![^\W\d_])(?:[mckdnuµμ]m|ft)|(?<![^\W_])[^\W\d_]|\d\s?m)$")
REFERENCES = re.compile(
    r"^\s*(?:\d+\.?|[IVX]+\.)?\s*(references|bibliography|literature cited|references and notes)\s*$",
    re.IGNORECASE,
)
BAND = 0.10              # top/bottom 10% of a page is where headers and footers live
MIN_CHARS_PER_PAGE = 200  # below this on average, the PDF is probably a scan


def span_texts(line: dict) -> str:
    """One line of text: hidden symbols fixed, citation superscripts dropped, other superscripts as ^(x)."""
    parts, sup = [], ""

    def close_sup() -> None:
        nonlocal sup
        if sup:
            before = "".join(parts).rstrip()
            # "...cooling^(26)" is a citation: drop it. "10^(-3)", "s^(-1)" and "m^(2)" are powers: keep them.
            power = (before[-1:].isdigit() or re.fullmatch(r"[-–]\d", sup)
                     or (sup in ("2", "3", "4") and POWER_BASE.search(before)))
            if power or not CITATION.fullmatch(sup):
                parts.append("^(" + sup + ")")
            sup = ""

    for span in line["spans"]:
        text = span["text"]
        fix = SYMBOL_MAP.get(span["font"])
        if fix:
            text = "".join(fix.get(ch, ch) for ch in text)
        if span["flags"] & 1 and text.strip() and text.strip() not in PRIMES:   # flag 1 = superscript
            sup += text.strip()
            continue
        close_sup()
        parts.append(text)
    close_sup()
    return "".join(parts)


def block_text(block: dict) -> str:
    text = "\n".join(span_texts(line) for line in block["lines"])
    text = re.sub(r"\^\(\s*[◦∘°º˚]\s*\)", "°", text)                  # raised degree ^(◦) -> °
    text = re.sub(r"(?<=\d)(\s?)\^\([oO0]\)(?=\s?[CF]\b)", r"\1°", text)   # raised letter o or zero
    text = re.sub(r"[◦∘º˚](?=\s?[CF]\b)", "°", text)                  # ◦C -> °C
    text = re.sub(r"(?<=\d)(\s?)o(?=[CF]\b)", r"\1°", text)          # 45 oC
    text = re.sub(r"(\d\s?)[\x00-\x08\x0b-\x1f\ue000-\uf8ff\ufffd](\s?[CF]\b)", r"\1°\2", text)
    text = re.sub(r"[\x00-\x08\x0b-\x1f\ue000-\uf8ff]", "", text)    # leftover invisible characters
    return text.strip()


def font_size(block: dict) -> float:
    """The size most of the block's characters are printed in."""
    sizes = collections.Counter()
    for line in block["lines"]:
        for span in line["spans"]:
            sizes[round(span["size"], 1)] += len(span["text"])
    return sizes.most_common(1)[0][0]


def column_of(x0: float, x1: float, width: float, gap: float = 10) -> str:
    mid = width / 2
    if x1 <= mid + gap:
        return "left"
    if x0 >= mid - gap:
        return "right"
    return "full"


def reading_order(blocks: list[Block]) -> list[Block]:
    """Full-width blocks split the page into bands; inside a band, left column then right."""
    full = sorted((b for b in blocks if b.col == "full"), key=lambda b: b.bbox[1])
    out: list[Block] = []
    top = float("-inf")
    for divider in full + [None]:
        bottom = divider.bbox[1] if divider else float("inf")
        band = [b for b in blocks if b.col != "full" and top <= b.bbox[1] < bottom]
        out += sorted((b for b in band if b.col == "left"), key=lambda b: b.bbox[1])
        out += sorted((b for b in band if b.col == "right"), key=lambda b: b.bbox[1])
        if divider:
            out.append(divider)
            top = divider.bbox[1]
    return out


def _signature(text: str) -> str:
    """Header text with page numbers removed, so 'J. Power Sources 12 (2026) 4' repeats across pages."""
    return re.sub(r"\d+", "#", text.lower()).strip()[:80]


def remove_headers_footers(pages: list[list[Block]], heights: list[float]) -> list[list[Block]]:
    """Drop blocks in the top/bottom band that repeat on most pages, and bare page numbers.

    Repetition, not position alone, decides: body text that starts high on a page is kept.
    """
    def in_band(b: Block, h: float) -> bool:
        return b.bbox[1] < h * BAND or b.bbox[3] > h * (1 - BAND)

    counts = collections.Counter()
    for blocks, h in zip(pages, heights):
        counts.update({_signature(b.text) for b in blocks if in_band(b, h)})
    threshold = max(2, len(pages) // 2)
    repeated = {sig for sig, n in counts.items() if n >= threshold} if len(pages) >= 3 else set()

    cleaned = []
    for blocks, h in zip(pages, heights):
        cleaned.append([
            b for b in blocks
            if not (in_band(b, h) and (_signature(b.text) in repeated or re.fullmatch(r"\d{1,4}", b.text.strip())))
        ])
    return cleaned


def cut_references(pages: list[list[Block]]) -> list[list[Block]]:
    """Empty everything from the 'References' heading on (page count stays the same)."""
    for i, blocks in enumerate(pages):
        for j, b in enumerate(blocks):
            if REFERENCES.match(b.text):
                return pages[:i] + [blocks[:j]] + [[] for _ in pages[i + 1:]]
    return pages


def unknown_symbols(doc) -> dict[str, int]:
    """Hidden characters no SYMBOL_MAP entry handles, counted by font (for the quality warning)."""
    unknown: dict[str, int] = {}
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for s in line["spans"]:
                    if s["font"].startswith(MATH_FONTS):
                        continue
                    known = SYMBOL_MAP.get(s["font"], {})
                    for ch in s["text"]:
                        if (ord(ch) < 32 or 0xE000 <= ord(ch) <= 0xF8FF or ch == "\ufffd") and ch not in known:
                            unknown[s["font"]] = unknown.get(s["font"], 0) + 1
    return unknown


def parse_pdf(path: Path) -> ParsedPdf:
    import pymupdf                                     # optional dependency: pip install -e ".[rag]"

    with pymupdf.open(path) as doc:
        pages, heights = [], []
        for page in doc:
            width, height = page.rect.width, page.rect.height
            blocks = []
            for b in page.get_text("dict")["blocks"]:
                if b["type"] != 0:                     # 1 = image
                    continue
                text = block_text(b)
                if text:
                    x0, y0, x1, y1 = b["bbox"]
                    blocks.append(Block(text=text, bbox=(x0, y0, x1, y1), col=column_of(x0, x1, width),
                                        size=font_size(b)))
            pages.append(blocks)
            heights.append(height)
        unknown = {f: n for f, n in unknown_symbols(doc).items() if n > 5}

    pages = remove_headers_footers(pages, heights)
    pages = cut_references([reading_order(blocks) for blocks in pages])

    warnings = []
    total_chars = sum(len(b.text) for blocks in pages for b in blocks)
    needs_ocr = total_chars < MIN_CHARS_PER_PAGE * max(len(pages), 1)
    if needs_ocr:
        warnings.append("very little text: probably a scanned PDF that needs OCR")
    if unknown:
        warnings.append(f"unhandled hidden characters by font {unknown}: extend SYMBOL_MAP")
    all_text = " ".join(b.text for blocks in pages for b in blocks)
    bare = len(re.findall(r"\b\d+(?:\.\d+)?\s?C\b", all_text))
    if bare > 10 and "°" not in all_text:
        warnings.append(f"{bare} values like '45 C' but no degree signs: a symbol font may be unmapped")

    return ParsedPdf(
        pages=[ParsedPage(page_no=i, blocks=blocks) for i, blocks in enumerate(pages, start=1)],
        needs_ocr=needs_ocr,
        warnings=warnings,
    )
