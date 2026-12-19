import re
import sys

import pymupdf

LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}
PRIMES = {"′", "″", "'", "°"}       # never wrap these as superscripts
SYMBOL_MAP = {                       # font name -> {hidden code: real character}
    "AdvPSSym":   {"\x03": "°", "\x02": "©"},
    "AdvP4C4E74": {"\x01": "°", "\x02": "·"},
}

def block_text(block):
    """Text of one block, with superscripts as ^(...) and clean spacing."""
    lines = []
    for line in block["lines"]:
        parts, sup = [], ""
        for span in line["spans"]:
            t = span["text"]
            font_map = SYMBOL_MAP.get(span["font"])
            if font_map:                                     # this font hides symbols: translate them
                t = "".join(font_map.get(ch, ch) for ch in t)
            if span["flags"] & 1 and t.strip() and t.strip() not in PRIMES:
                sup += t.strip()                             # collect superscript pieces
                continue
            if sup:
                parts.append("^(" + sup + ")")
                sup = ""
            parts.append(t)
        if sup:
            parts.append("^(" + sup + ")")
        lines.append("".join(parts))

   
    text = "\n".join(lines)
    for lig, plain in LIGATURES.items():
        text = text.replace(lig, plain)              # "ﬁ" -> "fi"
    text = re.sub(r"-\n([a-z])", r"\1", text)        # "tempera-\nture" -> "temperature"
    text = re.sub(r"\^\(\s*[◦∘°]\s*\)", "°", text)   # raised degree "^(◦)" -> "°"
    text = re.sub(r"[◦∘](?=\s?[CF]\b)", "°", text)   # "◦C" or "∘ C" -> "°C"
    text = re.sub(r"(\d\s?)[\x00-\x08\x0b-\x1f\ue000-\uf8ff](\s?[CF]\b)", r"\1°\2", text)   # unknown symbol between a number and C/F -> °
    text = re.sub(r"[\x00-\x08\x0b-\x1f]", "", text) # leftover invisible control characters
    text = re.sub(r"[\ue000-\uf8ff]", "", text)      # private-use characters (equation bracket pieces)
    text = re.sub(r"\s+", " ", text)                 # all whitespace -> single spaces
    return text.strip()


def page_blocks(page, margin=0.07, gap=10):
    """Text blocks of one page, labelled left/right/full, in reading order."""
    W, H = page.rect.width, page.rect.height
    mid = W / 2
    blocks = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:                           # 1 = image, skip it
            continue
        x0, y0, x1, y1 = b["bbox"]
        if y0 < H * margin or y0 > H * (1 - margin):  # header or footer 
            continue
        text = block_text(b)
        if not text:
            continue
        if x1 <= mid + gap:
            col = "left"
        elif x0 >= mid - gap:
            col = "right"
        else:
            col = "full"
        blocks.append({"text": text, "bbox": (x0, y0, x1, y1), "col": col})
    return reading_order(blocks)


def reading_order(blocks):
    """Full-width blocks split the page into bands; in each band, left column then right."""
    full = sorted((b for b in blocks if b["col"] == "full"), key=lambda b: b["bbox"][1])
    out, top = [], float("-inf")
    for f in full + [None]:                          # None = the band below the last divider
        bottom = f["bbox"][1] if f else float("inf")
        band = [b for b in blocks if b["col"] != "full" and top <= b["bbox"][1] < bottom]
        out += sorted((b for b in band if b["col"] == "left"), key=lambda b: b["bbox"][1])
        out += sorted((b for b in band if b["col"] == "right"), key=lambda b: b["bbox"][1])
        if f:
            out.append(f)
            top = f["bbox"][1]
    return out


if __name__ == "__main__":
    doc = pymupdf.open(sys.argv[1])
    page_no = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    for b in page_blocks(doc[page_no - 1]):
        print(f"[{b['col']:5s}] y0={b['bbox'][1]:6.1f} | {b['text'][:90]}")