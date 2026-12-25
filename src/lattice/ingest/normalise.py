"""Clean text for search and quote matching, keeping a map back to the raw text.

normalise(raw) returns (norm, norm_to_raw) where norm[i] came from raw[norm_to_raw[i]].
Quotes are matched on normalised text, then mapped back to the exact raw characters.
"""

import unicodedata

LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
CHAR_MAP = {
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
    "\u00ba": "\u00b0", "\u02da": "\u00b0",              # look-alikes of the degree sign
    "\u00ad": "",                                       # soft hyphen
}

SUPERSCRIPTS = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-"))      # "m²" -> "m^(2)", as pdf.py writes raised text


def normalise(raw: str) -> tuple[str, list[int]]:
    out: list[str] = []
    to_raw: list[int] = []

    def emit(text: str, i: int) -> None:
        for c in text:
            out.append(c)
            to_raw.append(i)

    i, n = 0, len(raw)
    while i < n:
        ch = raw[i]
        # "tempera-\nture" -> "temperature": hyphen at a line end followed by a lower-case letter
        if ch == "-" and out and out[-1].isalpha():
            j = i + 1
            while j < n and raw[j] in " \t":
                j += 1
            if j < n and raw[j] == "\n":
                j += 1
                while j < n and raw[j].isspace():
                    j += 1
                if j < n and raw[j].islower():
                    i = j
                    continue
        if ch in SUPERSCRIPTS:
            emit("^(", i)
            while i < n and raw[i] in SUPERSCRIPTS:
                emit(SUPERSCRIPTS[raw[i]], i)
                i += 1
            emit(")", i - 1)
            continue
        if ch in LIGATURES:
            emit(LIGATURES[ch], i)
        elif ch in CHAR_MAP:
            emit(CHAR_MAP[ch], i)
        elif ch.isspace():
            if out and out[-1] != " ":
                emit(" ", i)
        elif ord(ch) > 127:
            emit(unicodedata.normalize("NFKC", ch), i)  # e.g. full-width or compatibility forms
        else:
            emit(ch, i)
        i += 1

    if out and out[-1] == " ":
        out.pop()
        to_raw.pop()
    return "".join(out), to_raw


def match_key(text: str) -> str:
    """The form used to compare a quote with page text: normalised and case-folded."""
    return normalise(text)[0].casefold()
