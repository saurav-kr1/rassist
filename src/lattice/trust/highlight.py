"""Save a copy of a PDF with the quotes marked in yellow, so a person can check them at a glance."""

from pathlib import Path

from lattice.ingest.normalise import match_key
from lattice.trust.quote import QuotePart


def _letters(text: str) -> str:
    """Letters and digits only: spacing, hyphens and symbols differ between a quote and the printed words."""
    return "".join(c for c in match_key(text) if c.isalnum())


def find_lines(page, text: str, *, last: bool = False) -> list:
    """One rectangle per printed line of `text` on a pymupdf page; [] if it can't be located.

    `last` takes the last match on the page instead of the first.
    """
    import pymupdf

    words, printed, owner = page.get_text("words"), "", []
    for n, word in enumerate(words):
        letters = _letters(word[4])
        printed += letters
        owner += [n] * len(letters)
    key = _letters(text)
    i = (printed.rfind(key) if last else printed.find(key)) if key else -1
    if i == -1:
        return []
    lines: dict[tuple, pymupdf.Rect] = {}
    for n in dict.fromkeys(owner[i:i + len(key)]):
        rect, line = pymupdf.Rect(words[n][:4]), words[n][5:7]        # (block, line) numbers
        lines[line] = lines[line] | rect if line in lines else rect
    return list(lines.values())


def highlight_quotes(pdf: Path, out: Path, quotes: list[tuple[str, list[QuotePart]]]) -> list[str]:
    """Write `out`, a copy of `pdf` with every (label, parts) marked. Returns the labels it couldn't fully mark."""
    import pymupdf

    missed = []
    with pymupdf.open(pdf) as doc:
        for label, parts in quotes:
            for n, part in enumerate(parts):
                page = doc[part.page_no - 1]
                # The first half of a split quote is at the bottom of its page.
                lines = find_lines(page, part.text, last=len(parts) > 1 and n == 0)
                if lines:
                    mark = page.add_highlight_annot(lines)
                    mark.set_info(title="Lattice", content=label)
                    mark.update()
                elif label not in missed:
                    missed.append(label)
        out.parent.mkdir(parents=True, exist_ok=True)
        unfinished = out.with_suffix(".part")                 # the browser may be reading the old copy
        doc.save(unfinished)
        unfinished.replace(out)
    return missed
