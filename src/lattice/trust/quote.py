"""Quote check: does the quoted sentence really exist, verbatim, on the cited page, and contain the value?

A sentence that runs onto the next page is on neither page in full, so it is looked up in the
document's bridge chunks. Either of its two pages is accepted, and both are reported.
"""

from pydantic import BaseModel

from lattice.ingest.models import PageText, page_label
from lattice.ingest.normalise import match_key, normalise
from lattice.store.db import Store
from lattice.trust.value import find_value

MIN_QUOTE_CHARS = 12


class QuotePart(BaseModel):
    page_no: int
    text: str                          # the exact characters in the PDF text


class QuoteCheck(BaseModel):
    passed: bool
    reason: str                        # "ok", "not found in paper", "wrong page", "value not in quote", ...
    found_page: int | None = None      # the page where the quote starts
    value_in_quote: bool | None = None
    raw_quote: str | None = None       # the exact characters in the PDF text that matched
    parts: list[QuotePart] = []        # the same, page by page (two parts if the quote crosses a page break)

    @property
    def printed(self) -> str:
        """The quote as the paper prints it, with line breaks and split words joined."""
        return normalise("\n".join(part.text for part in self.parts))[0]

    @property
    def page_label(self) -> str:
        return page_label([part.page_no for part in self.parts])


def _raw(p: PageText, start: int, end: int) -> QuotePart:
    """The exact PDF characters behind norm_text[start:end]."""
    last = min(end, len(p.norm_to_raw)) - 1
    return QuotePart(page_no=p.page_no, text=p.raw_text[p.norm_to_raw[start]: p.norm_to_raw[last] + 1])


def _find(store: Store, doc_id: str, key: str, page: int | None) -> list[QuotePart]:
    """Where the quote is printed: one part, or two when it runs over a page break. Stated page first."""
    pages = store.pages(doc_id)
    for p in sorted(pages, key=lambda p: p.page_no != page):
        i = p.norm_text.casefold().find(key)
        if i != -1:
            return [_raw(p, i, i + len(key))]

    by_no = {p.page_no: p for p in pages}
    for b in sorted(store.bridges(doc_id), key=lambda b: page not in b.pages):
        i = b.text.casefold().find(key)
        if i == -1:
            continue
        first, second = (by_no[n] for n in b.pages)
        cut = b.end - b.start                                  # where the first page's text stops
        if not b.text.startswith(first.norm_text[b.start:b.end]):
            cut -= 1                                           # its hyphen was removed: "tempera-" + "ture"
        rest = b.text[cut:i + len(key)].strip()
        j = second.norm_text.find(rest)
        if i < cut and rest and j != -1:
            return [_raw(first, b.start + i, b.end), _raw(second, j, j + len(rest))]
    return []


def check_quote(store: Store, doc_id: str, quote: str, *, value: str | None = None,
                page: int | None = None) -> QuoteCheck:
    key = match_key(quote)
    if len(key) < MIN_QUOTE_CHARS:
        return QuoteCheck(passed=False, reason="quote too short to verify")

    parts = _find(store, doc_id, key, page)
    if not parts:
        return QuoteCheck(passed=False, reason="quote not found in paper")
    pages = [part.page_no for part in parts]
    has_value = find_value(value, quote) is not None if value else None
    reason = "ok"
    if page is not None and page not in pages:
        reason = f"quote is on page {page_label(pages)}, not page {page}"
    elif has_value is False:
        reason = "value not in quote"
    return QuoteCheck(passed=reason == "ok", reason=reason, found_page=pages[0], value_in_quote=has_value,
                      raw_quote=" ".join(part.text for part in parts), parts=parts)
