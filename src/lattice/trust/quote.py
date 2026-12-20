"""Quote check: does the quoted sentence really exist, verbatim, on the cited page, and contain the value?"""

import re

from pydantic import BaseModel

from lattice.ingest.normalise import match_key
from lattice.store.db import Store

MIN_QUOTE_CHARS = 12


class QuoteCheck(BaseModel):
    passed: bool
    reason: str                        # "ok", "not found in paper", "wrong page", "value not in quote", ...
    found_page: int | None = None
    value_in_quote: bool | None = None
    raw_quote: str | None = None       # the exact characters in the PDF text that matched


def numbers_in(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", text))  # "1,800" -> "1800"


def value_in(value: str, quote: str) -> bool:
    nums = numbers_in(value)
    if nums:
        in_quote = set(numbers_in(quote))
        return all(n in in_quote for n in nums)
    return match_key(value) in match_key(quote)


def check_quote(store: Store, doc_id: str, quote: str, *, value: str | None = None,
                page: int | None = None) -> QuoteCheck:
    key = match_key(quote)
    if len(key) < MIN_QUOTE_CHARS:
        return QuoteCheck(passed=False, reason="quote too short to verify")

    pages = store.pages(doc_id)
    pages.sort(key=lambda p: p.page_no != page)            # stated page first
    for p in pages:
        hay = p.norm_text.casefold()
        i = hay.find(key)
        if i == -1:
            continue
        raw = p.raw_text[p.norm_to_raw[i]: p.norm_to_raw[min(i + len(key), len(p.norm_to_raw)) - 1] + 1]
        has_value = value_in(value, quote) if value else None
        if page is not None and p.page_no != page:
            return QuoteCheck(passed=False, reason=f"quote is on page {p.page_no}, not page {page}",
                              found_page=p.page_no, value_in_quote=has_value, raw_quote=raw)
        if has_value is False:
            return QuoteCheck(passed=False, reason="value not in quote", found_page=p.page_no,
                              value_in_quote=False, raw_quote=raw)
        return QuoteCheck(passed=True, reason="ok", found_page=p.page_no, value_in_quote=has_value,
                          raw_quote=raw)
    return QuoteCheck(passed=False, reason="quote not found in paper")
