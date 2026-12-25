"""Parsed blocks -> one normalised text per page, remembering where each block sits."""

from bisect import bisect_left

from lattice.ingest.models import PageText, ParsedPdf, Span
from lattice.ingest.normalise import normalise
from lattice.ingest.sections import section_of

BLOCK_SEP = "\n\n"


def build_pages(parsed: ParsedPdf) -> list[PageText]:
    pages, section = [], None
    for page in parsed.pages:
        raw_parts, raw_spans, pos = [], [], 0
        for block in page.blocks:
            section = section_of(block.text) or section       # a heading starts a new section
            raw_spans.append((pos, pos + len(block.text), block.bbox, section, block.size))
            raw_parts.append(block.text)
            pos += len(block.text) + len(BLOCK_SEP)
        raw = BLOCK_SEP.join(raw_parts)
        norm, to_raw = normalise(raw)

        spans = []
        for raw_start, raw_end, bbox, sec, size in raw_spans:
            start, end = bisect_left(to_raw, raw_start), bisect_left(to_raw, raw_end)
            if start < end:
                spans.append(Span(start=start, end=end, bbox=bbox, section=sec, size=size))
        pages.append(PageText(page_no=page.page_no, raw_text=raw, norm_text=norm,
                              norm_to_raw=to_raw, spans=spans))
    return pages
