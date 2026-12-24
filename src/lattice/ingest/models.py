"""Data passed between the ingestion steps: document -> parsed PDF -> page text -> chunks."""

from pathlib import Path

from pydantic import BaseModel

BBox = tuple[float, float, float, float]      # x0, y0, x1, y1 in PDF points


class Document(BaseModel):
    doc_id: str               # Zotero attachment key, or "f_<hash>" for a PDF in a folder
    path: Path
    title: str
    year: int | None = None
    source: str               # "folder" or "zotero"
    version: str              # changes whenever the file (or Zotero attachment) changes
    parent_key: str | None = None   # Zotero parent item, used later for write-back


class Block(BaseModel):
    text: str                 # extracted text, hidden symbols fixed, before normalisation
    bbox: BBox
    col: str                  # "left", "right" or "full" (spans both columns)
    size: float = 0           # main font size in points; 0 = unknown


class ParsedPage(BaseModel):
    page_no: int              # 1-based, as printed in PDF viewers
    blocks: list[Block]


class ParsedPdf(BaseModel):
    pages: list[ParsedPage]
    needs_ocr: bool = False
    warnings: list[str] = []


class Span(BaseModel):
    """Where one block sits inside its page's normalised text."""
    start: int
    end: int
    bbox: BBox
    section: str | None
    size: float = 0


class PageText(BaseModel):
    page_no: int
    raw_text: str
    norm_text: str
    norm_to_raw: list[int]    # norm_text[i] came from raw_text[norm_to_raw[i]]
    spans: list[Span]


class Chunk(BaseModel):
    chunk_id: str             # "<doc_id>:p<page>:c<n>", or "<doc_id>:p<page>:b" for a bridge to the next page
    doc_id: str
    page_no: int
    section: str | None
    start: int                # offsets into the page's norm_text (bridge: only the part on this page)
    end: int
    text: str
    n_tokens: int
    bboxes: list[BBox]

    @property
    def pages(self) -> list[int]:
        """The page the text is on, or both pages for a bridge."""
        return [self.page_no, self.page_no + 1] if self.chunk_id.endswith(":b") else [self.page_no]


def page_label(pages: list[int]) -> str:
    """[4] -> "4", [4, 5] -> "4-5"."""
    return "-".join(str(p) for p in pages)
