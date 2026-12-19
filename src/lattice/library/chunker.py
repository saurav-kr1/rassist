import re
import sys

import pymupdf

from lattice.library.extract import page_blocks

TARGET = 150      # aim for about this many words per chunk
MAX = 220         # never more than this


def words(text):
    return len(text.split())


def sentences(text):
    return re.split(r"(?<=[.!?])\s+", text)


def split_long(text):
    """Split a very long paragraph into pieces of at most MAX words, at sentence ends."""
    pieces, cur = [], []
    for s in sentences(text):
        if cur and words(" ".join(cur + [s])) > MAX:
            pieces.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def chunk_page(blocks, page_no):
    """Join one page's blocks into chunks of about TARGET words."""
    chunks, cur_text, cur_boxes, cur_words = [], [], [], 0

    def flush():
        nonlocal cur_text, cur_boxes, cur_words
        if cur_text:
            chunks.append({"text": " ".join(cur_text), "pages": [page_no],
                           "bboxes": cur_boxes, "bridge": False})
        cur_text, cur_boxes, cur_words = [], [], 0

    for b in blocks:
        pieces = split_long(b["text"]) if words(b["text"]) > MAX else [b["text"]]
        for piece in pieces:
            n = words(piece)
            if cur_text and cur_words + n > MAX:
                flush()
            cur_text.append(piece)
            cur_boxes.append((page_no, b["bbox"]))       # remember which page each box is on
            cur_words += n
            if cur_words >= TARGET:
                flush()
    flush()
    return chunks


def ends_mid_sentence(text):
    text = re.sub(r"(\^\([\d,\s–-]+\))+\s*$", "", text)   # drop trailing citation markers like ^(26) or ^(3,4)
    return not re.search(r"[.!?]\s*$", text)


def bridge_chunk(prev_blocks, next_blocks, page_no):
    """A chunk joining a sentence that runs from page_no onto page_no + 1, or None."""
    tail_block = next((b for b in reversed(prev_blocks[-3:]) if ends_mid_sentence(b["text"])), None)
    head_block = next((b for b in next_blocks[:3] if b["text"][:1].islower()), None)
    if not tail_block or not head_block:
        return None
    tail = " ".join(sentences(tail_block["text"])[-2:])     # last 2 sentences of page N
    head = " ".join(sentences(head_block["text"])[:2])      # first 2 sentences of page N+1
    if tail.endswith("-"):                                  # word split across pages: "tempera-" + "ture"
        text = tail[:-1] + head
    else:
        text = tail + " " + head
    return {"text": text, "pages": [page_no, page_no + 1],
            "bboxes": [(page_no, tail_block["bbox"]), (page_no + 1, head_block["bbox"])],
            "bridge": True}

def cut_references(pages):
    """Drop everything from the 'References' heading onwards."""
    for i, blocks in enumerate(pages):
        for j, b in enumerate(blocks):
            if re.fullmatch(r"(references|bibliography)", b["text"].strip().lower()):
                return pages[:i] + [blocks[:j]]       # keep pages before, and this page up to the heading
    return pages                                       # no heading found: keep everything

def chunk_paper(doc):
    """All chunks of a paper: normal chunks per page, plus bridge chunks at page breaks."""
    pages = cut_references([page_blocks(page) for page in doc])
    chunks = []
    for i, blocks in enumerate(pages, start=1):
        for j, c in enumerate(chunk_page(blocks, i)):
            c["id"] = f"p{i}:c{j}"
            chunks.append(c)
        if i < len(pages):
            b = bridge_chunk(blocks, pages[i], i)           # pages[i] is the NEXT page (list counts from 0)
            if b:
                b["id"] = f"p{i}-{i + 1}:bridge"
                chunks.append(b)
    return chunks


if __name__ == "__main__":
    doc = pymupdf.open(sys.argv[1])
    chunks = chunk_paper(doc)
    for c in chunks:
        tag = "BRIDGE" if c["bridge"] else "      "
        print(f"{c['id']:14s} {tag} {words(c['text']):3d} words | {c['text'][:70]}")
    bridges = [c for c in chunks if c["bridge"]]
    print(f"\n{len(chunks)} chunks ({len(bridges)} bridges) from {len(doc)} pages")
    for b in bridges:
        print(f"\n--- bridge {b['id']} ---\n{b['text']}")