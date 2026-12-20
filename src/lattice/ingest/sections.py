"""Recognise section headings such as '2. Experimental' or 'RESULTS AND DISCUSSION'."""

import re

from lattice.ingest.normalise import normalise

SECTION_NAMES = {          # heading text (lower case) -> section label stored on chunks
    "abstract": "Abstract",
    "introduction": "Introduction",
    "background": "Introduction",
    "materials and methods": "Methods",
    "methods": "Methods",
    "methodology": "Methods",
    "experimental": "Methods",
    "experiments": "Methods",
    "experimental setup": "Methods",
    "experimental methods": "Methods",
    "experimental section": "Methods",
    "numerical model": "Methods",
    "model": "Methods",
    "results and discussion": "Results",
    "results": "Results",
    "discussion": "Discussion",
    "conclusions": "Conclusion",
    "conclusion": "Conclusion",
    "summary": "Conclusion",
    "acknowledgements": "Acknowledgements",
    "acknowledgments": "Acknowledgements",
    "appendix": "Appendix",
}
NUMBERING = re.compile(r"^(?:\d+(?:\.\d+)*|[IVX]+)[.)]?\s+")
MAX_HEADING_WORDS = 6


def section_of(text: str) -> str | None:
    """The section label if this block is a heading, else None."""
    clean = normalise(text)[0]
    lower = clean.lower()
    if lower.startswith("abstract"):                 # "Abstract" or "Abstract: The cells..."
        return "Abstract"
    if len(clean.split()) > MAX_HEADING_WORDS:
        return None
    name = NUMBERING.sub("", lower).strip(" .:")
    if name in SECTION_NAMES:
        return SECTION_NAMES[name]
    for key in sorted(SECTION_NAMES, key=len, reverse=True):   # "3. Results of the tests" -> Results
        if name.startswith(key + " ") and NUMBERING.match(lower):
            return SECTION_NAMES[key]
    return None
