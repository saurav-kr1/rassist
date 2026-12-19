import collections
import json
import pathlib
import urllib.request

import pymupdf

API = "http://localhost:23119/api/users/0"
STORAGE = pathlib.Path.home() / "Zotero" / "storage"
items = json.loads(urllib.request.urlopen(f"{API}/collections/K2EWYU46/items?limit=100").read())
pdfs = [STORAGE / i["data"]["key"] / i["data"]["filename"] for i in items
        if i["data"].get("contentType") == "application/pdf"]

found = collections.Counter()
examples = {}
for path in pdfs:
    for page in pymupdf.open(path):
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                spans = line["spans"]
                for k, s in enumerate(spans):
                    for ch in s["text"]:
                        if ord(ch) < 32 or 0xE000 <= ord(ch) <= 0xF8FF:   # control or private-use character
                            key = (s["font"], repr(ch))
                            found[key] += 1
                            before = spans[k - 1]["text"][-15:] if k > 0 else ""
                            after = spans[k + 1]["text"][:15] if k + 1 < len(spans) else ""
                            examples.setdefault(key, f"{before}[?]{after}  ({path.name[:30]})")

for (font, ch), n in found.most_common():
    print(f"{font:20s} {ch:8s} x{n:4d}   e.g. {examples[(font, ch)]}")