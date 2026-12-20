"""Where documents come from: a folder of PDFs, or the Zotero desktop library."""

import hashlib
import logging
import re
from pathlib import Path
from typing import Protocol

import httpx

from lattice.errors import SourceUnavailable
from lattice.ingest.models import Document

logger = logging.getLogger(__name__)


class DocumentSource(Protocol):
    name: str

    def documents(self) -> list[Document]: ...


class FolderSource:
    """Every PDF under a folder. Good for learning and for papers not in Zotero."""

    name = "folder"

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    def documents(self) -> list[Document]:
        if not self.folder.is_dir():
            raise SourceUnavailable(f"Folder not found: {self.folder}")
        docs = []
        for path in sorted(self.folder.rglob("*")):
            if path.suffix.lower() != ".pdf" or not path.is_file():
                continue
            rel = path.relative_to(self.folder).as_posix()
            stat = path.stat()
            docs.append(Document(
                doc_id="f_" + hashlib.sha1(rel.encode()).hexdigest()[:10],
                path=path,
                title=path.stem.replace("_", " "),
                source=self.name,
                version=f"{stat.st_size}-{stat.st_mtime_ns}",
            ))
        return docs


class ZoteroSource:
    """PDF attachments from Zotero desktop, read through its local API (localhost:23119).

    One Document per PDF attachment, keyed by the attachment key, so a paper with
    two PDFs (main text + supplement) gives two documents, and Zotero deep links
    (zotero://open-pdf/library/items/<attachment key>?page=N) work directly.
    """

    name = "zotero"
    PAGE = 100                       # the API returns at most 100 items per request

    def __init__(
        self,
        base_url: str,
        storage: Path,
        collection: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.storage = Path(storage)
        self.collection = collection
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=20.0, transport=transport)

    def _get_all(self, path: str) -> list[dict]:
        items, start = [], 0
        while True:
            try:
                response = self._http.get(path, params={"format": "json", "limit": self.PAGE, "start": start})
            except httpx.TransportError as error:
                raise SourceUnavailable(
                    "Can't reach Zotero. Open Zotero and enable the local API "
                    "(Settings > Advanced > Allow other applications to communicate with Zotero)."
                ) from error
            if response.status_code != 200:
                raise SourceUnavailable(f"Zotero local API returned HTTP {response.status_code} for {path}")
            batch = response.json()
            items += batch
            if len(batch) < self.PAGE:          # last page
                return items
            start += self.PAGE

    def documents(self) -> list[Document]:
        root = f"/users/0/collections/{self.collection}/items" if self.collection else "/users/0/items"
        items = [i["data"] for i in self._get_all(root)]
        parents = {d["key"]: d for d in items if d.get("itemType") not in ("attachment", "note", "annotation")}
        attachments = [d for d in items if d.get("itemType") == "attachment"]

        # Some Zotero versions list only top-level items for a collection: fetch missing children.
        have_children = {a.get("parentItem") for a in attachments}
        for key in parents.keys() - have_children:
            children = [i["data"] for i in self._get_all(f"/users/0/items/{key}/children")]
            attachments += [c for c in children if c.get("itemType") == "attachment"]

        docs = []
        for att in attachments:
            if att.get("contentType") != "application/pdf":
                continue
            path = self._file_path(att)
            if path is None or not path.is_file():
                logger.warning("Skipping attachment %s: PDF file not found (%s)", att["key"], path)
                continue
            parent = parents.get(att.get("parentItem"), {})
            year = re.search(r"\d{4}", parent.get("date", ""))
            docs.append(Document(
                doc_id=att["key"],
                path=path,
                title=parent.get("title") or att.get("title") or path.stem,
                year=int(year.group()) if year else None,
                source=self.name,
                version=f"{att.get('version', 0)}-{att.get('md5') or att.get('mtime') or ''}",
                parent_key=att.get("parentItem"),
            ))
        return docs

    def _file_path(self, att: dict) -> Path | None:
        mode = att.get("linkMode")
        if mode in ("imported_file", "imported_url") and att.get("filename"):
            return self.storage / att["key"] / att["filename"]
        if mode == "linked_file" and att.get("path") and not att["path"].startswith("attachments:"):
            return Path(att["path"])
        return None                       # web links and relative linked files are not supported
