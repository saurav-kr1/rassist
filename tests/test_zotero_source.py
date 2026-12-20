import httpx

from lattice.ingest.sources import ZoteroSource


def item(key, **data):
    return {"key": key, "data": {"key": key, **data}}


def test_pagination_attachment_keys_and_skips(tmp_path):
    storage = tmp_path / "storage"
    for key in ("ATT1", "ATT2"):
        (storage / key).mkdir(parents=True)
        (storage / key / f"{key}.pdf").write_bytes(b"%PDF")

    notes = [item(f"N{i}", itemType="note", parentItem="P1") for i in range(99)]
    page1 = notes + [item("P1", itemType="journalArticle", title="LFP cooling", date="2024-05-01")]
    page2 = [
        item("ATT1", itemType="attachment", parentItem="P1", contentType="application/pdf",
             linkMode="imported_file", filename="ATT1.pdf", version=7, md5="abc"),
        item("ATT2", itemType="attachment", parentItem="P1", contentType="application/pdf",   # supplement
             linkMode="imported_file", filename="ATT2.pdf", version=8),
        item("WEB", itemType="attachment", parentItem="P1", contentType="application/pdf", linkMode="linked_url"),
        item("GONE", itemType="attachment", parentItem="P1", contentType="application/pdf",
             linkMode="imported_file", filename="missing.pdf"),
    ]
    seen = []

    def handler(request):
        seen.append(dict(request.url.params))
        start = int(request.url.params["start"])
        return httpx.Response(200, json=page1 if start == 0 else page2)

    source = ZoteroSource("http://zotero.test/api", storage, "COLL1", transport=httpx.MockTransport(handler))
    docs = source.documents()

    assert [s["start"] for s in seen] == ["0", "100"]                   # second page was fetched
    assert [d.doc_id for d in docs] == ["ATT1", "ATT2"]                  # both PDFs of one paper kept
    assert docs[0].title == "LFP cooling" and docs[0].year == 2024
    assert docs[0].parent_key == "P1" and docs[0].version == "7-abc"


def test_zotero_closed_gives_clear_error(tmp_path):
    def handler(request):
        raise httpx.ConnectError("refused")

    source = ZoteroSource("http://zotero.test/api", tmp_path, transport=httpx.MockTransport(handler))
    try:
        source.documents()
        assert False, "should raise"
    except Exception as error:
        assert "Zotero" in str(error)
