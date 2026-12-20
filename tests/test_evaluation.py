import json

from test_retrieve import build

from lattice.evaluation import evaluate, load_questions, markdown_table


def test_recall_and_mrr(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(json.dumps(q) for q in [
        {"question": "cycle life cycles", "doc_id": "a", "page": 2},
        {"question": "pack weight kg", "doc_id": "b", "page": 2},
        {"question": "something absent entirely", "doc_id": "b", "page": 9},
    ]), encoding="utf-8")
    result = evaluate(build(tmp_path), load_questions(path), mode="hybrid", k=5)
    assert result.n == 3 and abs(result.recall_at_k - 2 / 3) < 1e-9
    assert abs(result.mrr - 2 / 3) < 1e-9                   # both found at rank 1
    assert "| hybrid | 3 | 0.67 | 0.67 |" in markdown_table([result])
