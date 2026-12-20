# Lattice RAG engine

Reads PDFs (a folder or Zotero), indexes them once, and answers questions or fills
matrix cells with a value, a verbatim quote and its page.

## Install

```
pip install -e ".[dev,rag]"
ollama pull qwen2.5:3b          # or qwen2.5:7b with 16 GB RAM
```

The embedding model (bge-small, ~70 MB) and the reranker (~80 MB) download into
`data/models/` the first time a command needs them.

## Commands

```
lattice index --folder data/papers        # or: lattice index --zotero [--collection KEY]
lattice docs                              # indexed documents and their ids
lattice retrieve "cycle life of LFP cells" --mode hybrid --rerank
lattice ask "Which cooling method kept LFP cells below 40 C?"
lattice extract --doc <doc_id> --csv data/out/cells.csv
lattice eval eval/questions.jsonl         # recall@5 and MRR for each search mode
```

Re-running `lattice index` only processes new or changed PDFs and removes deleted ones.

## Layout

| Folder | Job |
| --- | --- |
| `ingest/` | sources (folder, Zotero), PDF parsing, normalisation with a map to raw text, sections, chunking, indexer |
| `store/` | SQLite (documents, pages, chunks, FTS5 keyword index) and LanceDB vectors |
| `retrieve/` | embeddings, hybrid search with Reciprocal Rank Fusion, reranking, per-cell retrieval |
| `llm/` | Ollama client and JSON output validated by pydantic |
| `answer/` | cited answer with a citation guard |
| `matrix/` | columns and cell extraction |
| `trust/` | verbatim quote check |

## Evaluation file

One JSON object per line: the question, the document id (`lattice docs`) and the page
where the answer is printed. See `eval/questions.example.jsonl`.
