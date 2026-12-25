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

## In the browser

`lattice web` opens a page where you ask questions, choose columns (suggested or your own) and papers, fill the
table and read the marked PDFs. It is only reachable from this computer. The last results are kept in `data/out/web.json`.

## Commands

```
lattice index --folder data/papers        # or: lattice index --zotero [--collection KEY]
lattice docs                              # indexed documents and their ids
lattice retrieve "cycle life of LFP cells" --mode hybrid --rerank
lattice ask "Which cooling method kept LFP cells below 40 C?"
lattice columns "How does cooling affect ageing?" --add "Pack voltage [V]"   # choose the matrix columns
lattice extract --columns my              # fill them for every paper
lattice extract --doc <doc_id> --csv data/out/cells.csv
lattice eval eval/questions.jsonl         # recall@5 and MRR for each search mode
```

`lattice ask` and `lattice extract` also save a copy of each paper they quote in `data/out/highlighted/` with the quotes
marked in yellow. `ask` finds likely sentences with the fast reranker and shows only those the LLM has checked; checked answers are kept in `data/answers.json` for repeated questions. In `ask`, an answer also includes the sentences beside it that are about the question. A sentence that runs over a page break is cited as `4-5` and marked on both pages.

A cell holds every checked value the paper gives for the column, each with its condition and page(s). Values from a sentence
that cites another paper are marked, and listed last.

Re-running `lattice index` only processes new or changed PDFs and removes deleted ones.

## Layout

| Folder | Job |
| --- | --- |
| `ingest/` | sources (folder, Zotero), PDF parsing, normalisation with a map to raw text, sections, chunking, indexer |
| `store/` | SQLite (documents, pages, chunks, FTS5 keyword index) and LanceDB vectors |
| `retrieve/` | embeddings, hybrid search with Reciprocal Rank Fusion, reranking, per-cell retrieval |
| `llm/` | Ollama client and JSON output validated by pydantic |
| `answer/` | the exact sentences that answer a question |
| `matrix/` | columns and cell extraction |
| `web/` | the browser page and the small server behind it |
| `trust/` | quote, value, unit and fit checks; highlighted PDF copies |

## Evaluation file

One JSON object per line: the question, the document id (`lattice docs`) and the page
where the answer is printed. See `eval/questions.example.jsonl`.
