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

The button at the top right chooses the AI: three sizes of local model (Ollama), or Claude or OpenAI. Local is the default, and a
model that is missing can be downloaded there (Ollama itself must be installed). An
online AI costs money and gets the questions, column names, paper titles and sentences from the papers, so the page asks
first. Its key goes in `.env` (`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`). Every AI gets the same checks, and each table
says which AI filled it. The choice is kept in `data/out/ai.json` and is for the page only: the commands below always use Ollama
with `LLM_MODEL`. How accurate each AI is has not been measured yet.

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
that cites another paper are marked, and listed last. For words the LLM is asked twice, as it often stops after the
first of several, and code adds any group name printed in the sentences it read. These get the same checks. Values can still
be missed.

A number in another unit is also shown in the column's unit, such as `323 K` = 49.85 °C. Code does this (`trust/units.py`), and
leaves the value alone when it is unsure, for example whether 104 °F is a temperature or a difference.

On the page, a column of words can have groups, such as "Forced air" and "Immersion", so that papers using different words
for the same thing can be counted together. Code sorts the values that match a name, the LLM sorts the rest (only into a
name from the list, or none), and you can change any of them. A group is a label: the paper's own words stay beside it.

"Count the papers" then shows how many papers are in each group, or in each pair of groups from two columns, using code
only. A paper whose only values come from sentences citing other work is not counted. "None found" means Lattice did
not find it, not that it is missing from the papers.

The table can also show one row per group instead of one per paper, such as every cooling method with the temperatures
measured for it. Code places a value under a group only if its sentence names just that one, or if it is the only one found
in the paper (marked "please check"). The rest, such as "5 °C lower than liquid cooling", go to a "not clear" row, and you
can choose for them. No value is changed or read again.

Re-running `lattice index` only processes new or changed PDFs and removes deleted ones.

## Layout

| Folder | Job |
| --- | --- |
| `ingest/` | sources (folder, Zotero), PDF parsing, normalisation with a map to raw text, sections, chunking, indexer |
| `store/` | SQLite (documents, pages, chunks, FTS5 keyword index) and LanceDB vectors |
| `retrieve/` | embeddings, hybrid search with Reciprocal Rank Fusion, reranking, per-cell retrieval |
| `llm/` | Ollama, Claude and OpenAI clients, the choice between them, and JSON output validated by pydantic |
| `answer/` | the exact sentences that answer a question |
| `matrix/` | columns, cell extraction, groups, placing values under them, and counting papers |
| `web/` | the browser page and the small server behind it |
| `trust/` | quote, value, unit and fit checks; unit conversion; highlighted PDF copies |

## Evaluation file

One JSON object per line: the question, the document id (`lattice docs`) and the page
where the answer is printed. See `eval/questions.example.jsonl`.
