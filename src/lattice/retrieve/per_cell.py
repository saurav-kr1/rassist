"""Per-cell retrieval: the passages inside ONE paper that can fill ONE column."""

from lattice.matrix.schema import Column
from lattice.retrieve.hybrid import Hit, Retriever


def column_query(column: Column) -> str:
    """The column's name and description are the search query (plus the unit, which papers print)."""
    query = f"{column.name}. {column.description}"
    return f"{query} ({column.unit})" if column.unit else query


def find_evidence(retriever: Retriever, doc_id: str, column: Column, *, k: int = 5,
                  rerank: bool = True) -> list[Hit]:
    return retriever.search(column_query(column), k=k, mode="hybrid", rerank=rerank, doc_id=doc_id)
