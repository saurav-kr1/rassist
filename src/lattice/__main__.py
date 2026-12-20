import argparse
import logging
import time
from pathlib import Path

from pydantic import SecretStr

from lattice import __version__, cli_rag
from lattice.adapters.openalex import search_openalex
from lattice.config import get_settings
from lattice.errors import LLMUnavailable, SourceUnavailable
from lattice.log import setup_logging
from lattice.net.cache import get_cache
from lattice.llm.ollama import OllamaLLM

logger = logging.getLogger(__name__)


def describe(value: object) -> str:
    if isinstance(value, SecretStr):
        return "set" if value.get_secret_value() else "not set"
    return "not set" if value in (None, "") else str(value)


def run_search(
    query: str,
    limit: int,
    *,
    year_from: int | None = None,
    use_cache: bool = True,
) -> None:
    started = time.perf_counter()
    try:
        papers = search_openalex(query, limit, year_from=year_from, use_cache=use_cache)
    except SourceUnavailable as error:
        print(f"Error: {error}")
        raise SystemExit(1)
    elapsed = time.perf_counter() - started

    for number, paper in enumerate(papers, start=1):
        print(f"{number:>2}. {paper.title} ({paper.year or 'n.d.'})")
        print(f"    {paper.doi or 'no DOI'}")
    print(f"\n{len(papers)} results in {elapsed:.2f} s")


def run_cache_clear() -> None:
    removed = get_cache().clear()
    print(f"Cleared {removed} cached responses")


def run_llm(question: str, context_file: str | None, temperature: float) -> None:
    if context_file:
        context = Path(context_file).read_text(encoding="utf-8")
        prompt = (
            "Answer the question using only the text below.\n\n"
            f"Text:\n{context}\n\n"
            f"Question: {question}"
        )
    else:
        prompt = question

    try:
        with OllamaLLM() as llm:
            reply = llm.generate(prompt, temperature=temperature)
    except LLMUnavailable as error:
        print(f"Error: {error}")
        raise SystemExit(1)

    print(reply.text)
    print(
        f"\n[{llm.model} | read {reply.prompt_tokens} tokens, "
        f"wrote {reply.output_tokens} tokens | {reply.seconds:.1f} s]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="lattice", description="Evidence-matrix research assistant")
    parser.add_argument("--version", action="version", version=f"lattice {__version__}")
    parser.add_argument("--show-config", action="store_true", help="show which settings are set")
    parser.add_argument("--hello", help="print a greeting")

    commands = parser.add_subparsers(dest="command")

    search_cmd = commands.add_parser("search", help="search OpenAlex for papers")
    search_cmd.add_argument("query", help="what to search for, in quotes")
    search_cmd.add_argument("--limit", type=int, default=10, help="number of results (1-100)")
    search_cmd.add_argument("--year-from", type=int, help="only papers published in or after this year")
    search_cmd.add_argument("--no-cache", action="store_true", help="skip the cache and always ask OpenAlex")

    commands.add_parser("cache-clear", help="delete all cached API responses")

    llm_cmd = commands.add_parser("llm", help="ask the language model directly")
    llm_cmd.add_argument("question", help="your question, in quotes")
    llm_cmd.add_argument("--context", help="a text file the model must answer from")
    llm_cmd.add_argument("--temperature", type=float, default=0.0, help="0 = steady, 1 = creative")

    cli_rag.add_commands(commands)

    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level)
    logger.debug("Settings loaded")

    if args.command == "search":
        run_search(args.query, args.limit, year_from=args.year_from, use_cache=not args.no_cache)
        return

    if args.command in cli_rag.COMMANDS:
        cli_rag.run(args, settings)
        return

    if args.command == "llm":
        run_llm(args.question, args.context, args.temperature)
        return

    if args.command == "cache-clear":
        run_cache_clear()
        return

    if args.show_config:
        for name, value in settings.model_dump().items():
            print(f"{name}: {describe(value)}")
        return

    if args.hello is not None:
        print(f"Hello, {args.hello}")
        return

    print("Lattice is installed. Try: lattice search \"battery thermal management\"")


if __name__ == "__main__":
    main()
