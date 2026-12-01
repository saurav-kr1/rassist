import argparse
import logging

from pydantic import SecretStr

from lattice import __version__
from lattice.adapters.openalex import search_openalex
from lattice.config import get_settings
from lattice.errors import SourceUnavailable
from lattice.log import setup_logging

logger = logging.getLogger(__name__)


def describe(value: object) -> str:
    if isinstance(value, SecretStr):
        return "set" if value.get_secret_value() else "not set"
    return "not set" if value in (None, "") else str(value)


def run_search(query: str, limit: int) -> None:
    try:
        papers = search_openalex(query, limit)
    except SourceUnavailable as error:
        print(f"Error: {error}")
        raise SystemExit(1)
    for number, paper in enumerate(papers, start=1):
        print(f"{number:>2}. {paper.title} ({paper.year or 'n.d.'})")
        print(f"    {paper.doi or 'no DOI'}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="lattice", description="Evidence-matrix research assistant")
    parser.add_argument("--version", action="version", version=f"lattice {__version__}")
    parser.add_argument("--show-config", action="store_true", help="show which settings are set")
    parser.add_argument("--hello", help="print a greeting")

    commands = parser.add_subparsers(dest="command")
    search_cmd = commands.add_parser("search", help="search OpenAlex for papers")
    search_cmd.add_argument("query", help="what to search for, in quotes")
    search_cmd.add_argument("--limit", type=int, default=10, help="number of results (1-100)")

    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level)
    logger.debug("Settings loaded")

    if args.command == "search":
        run_search(args.query, args.limit)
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