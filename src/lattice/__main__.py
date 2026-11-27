import argparse
import logging

from pydantic import SecretStr

from lattice import __version__
from lattice.config import get_settings
from lattice.log import setup_logging

logger = logging.getLogger(__name__)


def describe(value: object) -> str:
    if isinstance(value, SecretStr):
        return "set" if value.get_secret_value() else "not set"
    return "not set" if value in (None, "") else str(value)


def main() -> None:
    parser = argparse.ArgumentParser(prog="lattice", description="Evidence-matrix research assistant")
    parser.add_argument("--version", action="version", version=f"lattice {__version__}")
    parser.add_argument("--show-config", action="store_true", help="show which settings are set")
    parser.add_argument("--hello")
    args = parser.parse_args()

    if args.hello is not None:
        print(f"Hello,{args.hello}")
    else:
        print("Lattice is installed. Commands are coming on Day 3.")

    settings = get_settings()
    setup_logging(settings.log_level)
    logger.debug("Settings loaded")

    if args.show_config:
        for name, value in settings.model_dump().items():
            print(f"{name}: {describe(value)}")
        return

    print("Lattice is installed. Try: lattice --show-config")


if __name__ == "__main__":
    main()


