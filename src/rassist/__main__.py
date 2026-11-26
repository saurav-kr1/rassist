import argparse

from rassist import __version__


def main() -> None:
    parser = argparse.ArgumentParser(prog="rassist", description="AI research assistant")
    parser.add_argument("--version", action="version", version=f"rassist {__version__}")
    parser.parse_args()
    print("rassist is installed. Commands are coming on Day 3.")


if __name__ == "__main__":
    main()