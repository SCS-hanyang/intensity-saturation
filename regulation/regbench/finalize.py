"""Verify all image hashes and build a 50,000-row manifest after sharded generation."""

import argparse
from .io import finalize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    a = p.parse_args()
    finalize(a.run)


if __name__ == "__main__":
    main()
