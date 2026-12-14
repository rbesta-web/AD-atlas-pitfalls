"""Stage 4: tissue coupling index.

Stub: not yet implemented. See docs/PROTOCOL.md and docs/PLAN.md.

Three ridge models per subclass x gene x section; 5-fold CV over 200 um blocks;
extra held-out R^2 from neighbour views; per-donor index vs CPS.
"""
import argparse

from common import load_config


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="config/paths.yaml")
    p.add_argument("--params", default="config/params.yaml")
    args = p.parse_args()
    paths, params = load_config(args.config, args.params)
    raise NotImplementedError("04_coupling.py is a stub")


if __name__ == "__main__":
    main()
