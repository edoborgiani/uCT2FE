"""Command-line interface.

    uct2fe                       open the GUI
    uct2fe gui                   open the GUI
    uct2fe init config.json      write a config file with default values
    uct2fe run config.json [--set key=value ...]
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .config import Config


def _parse_override(text: str):
    key, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"Expected key=value, got '{text}'")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value  # plain string


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="uct2fe", description="µCT volume -> Abaqus FE model")
    p.add_argument("--version", action="version", version=f"uct2fe {__version__}")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("gui", help="open the graphical interface")

    pi = sub.add_parser("init", help="write a config file with default values")
    pi.add_argument("config")
    pi.add_argument("--input", help="input NRRD to put in the config")

    pr = sub.add_parser("run", help="run the pipeline from a config file")
    pr.add_argument("config")
    pr.add_argument(
        "--set", dest="overrides", action="append", default=[], type=_parse_override,
        metavar="KEY=VALUE", help='override a config value, e.g. --set downsample_factor=4 '
        '--set roi="[0,0,0,0,10,200]"',
    )

    args = p.parse_args(argv)

    if args.cmd in (None, "gui"):
        from .gui import main as gui_main

        gui_main()
        return 0

    if args.cmd == "init":
        cfg = Config(input_nrrd=args.input or "")
        cfg.save(args.config)
        print(f"Wrote {args.config}")
        return 0

    cfg = Config.load(args.config)
    data = cfg.to_dict()
    for key, value in args.overrides:
        if key not in data:
            p.error(f"unknown config key '{key}'")
        data[key] = value
    cfg = Config.from_dict(data)

    from .pipeline import run

    try:
        run(cfg)
    except Exception as exc:  # noqa: BLE001 - report cleanly on the console
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
