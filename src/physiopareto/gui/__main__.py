"""`physiopareto-gui [table] [options]`: start the app on this machine only, on a table if one is named.

The server listens on localhost and Streamlit's usage statistics are off, so a table that is
loaded never leaves the machine.
"""

import argparse
import json
import os
import socket
import sys
from pathlib import Path

EPILOG = """examples:
  physiopareto-gui labs.csv --describe
      print each column's kind, missing share, mean, SD and proposed role (no rows), and stop
  physiopareto-gui labs.csv --features glucose,insulin,crp --log insulin,crp --held-out sex,diabetes --k 3
      open the app on that table with those settings; everything can still be changed in the app

Without role options, continuous columns become features and binary / categorical ones are held out.
The command keeps running while the app is open (Ctrl+C stops it), so a script or an AI assistant
should start it in the background. The address of the app is printed.
"""


def _names(text: str) -> list[str]:
    return [c.strip() for c in text.split(",") if c.strip()]


def _free_port(first: int = 8501) -> int:
    """The first free port from `first` on, so a second app can run beside one that is open."""
    for port in range(first, first + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    sys.exit("no free port between %d and %d: name one with --port" % (first, first + 49))


def main() -> None:
    ap = argparse.ArgumentParser(prog="physiopareto-gui", description=__doc__.split("\n\n")[0], epilog=EPILOG,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", nargs="?", help="a csv / tsv / parquet / xlsx table to open (default: a simulated one)")
    ap.add_argument("--describe", action="store_true", help="print the columns and their proposed roles, and stop")
    names = dict(type=_names, metavar="A,B,...")
    ap.add_argument("--features", help="columns to fit", **names)
    ap.add_argument("--log", help="features to log1p-transform (default: the skewed ones)", **names)
    ap.add_argument("--held-out", help="columns not fitted, tested for enrichment", **names)
    ap.add_argument("--covariates", help="columns regressed out of every feature", **names)
    ap.add_argument("--group", metavar="A", help="participant id column, for repeated visits")
    ap.add_argument("--k", type=int, help="number of archetypes")
    ap.add_argument("--config", help="a config.json from the Export page; the other options go on top of it")
    ap.add_argument("--port", type=int, help="default: the first free one from 8501")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = ap.parse_args()
    try:
        from streamlit.web import cli as stcli
    except ImportError:
        sys.exit("the GUI needs streamlit: `uv sync --extra gui` (or `pip install physiopareto[gui]`)")
    from physiopareto.gui import pipeline as pl

    try:      # a wrong path or column name stops here, not in the browser
        cfg = json.loads(Path(args.config).expanduser().read_text()) if args.config else None
        cfg, profile = pl.start_config(cfg, args.table, features=args.features, log=args.log, held_out=args.held_out,
                                       covariates=args.covariates, group=args.group, k=args.k)
    except Exception as e:
        sys.exit("physiopareto-gui: %s" % e)
    if args.describe:
        print(pl.describe(cfg, profile))
        return
    os.environ["PHYSIOPARETO_GUI_CONFIG"] = json.dumps(cfg)
    port = args.port or _free_port()
    sys.argv = ["streamlit", "run", str(Path(__file__).with_name("app.py")),
                "--server.address=localhost", "--server.port=%d" % port,
                "--browser.gatherUsageStats=false", "--server.showEmailPrompt=false",
                "--server.fileWatcherType=none",
                "--server.headless=%s" % ("true" if args.no_browser else "false")]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
