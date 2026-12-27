import argparse
import io
import json
import logging
import zipfile
from pathlib import Path

from .config import Costs, Settings, preset
from .data import CSV, Archive, Yahoo, load
from .engine import run
from .lab import sensitivity, stress
from .report import bundle


def main():
    p = argparse.ArgumentParser(description="QUANTSTAT daily research runner")
    p.add_argument("--preset", default="Archive")
    p.add_argument("--csv", type=Path)
    p.add_argument("--settings", type=Path)
    p.add_argument("--groups", type=Path, help="JSON map of symbols to economic groups")
    p.add_argument("--benchmark")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--lab", action="store_true")
    p.add_argument("--validation-only", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/latest"))
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    source, groups = preset(args.preset)
    if args.groups:
        groups = json.loads(args.groups.read_text())
    for k in ["start", "end", "benchmark"]:
        if getattr(args, k) is not None:
            source[k] = getattr(args, k)
    india = source.pop("market") == "IN" or any(s.endswith(".NS") for s in groups)
    config = json.loads(args.settings.read_text()) if args.settings else {}
    config.setdefault("borrow_allowed", not india)
    c = Settings(costs=Costs(**config.pop("costs", {})), **config)
    if india and c.borrow_allowed:
        logging.getLogger(__name__).warning(
            "Indian borrow and all applicable charges are user-specified scenario assumptions."
        )
    provider = CSV(args.csv) if args.csv else (Archive() if args.preset == "Archive" else Yahoo())
    m = load(provider, groups, **source, refresh=args.refresh)
    v = run(m, c, "validation")
    scenarios = stress(m, c) if args.lab else None
    grid = sensitivity(m, c) if args.lab else None
    r = v if args.validation_only else run(m, c)
    output = bundle(m, r, None if args.validation_only else v, scenarios, grid)
    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(output)) as z:
        z.extractall(args.out)
    print(
        r.phase,
        {
            k: float(r.stats[k])
            for k in ["trades", "total_return", "sharpe", "max_drawdown", "costs"]
        },
    )
    print(args.out / "report.html")


if __name__ == "__main__":
    main()
