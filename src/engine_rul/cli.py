"""Command-line interface: `uv run rul <command>`."""

import argparse
from pathlib import Path

import pandas as pd

from . import maintenance as mx
from .data import DATASETS, DEFAULT_DATA_DIR, download, load_test, load_train
from .models import MODEL_NAMES, RULModel, evaluate


def cmd_download(args):
    files = download(Path(args.data_dir))
    print(f"Saved {len(files)} files to {args.data_dir}")


def _datasets(arg: str) -> list[str]:
    return list(DATASETS) if arg == "all" else [arg.upper()]


def cmd_train(args):
    for fd in _datasets(args.dataset):
        model = RULModel.train(load_train(fd), fd, args.model)
        print(f"{fd}: saved {model.save()}")


def cmd_evaluate(args):
    rows = []
    for fd in _datasets(args.dataset):
        test, true_rul = load_test(fd)
        rows.append(evaluate(RULModel.load(fd, args.model), test, true_rul))
    print(pd.DataFrame(rows).to_string(index=False))


def cmd_predict(args):
    fd = args.dataset.upper()
    model = RULModel.load(fd, args.model)
    test, _ = load_test(fd)
    if args.unit:
        test = test[test["unit"] == args.unit]
        if test.empty:
            raise SystemExit(f"No engine {args.unit} in {fd} test data")
    pred = model.predict_latest(test).round().astype(int)
    table = pd.DataFrame({"pred_RUL": pred, "status": pred.map(mx.status)}).sort_values("pred_RUL")
    print(table.head(args.top).to_string())


def cmd_report(_args):
    from .report import build_report

    build_report()


def main(argv=None):
    p = argparse.ArgumentParser(prog="rul", description="Turbofan engine RUL prediction")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("download", help="download the NASA C-MAPSS dataset")
    s.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    s.set_defaults(func=cmd_download)

    for name, func, help_ in [("train", cmd_train, "train and save models"),
                              ("evaluate", cmd_evaluate, "score saved models on the test set")]:
        s = sub.add_parser(name, help=help_)
        s.add_argument("--dataset", default="all", help="FD001..FD004 or all")
        s.add_argument("--model", default="random_forest", choices=MODEL_NAMES)
        s.set_defaults(func=func)

    s = sub.add_parser("predict", help="predicted RUL and maintenance status per engine")
    s.add_argument("--dataset", default="FD001")
    s.add_argument("--model", default="random_forest", choices=MODEL_NAMES)
    s.add_argument("--unit", type=int, help="a single engine number")
    s.add_argument("--top", type=int, default=15, help="rows to show (lowest RUL first)")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("report", help="run the full analysis and write reports/")
    s.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
