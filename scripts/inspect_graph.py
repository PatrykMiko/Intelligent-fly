"""Kontrola osiągalności grafu i ról przed treningiem."""
import argparse
import json

from graphs.diagnostics import graph_report
from models import build_graph
from train.train import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="experiments/configs/rate_stable.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    report = graph_report(build_graph(cfg["model"].get("graph")), cfg["model"].get("inner_steps", 8))
    print(json.dumps(report, indent=2))
    if not report["all_legs_receive_both_inputs"]:
        raise SystemExit("Co najmniej jedna noga nie otrzymuje obu wejść w zadanym inner_steps")


if __name__ == "__main__":
    main()
