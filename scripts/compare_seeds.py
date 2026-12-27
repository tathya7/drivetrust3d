"""How much do trained heads move between training runs? Tabulates train_head.py runs over seeds.

    python scripts/compare_seeds.py --entry "error head" "head (tokens) + calibrator" outputs/head/vggt_nuscenes outputs/head/seeds/tokens_seed1 outputs/head/seeds/tokens_seed2 --entry "Trust3R" "head (evidential (Trust3R)) + calibrator" outputs/head/trust3r_nuscenes outputs/head/seeds/trust3r_seed1 outputs/head/seeds/trust3r_seed2 --diff "error head" "Trust3R" --out outputs/baselines/vggt_nuscenes_seeds

Each --entry is a label, a method as train_head.py names it in results.json, and one run
directory per seed. Runs of different entries are paired by position: the k-th run of one entry
against the k-th of another in --diff. A seed changes only the head's initial weights and the
order of its batches; the scenes each run trains, stops and calibrates on are the same. Runs whose
training settings differ are refused.

Per slice: each run's failure-detection AUROC, their mean and range. Overall: coverage and
calibration error of the 90% bound, its log width, and the failure rate of the pixels kept after
dropping the least trusted 50%. Per --diff: the difference on each seed, and how far the worst
run of the first entry is above the best run of the second.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.cache.clip_cache import git_state  # noqa: E402

SLICES = ("all", "moving objects", "night", "rain", "CAM_BACK", "40–80 m")
# train_head.py settings that shape a head; runs from before an option existed used its default
TRAINING_ARGS = {"config": None, "epochs": None, "patience": None, "scenes": None, "images_per_step": None,
                 "clips_per_block": None, "lr": None, "weight_decay": None, "train_share": "1.0",
                 "train_subset": "0", "ship": "False"}


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_run(run_dir: Path, method: str) -> dict:
    results = json.loads((resolve(run_dir) / "results.json").read_text())
    if method not in results["slices"]["all"]:
        raise SystemExit(f"{run_dir}: no method {method!r}; it has {list(results['slices']['all'])}")
    all_ = results["slices"]["all"][method]
    trained = results["meta"]["args"]
    if trained.get("heads_from", "None") != "None":  # a transfer: the heads' seed is their training run's
        trained = json.loads((resolve(trained["heads_from"]) / "results.json").read_text())["meta"]["args"]
    return {
        "dir": str(run_dir),
        "seed": int(trained["seed"]),
        "args": results["meta"]["args"],
        "pixels": results["meta"]["pixels"],
        "git": results["meta"]["git"],
        "auroc": {s: results["slices"][s][method]["auroc"] for s in SLICES if s in results["slices"]},
        "coverage90": all_["coverage90"],
        "ece": all_["ece"],
        "log_width90": all_["log_width90"],
        "failed_after_drop50": results["checks"]["drop"]["50%"].get(method),
    }


def check_same(runs: list[dict], label: str) -> None:
    """Refuse runs of one entry whose training settings differ (TRAINING_ARGS: not the seed, the
    output directory, the other heads trained alongside, or which run's heads a transfer applies)."""
    setting = lambda run, k: run["args"].get(k, TRAINING_ARGS[k])
    first = runs[0]
    for run in runs[1:]:
        changed = [k for k in TRAINING_ARGS if setting(run, k) != setting(first, k)]
        if changed:
            raise SystemExit(f"{label}: {run['dir']} differs from {first['dir']} in {sorted(changed)}")
        if run["pixels"] != first["pixels"]:
            raise SystemExit(f"{label}: {run['dir']} scores {run['pixels']} pixels, {first['dir']} {first['pixels']}")
    seeds = [r["seed"] for r in runs]
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"{label}: repeated seed in {seeds}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entry", nargs="+", action="append", required=True, metavar="LABEL METHOD RUN_DIR",
                   help="label, method name in results.json, then one run directory per seed")
    p.add_argument("--diff", nargs=2, action="append", default=[], metavar=("LABEL_A", "LABEL_B"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    entries = {}
    for entry in args.entry:
        if len(entry) < 3:
            raise SystemExit(f"--entry needs a label, a method and at least one run directory: {entry}")
        label, method, *dirs = entry
        runs = [load_run(Path(d), method) for d in dirs]
        check_same(runs, label)
        entries[label] = {"method": method, "runs": runs}
    pixels = {r["pixels"] for e in entries.values() for r in e["runs"]}
    if len(pixels) != 1:
        raise SystemExit(f"entries score different pixel sets: {sorted(pixels)}")
    slices = [s for s in SLICES if all(s in r["auroc"] for e in entries.values() for r in e["runs"])]

    lines = ["# Spread over training runs", "",
             "Each run scores every pixel with heads fitted on scenes it was not scored on (as in train_head.py). "
             "Runs differ only in seed: the head's initial weights and batch order. "
             "Mean over runs, their range, then each run in the order given."]
    summary = {}
    for label, e in entries.items():
        seeds = [r["seed"] for r in e["runs"]]
        lines += ["", f"## {label}", "", f"`{e['method']}`, seeds {', '.join(map(str, seeds))}", "",
                  "| | mean | range | " + " | ".join(f"seed {s}" for s in seeds) + " |",
                  "|---|---:|---:|" + "---:|" * len(seeds)]
        rows = {}
        for s in slices:
            rows[f"AUROC, {s}"] = [r["auroc"][s] for r in e["runs"]]
        rows["coverage of 90% bound"] = [r["coverage90"] for r in e["runs"]]
        rows["calibration error"] = [r["ece"] for r in e["runs"]]
        rows["log width of 90% bound"] = [r["log_width90"] for r in e["runs"]]
        if all(r["failed_after_drop50"] is not None for r in e["runs"]):
            rows["failed after dropping 50%"] = [r["failed_after_drop50"] for r in e["runs"]]
        summary[label] = {"method": e["method"], "seeds": seeds, "dirs": [r["dir"] for r in e["runs"]],
                          "git": [r["git"] for r in e["runs"]], "rows": rows}
        for name, vals in rows.items():
            pct = name.startswith(("coverage", "failed"))
            f = (lambda v: f"{100 * v:.2f}%") if pct else (lambda v: f"{v:.4f}")
            lines.append(f"| {name} | {f(np.mean(vals))} | {f(min(vals))} to {f(max(vals))} | "
                         + " | ".join(f(v) for v in vals) + " |")

    diffs = {}
    for a, b in args.diff:
        if a not in entries or b not in entries:
            raise SystemExit(f"--diff {a!r} {b!r}: unknown label; entries are {list(entries)}")
        ra, rb = entries[a]["runs"], entries[b]["runs"]
        if len(ra) != len(rb):
            raise SystemExit(f"--diff {a!r} {b!r}: {len(ra)} runs against {len(rb)}")
        lines += ["", f"## {a} minus {b}", "",
                  "Per seed: AUROC of the k-th run of each. Worst against best: the lowest run of the first "
                  "minus the highest run of the second.", "",
                  "| slice | mean | " + " | ".join(f"seed {x['seed']} vs {y['seed']}" for x, y in zip(ra, rb))
                  + " | worst against best | first ahead |",
                  "|---|---:|" + "---:|" * len(ra) + "---:|---:|"]
        rows = {}
        for s in slices:
            va, vb = [r["auroc"][s] for r in ra], [r["auroc"][s] for r in rb]
            d = [x - y for x, y in zip(va, vb)]
            rows[s] = {"per_seed": d, "mean": float(np.mean(d)), "worst_vs_best": min(va) - max(vb),
                       "first_ahead": int(sum(x > 0 for x in d))}
            lines.append(f"| {s} | {np.mean(d):+.4f} | " + " | ".join(f"{x:+.4f}" for x in d)
                         + f" | {min(va) - max(vb):+.4f} | {rows[s]['first_ahead']} of {len(d)} |")
        diffs[f"{a} minus {b}"] = rows

    out_dir = resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = "\n".join(lines) + "\n"
    (out_dir / "seeds.json").write_text(json.dumps({"meta": {"git": git_state(REPO_ROOT), "pixels": pixels.pop()},
                                                    "entries": summary, "diffs": diffs}, indent=1))
    (out_dir / "seeds.md").write_text(md)
    print(md)
    print(f"Wrote {out_dir / 'seeds.md'}")


if __name__ == "__main__":
    main()
