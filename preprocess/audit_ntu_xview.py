"""Inspect NTU-60 X-View* by sequence, performer ID and setup ID.

Run after preprocessing NTU-60 and NTU-120. Only annotations.npz is read.
Exposure describes membership in the local valid NTU-120 pretraining mask.
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from ntu import TRAIN_SUBJECTS


def checked(data, masks, dataset):
    for key in ("names", *masks):
        if key not in data:
            raise ValueError(f"{dataset}: Missing field: {key}")
    names = data["names"]
    if names.ndim != 1 or names.dtype.kind != "U" or not len(names):
        raise ValueError("Expected a nonempty vector of NTU sequence names")
    ids = names.tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sequence ID")
    bounds = (17, 3, 40, 2, 60) if dataset == "ntu60" else (32, 3, 106, 2, 120)
    for name in ids:
        match = re.fullmatch(r"S([0-9]{3})C([0-9]{3})P([0-9]{3})R([0-9]{3})A([0-9]{3})", name)
        if match is None or not all(1 <= int(v) <= high for v, high in zip(match.groups(), bounds)):
            raise ValueError(f"{dataset}: Malformed NTU sequence ID: {name}")
    for key in masks:
        mask = data[key]
        if mask.shape != names.shape or mask.dtype != np.bool_:
            raise ValueError(f"Invalid mask: {key}")
    return set(ids)


def audit(a, b):
    """Return counts and rows for the valid NTU-60 X-View* test split."""
    small = checked(a, ("valid", "pretraining", "train_xview", "train_xsub"), "ntu60")
    large = checked(b, ("valid", "pretraining", "train_xsub", "train_xset"), "ntu120")
    if small - large:
        raise ValueError(f"NTU-60 ID missing from NTU-120: {min(small - large)}")
    camera = np.array([n[4:8] == "C001" for n in a["names"]])
    for dataset, data in (("ntu60", a), ("ntu120", b)):
        subjects = np.array([int(n[9:12]) for n in data["names"]])
        if not np.array_equal(np.isin(subjects, TRAIN_SUBJECTS), data["train_xsub"]):
            raise ValueError(f"{dataset}: X-Sub mask disagrees with performer IDs")
    even_setup = np.array([int(n[1:4]) % 2 == 0 for n in b["names"]])
    if not np.array_equal(even_setup, b["train_xset"]):
        raise ValueError("X-Set mask disagrees with setup IDs")
    if not np.array_equal(camera, ~a["train_xview"]):
        raise ValueError("X-View mask disagrees with camera IDs")
    if not np.array_equal(b["pretraining"], b["train_xsub"] & b["train_xset"]):
        raise ValueError("NTU-120 pretraining mask disagrees with X-Sub and X-Set")
    assigned = set(b["names"][b["pretraining"]].tolist())
    mismatch = set(a["names"][a["pretraining"]].tolist()) ^ (small & assigned)
    if mismatch:
        raise ValueError(f"Pretraining assignment differs for {len(mismatch)} IDs, e.g. {min(mismatch)}")
    pre = set(b["names"][b["valid"] & b["pretraining"]].tolist())
    candidates = camera & a["valid"]
    test = candidates & ~a["pretraining"]
    overlap = pre.intersection(a["names"][test].tolist())
    if overlap:
        raise ValueError(f"Unexpected test/pretraining overlap: {min(overlap)}")
    people = {n[8:12] for n in pre}
    setups = {n[:4] for n in pre}
    rows = []
    for i in np.flatnonzero(test):
        n = str(a["names"][i])
        rows.append((n, n[8:12] in people, n[:4] in setups, bool(a["train_xsub"][i])))
    counts = Counter((p, s) for _, p, s, _ in rows)
    # Compare performer exposure within the same action and setup.
    cells = [
        {(n[:4], n[-4:]) for n, p, s, _ in rows if not s and p == seen}
        for seen in (False, True)
    ]
    shared = cells[0] & cells[1]
    report = {
        "shared_setup_action_cells": len(shared),
        "shared_setups": len({k[0] for k in shared}),
        "shared_actions": len({k[1] for k in shared}),
        "clips_in_shared_cells": sum((n[:4], n[-4:]) in shared for n, *_ in rows),
        "ntu120_pretraining": len(pre),
        "camera1_candidates": int(candidates.sum()),
        "excluded_by_mask": int((candidates & a["pretraining"]).sum()),
        "excluded_but_not_valid_pretraining": len(set(a["names"][candidates & a["pretraining"]].tolist()) - pre),
        "xview_star": len(rows),
        "exact_id_overlap": len(overlap),
        "xsub_train_but_performer_absent": sum(t and not p for _, p, _, t in rows),
        "groups": {
            f"performer_{int(p)}_setup_{int(s)}": counts[p, s]
            for p in (True, False) for s in (True, False)
        },
    }
    return report, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--csv", type=Path, help="Optional new file for per-ID flags")
    args = parser.parse_args()

    def load(dataset):
        with np.load(args.data_root / dataset / "annotations.npz", allow_pickle=False) as f:
            return dict(f)

    report, rows = audit(load("ntu60"), load("ntu120"))
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("name", "performer_in_pretraining", "setup_in_pretraining", "xsub_train"))
            writer.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
