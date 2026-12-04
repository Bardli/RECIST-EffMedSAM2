"""Fail-closed 20+3 CPU view of an otherwise unchanged native results.csv."""
import csv
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .csv_io import RESULT_COLUMNS
from .run_metrics import FIELDS

CPU_COLUMNS = [c for c in RESULT_COLUMNS if c not in ("peak_gpu_memory_mb", "gpu_memory_auc_mb_s")]


def project(row):
    if set(row) != set(RESULT_COLUMNS) or row["device"] != "cpu" or row["model_name"] != "EffMedSAM2":
        raise ValueError("Expected a native Tiny CPU row")
    result = {k: row[k] for k in CPU_COLUMNS}
    for k, value in result.items():
        if value is None or not str(value).strip():
            raise ValueError(f"Missing CPU field {k} for {row['case_id']}:{row['lesion_id']}")
        if k not in ("dataset", "case_id", "model_name", "device"):
            v = float(value)
            if not math.isfinite(v) or v < 0 or (k == "dice_score" and v > 1):
                raise ValueError(f"Invalid CPU field {k}: {value!r}")
    if int(row['lesion_id']) < 1 or any(float(row[k]) <= 0 for k in FIELDS):
        raise ValueError("Expected a positive lesion ID and measured CPU run time/peak/area")
    return result


def export_cpu_report(native, records, scope):
    native = Path(native)
    dest = native.with_name("results_cpu23.csv")
    expected = set()
    if len(records) != 1:
        raise ValueError("Expected one measured physical input per invocation")
    for r in records:
        if (r.get("status") != "ok" or not r.get("rows") or r.get("device") != "cpu"
                or r.get("model_name") != "EffMedSAM2"):
            raise ValueError("Failed or empty invocation; not publishing CPU23")
        if r["dataset"] != scope["dataset"] or r["case_id"] != Path(scope["input_name"]).stem:
            raise ValueError("Run does not belong to the selected physical input")
        target = scope["gt_voxels"]
        for lesion in r["rows"]:
            lid = str(lesion["gt_id"])
            if lid not in target:
                continue  # Non-cohort labels may exist in the same physical GT.
            if lesion.get("prediction_id") != lesion["gt_id"] or lesion.get("gt_voxels") != target[lid]:
                raise ValueError(f"Prediction ID or target GT voxel mismatch: {lid}")
            key = (r['dataset'], r['case_id'], str(lesion['gt_id']))
            if key in expected or lesion.get('recist_id') != lesion['gt_id'] or lesion.get('status') not in ('predicted','predicted_empty'):
                raise ValueError(f"Duplicate, unprompted or failed lesion {key}")
            expected.add(key)
    if {k[2] for k in expected} != set(target) or not expected:
        raise ValueError("Missing frozen target lesion(s)")
    seen = set()
    triples = {}
    with NamedTemporaryFile(dir=dest.parent, prefix=".cpu23-", mode='w', newline='', delete=False) as tmp:
        part = Path(tmp.name)
    try:
        with native.open(newline='') as src, part.open('w', newline='') as out:
            reader = csv.DictReader(src)
            if reader.fieldnames != RESULT_COLUMNS:
                raise ValueError("Native header differs from 22+3 schema")
            writer = csv.DictWriter(out, CPU_COLUMNS, lineterminator='\n')
            writer.writeheader()
            for r in reader:
                key = (r['dataset'], r['case_id'], r['lesion_id'])
                if key not in expected:
                    if key[:2] != (scope["dataset"], Path(scope["input_name"]).stem) or key[2] in target:
                        raise ValueError(f"Foreign native key {key}")
                    continue
                projected = project(r)
                if key in seen:
                    raise ValueError(f"Unexpected or duplicate native key {key}")
                seen.add(key)
                val = tuple(r[f] for f in FIELDS)
                if triples.setdefault(key[:2], val) != val:
                    raise ValueError(f"Inconsistent invocation metrics: {key[:2]}")
                projected["case_id"] = scope["source_sample_id"]
                writer.writerow(projected)  # copy strings: no precision or order change
        if seen != expected:
            raise ValueError(f"Missing native lesion(s): {len(expected - seen)}")
        os.link(part, dest)  # Publish atomically, never replace an existing successful report.
    finally:
        part.unlink(missing_ok=True)
    return dest


def read_scope(path, args, nodal):
    import json
    from .exemptions import _unique_keys
    r = json.loads(Path(path).read_text(), object_pairs_hook=_unique_keys)
    src = args.input_dir.resolve()
    if (r["dataset"] != args.dataset or r["input_name"] != src.name
            or r["route"] != ("nodal125" if nodal else "base")
            or not r["gt_voxels"] or not r["source_sample_id"]
            or any(str(int(k)) != k or int(k) <= 0 or type(v) is not int or v <= 0
                   for k, v in r["gt_voxels"].items())):
        raise ValueError("Dataset/input/route/target mismatch for benchmark scope")
    if r["dataset"] == "EAY131":
        if args.window_dir is None or not args.window_dir.is_file() or args.window_dir.resolve().name != r["window_name"]:
            raise ValueError("EAY requires the selected explicit reference window file")
    elif args.window_dir is not None:
        raise ValueError("Unexpected window twin for raw CT cohort")
    return r
