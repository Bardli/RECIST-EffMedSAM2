"""Aggregate verified per-invocation CPU23 files, in frozen release row order."""
import argparse
import csv
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

from utils.cpu_report import CPU_COLUMNS, project


def collect(plan, dataset, root, dest):
    if dest.exists():
        raise FileExistsError(dest)
    groups = defaultdict(set)
    keys = []
    with plan.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['dataset'] == dataset:
                key = (r['source_sample_id'], r['mask_id'])
                keys.append(key)
                groups[r['input_task'], r['route']].add(key)
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Missing dataset or duplicate public lesion key")
    data = {}
    variants = set()
    for (task, route), expected in groups.items():
        folder = root / dataset / task / route
        timers = json.loads((folder / "report_timers.json").read_text())
        meta = timers["invocation"]
        if (meta.get("schema") != "tiny-cpu23-timing-v1" or meta.get("input_task") != task
                or meta.get("dataset") != dataset or meta.get("route") != route
                or {k[0] for k in expected} != {meta.get("source_sample_id")}
                or meta.get("retained_rows") != len(expected)
                or meta.get("executed_rows",0) < len(expected) or type(meta.get("sparse_label_io")) is not bool):
            raise ValueError(f"Foreign receipt for {task}/{route}")
        variants.add(meta["sparse_label_io"])
        if len(variants) != 1:
            raise ValueError("Cannot mix benchmark optimization modes")
        if not all(timers.get(k, {}).get("calls")==1 for k in
                   ("read_benchmark_roster", "write_cpu23_csv", "write_native_csv", "write_metrics_json")):
            raise ValueError(f"Missing strict timing receipt for {task}/{route}")
        with (folder / "results_cpu23.csv").open(newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != CPU_COLUMNS:
                raise ValueError("Bad header")
            found = set()
            triples = set()
            for r in reader:
                project(dict(r, peak_gpu_memory_mb='', gpu_memory_auc_mb_s=''))
                k = (r['case_id'], r['lesion_id'])
                if r["dataset"] != dataset or k not in expected or k in data:
                    raise ValueError(f"Unexpected or duplicate target in {task}: {k}")
                triples.add(tuple(r[col] for col in CPU_COLUMNS[-3:]))
                if len(triples) != 1:
                    raise ValueError("Inconsistent per-invocation four-phase values")
                found.add(k)
                data[k] = r
            if found != expected:
                raise ValueError(f"Missing target(s) for {task}/{route}")
    with tempfile.NamedTemporaryFile(mode='w',newline='',dir=dest.parent,delete=False) as f:
        tmp = Path(f.name)
        try:
            w = csv.DictWriter(f, CPU_COLUMNS, lineterminator='\n')
            w.writeheader()
            w.writerows(data[k] for k in keys)
            f.flush()
            os.link(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    return len(keys)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True, type=Path)
    p.add_argument('--dataset', required=True, choices=('EAY131','MerlinPlus','CancerVerse'))
    p.add_argument('--runs', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    print(collect(a.plan, a.dataset, a.runs, a.output))
