#!/usr/bin/env python3
"""Export the original dimensions and operator graphs before and after scaling."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def export(output):
    spec=importlib.util.spec_from_file_location('paper_reproduction', ROOT/'reproduce.py')
    driver=importlib.util.module_from_spec(spec); spec.loader.exec_module(driver)
    repo, _=driver.extract(output/'inputs')
    sys.path.insert(0, str(repo/'dycache/bf16/system700_sweep'))
    import planner
    from all_workloads import MODEL, Recorder
    rows=planner.source_rows()
    native_ops=[]; scaled=[]
    for row in rows:
        model=MODEL['ModelShape'](**row['model'])
        args=SimpleNamespace(seq_len=row['source_context'], attention_budget=row['source_budget'])
        graph=MODEL['compute_per_layer'](args, Recorder(), {}, model, row['source_batch'], row['method'], row['source_restore'])
        native_ops.extend(dict(workload_id=row['workload_id'], operator_index=i, **op) for i, op in enumerate(graph.items))
        scaled.append(dict(workload_id=row['workload_id'], **planner.scaled(row)))
    for name, value in [('native-workloads.json', rows), ('scaled-workloads.json', scaled)]:
        (output/name).write_text(json.dumps(value, indent=2)+'\n')
    with (output/'native-operators.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(native_ops[0])); writer.writeheader(); writer.writerows(native_ops)
    archived=json.loads((repo/'dycache/results/system_sweep_700mhz_20261007/source_plan.json').read_text())
    for row, expected, actual in zip(rows, archived['rows'], scaled):
        assert row == {k:v for k,v in expected.items() if k!='measurement_id'}
        assert planner.signature(actual) == expected['measurement_id']
    print('WORKLOAD_EXPORT_PASS',len(rows),'logical workloads;',len(native_ops),'native operators')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    export(args.output.resolve())
