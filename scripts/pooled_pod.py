"""Compute one equal-case-weight instantaneous POD per prepared common-mask volume."""
import argparse
import json
import os
from pathlib import Path
import sys

# Bound BLAS oversubscription before importing NumPy; caller may override.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ptv_flow.pooled_pod import run_group, validate_group


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--volumes', nargs='+', type=float)
    parser.add_argument('--modes', type=int, default=100)
    parser.add_argument('--iterations', type=int, default=4)
    parser.add_argument('--oversampling', type=int, default=15)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    if plan.get('version') != 1 or plan.get('status') != 'ready_for_review':
        parser.error('Require a complete prepared common-mask plan')
    groups = plan['groups']
    if args.volumes:
        if not set(args.volumes) <= {g['distance_d'] for g in groups}:
            parser.error('Requested volume absent from plan')
        groups = [g for g in groups if g['distance_d'] in args.volumes]
    if args.output.exists():
        parser.error('Choose a new output root; existing outputs are protected')
    settings = dict(plan['settings'], modes=args.modes, iterations=args.iterations,
                    oversampling=args.oversampling, seed=args.seed)
    for group in groups:
        validate_group(group, settings)
    args.output.mkdir(parents=True)
    manifest = dict(status='running', plan=str(args.plan.resolve()), settings=settings, groups=[])
    path = args.output / 'manifest.json'
    (args.output / 'input_plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    try:
        for group in groups:
            row = dict(distance_d=group['distance_d'], status='running')
            manifest['groups'].append(row)
            path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
            try:
                row['summary'] = run_group(group, settings,
                    args.output / f'volume_{group["distance_d"]:g}D', args.scratch)
                row['status'] = 'complete'
            except Exception as exc:
                row.update(status='failed', error=str(exc))
                raise
        manifest['status'] = 'complete'
    except Exception:
        manifest['status'] = 'failed'
        raise
    finally:
        path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
