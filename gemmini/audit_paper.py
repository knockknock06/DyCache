#!/usr/bin/env python3
"""Run the original audit with manifests limited to the published experiment."""
import argparse
from pathlib import Path
import sys


# Patch the original audit's manifest list to the published evidence manifest and run it in-process.
def main():
    # Parse arguments: original repo snapshot, audit output directory, optional payload replay.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay-payloads', action='store_true')
    args = parser.parse_args()
    # Load the original audit source and swap its three campaign manifest paths for the published evidence manifest.
    source = args.repo.resolve() / 'dycache/bf16/system700_sweep/audit.py'
    text = source.read_text()
    before = """for manifest in [HERE.parent / 'system/handoff/archive_manifest.json',
                     HERE.parent / 'system700/handoff/evidence_sha256.json',
                     HERE / 'handoff/evidence_sha256.json']:"""
    after = "for manifest in [HERE / 'handoff/paper_evidence_sha256.json']:"
    assert text.count(before) == 1, 'Original audit changed; review the adapter'
    # Make the audit's sibling modules importable and pass it our arguments via sys.argv.
    sys.path.insert(0, str(source.parent))
    sys.argv = [str(source), '--output', str(args.output.resolve())]
    if args.replay_payloads:
        sys.argv.append('--replay-payloads')
    # Execute the patched audit as if it were __main__.
    namespace = {'__name__': '__main__', '__file__': str(source)}
    exec(compile(text.replace(before, after), str(source), 'exec'), namespace)


# Script entry point.
if __name__ == '__main__':
    main()
