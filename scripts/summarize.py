#!/usr/bin/env python3
"""Collect results/*/report.yaml into a Markdown table."""
import sys
from pathlib import Path

import yaml

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
rows = []
for report in sorted(root.glob("*/report.yaml")):
    r = yaml.safe_load(report.read_text())
    rows.append(r)
print("| World | Seed | Coverage | Home error [m] | Time [s] | Path [m] | Collisions | Success |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['world']} | {r['seed']} | {r['coverage']:.1%} | {r['distance_to_home_m']:.2f} | "
          f"{r['elapsed_s']:.0f} | {r['path_length_m']:.1f} | {r['collisions']} | {'yes' if r['success'] else 'no'} |")
if rows:
    n = len(rows)
    print(f"\n**{sum(r['success'] for r in rows)}/{n} successful**, mean coverage "
          f"{sum(r['coverage'] for r in rows) / n:.1%}, mean time {sum(r['elapsed_s'] for r in rows) / n:.0f} s")
