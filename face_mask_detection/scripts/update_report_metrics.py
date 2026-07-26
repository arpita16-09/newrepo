#!/usr/bin/env python3
"""Fill report/REPORT.md metric tables from outputs/metrics/metrics_test.json."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    metrics_path = ROOT / "outputs" / "metrics" / "metrics_test.json"
    report_path = ROOT / "report" / "REPORT.md"
    metrics = json.loads(metrics_path.read_text())
    cls = metrics["classification"]
    det = metrics["detection"]

    cls_rows = "\n".join(
        f"| {name} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['support']} |"
        for name, r in cls["per_class"].items()
    )
    det_rows = "\n".join(
        f"| {name} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['ap']:.3f} | {r['support']} |"
        for name, r in det["per_class"].items()
    )
    block = f"""<!-- METRICS_TABLE_START -->
### Classification (held-out face crops)

| Metric | Value |
|--------|------:|
| Accuracy | {cls['accuracy']:.4f} |
| Macro Precision | {cls['macro_avg']['precision']:.4f} |
| Macro Recall | {cls['macro_avg']['recall']:.4f} |
| Macro F1 | {cls['macro_avg']['f1']:.4f} |

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
{cls_rows}

### Detection (YuNet + CNN, IoU=0.5)

| Metric | Value |
|--------|------:|
| mAP @ IoU=0.5 | {det['mAP@0.5']:.4f} |

| Class | Precision | Recall | F1 | AP | Support |
|-------|----------:|-------:|---:|---:|--------:|
{det_rows}
<!-- METRICS_TABLE_END -->"""

    text = report_path.read_text()
    text = re.sub(
        r"<!-- METRICS_TABLE_START -->.*?<!-- METRICS_TABLE_END -->",
        block,
        text,
        flags=re.S,
    )
    report_path.write_text(text)
    print(f"Updated {report_path}")


if __name__ == "__main__":
    main()
