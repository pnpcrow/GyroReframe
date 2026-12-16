"""Bounded INSV Info-only cover metadata audit, using Python standard library only.

Usage: python research/tools/audit_lens_cover_metadata.py REPORT.json FILE.insv [...]
Uses the independently checked trailer locator in inspect_sample_metadata.py. No SDK,
video decoder, vendor library, serial number, or unrelated text is read into the report.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from pathlib import Path

from inspect_sample_metadata import fields, inspect


def audit(path: Path) -> dict:
    summary = inspect(path)
    record = next(r for r in summary["records"] if r["id"] == 1)
    if record["format"] != 1 or record["size"] > 4 * 1024 * 1024:
        raise ValueError("unsupported or oversized Info record")
    with path.open("rb") as source:
        source.seek(record["offset"])
        data = source.read(record["size"])
    if len(data) != record["size"]:
        raise ValueError("short Info read")
    decoded = fields(data)

    def one(tag: int):
        selected = [f for f in decoded if f["tag"] == tag]
        if len(selected) > 1:
            raise ValueError(f"ambiguous repeated Info field {tag}")
        return selected[0] if selected else None

    def raw_integer(tag: int):
        entry = one(tag)
        if entry is not None and entry["wire"] != 0:
            raise ValueError(f"Info field {tag} is not an integer")
        return entry["value"] if entry else None

    def text(tag: int):
        entry = one(tag)
        return entry["value"].decode("utf-8") if entry else None

    extension = one(145)
    entries = []
    if extension is not None:
        if extension["wire"] != 2 or len(extension["value"]) > 65536:
            raise ValueError("invalid field145 type/size")
        for group in fields(extension["value"]):
            if group["wire"] != 2:
                raise ValueError("field145 group is not nested bytes")
            name, doubles, integers = None, [], []
            for member in fields(group["value"]):
                tag, wire, value = member["tag"], member["wire"], member["value"]
                if tag == 1 and wire == 2:
                    if name is not None:
                        raise ValueError("duplicate profile name")
                    name = value.decode("utf-8")
                elif tag == 2 and wire == 1:
                    doubles.append(struct.unpack("<d", value)[0])
                elif tag == 2 and wire == 2:
                    if len(value) % 8:
                        raise ValueError("invalid packed coefficient length")
                    doubles.extend(v[0] for v in struct.iter_unpack("<d", value))
                elif tag == 2 and wire == 0:
                    integers.append(value)
                else:
                    raise ValueError(f"unexpected member in audited profile: {tag}/{wire}")
            if not all(math.isfinite(v) for v in doubles):
                raise ValueError("nonfinite profile value")
            entries.append({"group": group["tag"], "name": name,
                            "doubles": doubles, "integer_values": integers})
    return {
        "source_name": path.name, "source_size": path.stat().st_size,
        "camera": text(2), "firmware": text(3),
        "info_record_format": record["format"], "info_record_id": record["id"],
        "info_record_offset": record["offset"], "info_bytes_read": len(data),
        "total_probe_bytes_read": summary["bytes_read"] + len(data),
        "info_sha256": hashlib.sha256(data).hexdigest(),
        "raw_offset_state_tag68": raw_integer(68),
        "raw_guard_detection_tag104": raw_integer(104),
        "raw_lens_accessory_tag186": raw_integer(186),
        "field145_present": extension is not None,
        "field145_bytes": len(extension["value"]) if extension else None,
        "field145_sha256": hashlib.sha256(extension["value"]).hexdigest() if extension else None,
        "entries": entries,
        "factory_current_original_comparisons": summary["calibration_comparisons"],
    }


if __name__ == "__main__":
    target, *sources = map(Path, sys.argv[1:])
    if not sources:
        raise SystemExit("REPORT.json and at least one FILE.insv are required")
    report = {
        "audit_date": "2026-10-19",
        "operation": "bounded trailer/Info-record reads only; no video decoding or SDK libraries",
        "sources": [audit(path) for path in sources],
        "interpretation_provenance": {
            "source": "Schabo/orbis-reframe",
            "commit": "33dde5d8b9164f7a7c99de44d114d3cb41c7b1be",
            "polynomial_input": "angle in degrees (source interpretation, not derivable from numbers alone)",
            "polynomial_output": "sensor-height millimetres (source interpretation)",
            "application": "Orbis multiplies projected image radius by Paccessory(theta_deg)/Pbare(theta_deg), not inverse-angle composition",
            "fov_group2": "full FOV degrees",
            "group3": "preserved integer descriptors; not coefficients/FOV",
            "not_a_claim": "Payload is file-local optical-profile data, not independent measured calibration of this camera/cover and not proof which cover was physically used",
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(target), "sources": [
        {k: s[k] for k in ("source_name", "camera", "firmware", "field145_bytes", "field145_sha256", "total_probe_bytes_read")}
        for s in report["sources"]]}, indent=2))
