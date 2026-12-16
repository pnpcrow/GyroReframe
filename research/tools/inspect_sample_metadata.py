"""Read only a local INSV trailer and info protobuf; never load the video payload.

Independent research helper. Reports redact the serial field and unknown text.
Usage: python research/tools/inspect_sample_metadata.py FILE REPORT.json
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

MAGIC = b"8db42d694ccc418790edff439fe026bf"
MAX_INFO = 4 * 1024 * 1024
MAX_INDEX = 1024 * 1024


def varint(data: bytes, at: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if at >= len(data):
            raise ValueError("truncated protobuf varint")
        byte = data[at]
        at += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, at
    raise ValueError("oversized protobuf varint")


def fields(data: bytes) -> list[dict]:
    out = []
    at = 0
    while at < len(data):
        key, at = varint(data, at)
        tag, wire = key >> 3, key & 7
        if not tag:
            raise ValueError("protobuf field zero")
        if wire == 0:
            value, at = varint(data, at)
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            if at + size > len(data):
                raise ValueError("truncated fixed protobuf field")
            value = data[at:at + size]
            at += size
        elif wire == 2:
            size, at = varint(data, at)
            if at + size > len(data):
                raise ValueError("truncated protobuf payload")
            value = data[at:at + size]
            at += size
        else:
            raise ValueError(f"unsupported protobuf wire {wire}")
        out.append({"tag": tag, "wire": wire, "value": value})
    return out


def inspect(path: Path) -> dict:
    n = path.stat().st_size
    read_total = 0
    with path.open("rb") as src:
        def read(at: int, length: int) -> bytes:
            nonlocal read_total
            if at < 0 or length < 0 or at + length > n:
                raise ValueError("read outside file")
            src.seek(at)
            data = src.read(length)
            if len(data) != length:
                raise ValueError("short read")
            read_total += length
            return data

        footer = read(n - 72, 72)
        if footer[-32:] != MAGIC:
            raise ValueError("missing INSV magic")
        trailer_size, version = struct.unpack_from("<II", footer, 32)
        start = n - trailer_size
        if not 0 <= start < n - 72:
            raise ValueError("invalid trailer size")
        fmt, rid, size = struct.unpack("<BBI", read(n - 78, 6))
        records = []
        indexed = rid == 0
        if indexed:
            if size > MAX_INDEX or size % 10:
                raise ValueError("invalid or too large index")
            index_at = n - 78 - size
            index = read(index_at, size)
            for at in range(0, len(index), 10):
                rid, fmt, rsize, rel = struct.unpack_from("<BBII", index, at)
                if rsize:
                    abs_at = start + rel
                    if abs_at + rsize > index_at:
                        raise ValueError("record extends into index")
                    records.append({"id": rid, "format": fmt, "size": rsize, "offset": abs_at})
        else:
            end = n - 72
            while end > start:
                fmt, rid, rsize = struct.unpack("<BBI", read(end - 6, 6))
                abs_at = end - 6 - rsize
                if abs_at < start:
                    raise ValueError("noncontiguous trailer without index")
                records.append({"id": rid, "format": fmt, "size": rsize, "offset": abs_at})
                end = abs_at
        info_rec = next(r for r in records if r["id"] == 1)
        if info_rec["size"] > MAX_INFO:
            raise ValueError("info record exceeds research limit")
        info = read(info_rec["offset"], info_rec["size"])
        decoded = fields(info)

    public_strings = {2, 3, 5, 17, 53, 54, 55, 56, 111, 112}
    nested = {19, 26, 27, 65}
    report_fields = []
    lookup = {}
    for item in decoded:
        tag, wire, value = item["tag"], item["wire"], item["value"]
        if tag == 1:
            report_fields.append({"tag": tag, "wire": wire, "redacted": True})
            continue
        row = {"tag": tag, "wire": wire}
        if isinstance(value, bytes):
            row["byte_length"] = len(value)
            if tag in public_strings:
                row["text"] = value.decode("utf-8")
                lookup[tag] = row["text"]
            elif wire == 1:
                row["f64"] = struct.unpack("<d", value)[0]
            elif wire == 5:
                row["f32"] = struct.unpack("<f", value)[0]
            elif tag in nested:
                row["nested_fields"] = [
                    {"tag": f["tag"], "wire": f["wire"], "value": f["value"]}
                    for f in fields(value) if isinstance(f["value"], int)
                ]
            else:
                row["sha256"] = hashlib.sha256(value).hexdigest()
        else:
            row["value"] = value
        report_fields.append(row)
    comparisons = []
    for current, original in [(5, 17), (53, 55), (54, 56), (111, 112)]:
        comparisons.append({
            "current_tag": current, "original_tag": original,
            "current_present": current in lookup, "original_present": original in lookup,
            "equal": lookup[current] == lookup[original] if current in lookup and original in lookup else None,
            "token_count": len(lookup[current].split("_")) if lookup.get(current) else 0,
            "nonempty": bool(lookup.get(current)),
        })
    return {
        "source_name": path.name, "file_size": n,
        "trailer_size": trailer_size, "trailer_version": version,
        "payload_start": start, "indexed": indexed, "bytes_read": read_total,
        "info_sha256": hashlib.sha256(info).hexdigest(),
        "records": records, "fields": report_fields,
        "calibration_comparisons": comparisons,
        "privacy": "Field 1 serial redacted; unknown text not decoded; no video payload read.",
    }


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:3])
    report = inspect(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["source_name", "file_size", "trailer_size", "indexed", "bytes_read", "calibration_comparisons"]}, indent=2))
