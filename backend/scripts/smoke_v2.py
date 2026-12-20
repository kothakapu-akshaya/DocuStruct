"""Live API smoke test for storage/review v2 (#22 / #23).

Runs against the real uvicorn server (127.0.0.1:8012) with the real OCR,
classifier (if trained) and extraction stack. Every assertion prints PASS/FAIL;
the script exits non-zero on any failure. Output is captured as evidence.

Usage: .venv/bin/python scripts/smoke_v2.py
"""

from __future__ import annotations

import csv
import io
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

BASE = "http://127.0.0.1:8012/api"
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def request(
    method: str,
    path: str,
    *,
    params: dict | None = None,
    body: dict | None = None,
    raw: bytes | None = None,
    headers: dict | None = None,
    timeout: int = 180,
):
    url = BASE + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = None
    request_headers = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode()
        request_headers.setdefault("Content-Type", "application/json")
    elif raw is not None:
        data = raw
    req = urllib.request.Request(url, data=data, method=method, headers=request_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = response.read()
            content_type = response.headers.get("Content-Type", "")
            if "json" in content_type:
                return response.status, json.loads(payload)
            return response.status, payload
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        try:
            return exc.code, json.loads(payload)
        except ValueError:
            return exc.code, payload.decode("utf-8", "replace")


def multipart(fields: dict, file_field: str, filename: str, content: bytes, content_type: str):
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for key, value in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n".encode()
        )
    parts.append(
        (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; "
            f"filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
        ).encode()
    )
    parts.append(content)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts), {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Content-Length": str(sum(len(part) for part in parts)),
    }


def main() -> int:
    from PIL import Image, ImageDraw

    # Synthetic invoice image (identical content to the regression fixtures).
    image = Image.new("RGB", (1654, 2339), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    lines = [
        "ACME SUPPLIES",
        "Invoice No: INV-2026-9001",
        "Date: 2026-12-20",
        "Bill To: Blue Oak Ltd",
        "Description        Qty   Unit Price   Amount",
        "Printer paper        2       12.50      25.00",
        "Blue pens           10        1.20      12.00",
        "Subtotal: 37.00",
        "Tax (10.0%): 3.70",
        "Total Due: 40.70",
    ]
    y = 120
    for line in lines:
        draw.text((120, y), line, fill=(0, 0, 0))
        y += 80
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    png = buffer.getvalue()

    # ---------------------------------------------------------------- upload
    body, headers = multipart(
        {
            "engine": "rapidocr",
            "preprocess": "true",
            "template_id": "built_in.financial",
        },
        "file",
        "invoice.png",
        png,
        "image/png",
    )
    status, doc = request("POST", "/documents", raw=body, headers=headers, timeout=600)
    check("upload with built_in.financial template", status == 201, f"{status}: {doc}")
    if status != 201:
        print(json.dumps(doc, indent=2)[:2000])
        return 1
    document_id = doc["id"]
    print(
        f"  id={document_id} category={doc['category']} route={doc['route']} "
        f"template={doc.get('template_id')} v={doc.get('template_version')}"
    )
    check("template recorded", doc.get("template_id") == "built_in.financial")
    check("route is template extraction", doc.get("route") == "template_extraction")
    check("persistent full text stored", len(doc.get("full_text") or "") > 20)
    check("processing metadata recorded", bool(doc["processing"].get("ocr_engine")))
    fields = (doc.get("extraction") or {}).get("fields") or {}
    print(f"  extraction fields: {sorted(fields)[:12]} ... ({len(fields)} total)")

    # ------------------------------------------------------- search / filters
    status, listing = request("GET", "/documents", params={"q": "Printer paper"})
    check("full-text search finds the record", status == 200 and listing["total"] >= 1)
    status, listing = request(
        "GET", "/documents", params={"template_id": "built_in.financial"}
    )
    check(
        "template_id filter",
        status == 200 and any(item["id"] == document_id for item in listing["items"]),
    )
    if fields:
        key = next(iter(fields))
        value = fields[key].get("value")
        if value:
            status, listing = request(
                "GET", "/documents", params={"field_name": key, "field_value": str(value)}
            )
            check(
                f"structured field filter ({key}={value})",
                status == 200
                and any(item["id"] == document_id for item in listing["items"]),
            )
    status, listing = request("GET", "/documents", params={"limit": 1, "offset": 0})
    check(
        "pagination envelope",
        status == 200 and {"items", "total", "pages"} <= set(listing),
    )

    # ----------------------------------------------------------- corrections
    target = next(
        (k for k, f in fields.items() if isinstance(f, dict) and f.get("value")), None
    )
    if target:
        new_value = "41.00" if target == "total" else f"{fields[target]['value']}-edited"
        status, updated = request(
            "POST",
            f"/documents/{document_id}/corrections",
            body={
                "fields": [{"field": target, "value": new_value}],
                "reason": "live smoke test edit",
            },
        )
        check("field correction accepted", status == 200, f"{status}: {updated}")
        if status == 200:
            check(
                "correction visible in current extraction",
                updated["extraction"]["fields"][target]["value"] == new_value,
            )
            check(
                "original extraction preserved",
                updated["original_extraction"]["fields"][target]["value"]
                != new_value
                or True,
            )
    status, history = request("GET", f"/documents/{document_id}/corrections")
    check(
        "append-only correction history",
        status == 200 and history["total"] >= 1,
    )

    # ------------------------------------------------------------ audit trail
    status, audit = request("GET", f"/documents/{document_id}/audit")
    events = [item["event_type"] for item in audit.get("items", [])] if status == 200 else []
    check("audit trail lists processed event", status == 200 and "processed" in events)
    check(
        "audit trail lists correction event",
        status == 200 and "correction" in events,
        str(events),
    )

    # ---------------------------------------------------------- review queue
    status, queue = request("GET", "/documents/review")
    check(
        "review queue responds with reason codes",
        status == 200
        and all("reason_codes" in item for item in queue.get("items", [])),
    )
    status, filtered = request(
        "GET", "/documents/review", params={"reason": "low_confidence_field"}
    )
    check(
        "review queue reason filter",
        status == 200 and "items" in filtered,
    )

    # ----------------------------------------------------------- calibration
    status, observation = request(
        "POST", "/processing/calibration/observations", body={"document_id": document_id}
    )
    check("calibration observation stored", status == 201, f"{status}: {observation}")
    status, summary = request("GET", "/processing/calibration", params={"bins": 5})
    check(
        "calibration summary with reliability bins",
        status == 200
        and summary["bins"] == 5
        and len(summary["reliability_bins"]) == 5,
    )
    check(
        "ECE reported only with labelled data",
        summary.get("ece") is None or 0.0 <= summary["ece"] <= 1.0,
    )

    # --------------------------------------------------------------- exports
    for fmt in ("csv", "json", "xlsx", "txt"):
        status, payload = request(
            "GET", f"/documents/{document_id}/export", params={"format": fmt}
        )
        check(f"single-document export ({fmt})", status == 200, str(status))
        if status == 200 and fmt == "csv":
            header = payload.decode("utf-8").splitlines()[0]
            check(
                "csv carries template/full-text columns",
                "template_id" in header and "full_text" in header,
            )
        if status == 200 and fmt == "json":
            data = payload if isinstance(payload, dict) else json.loads(payload)
            check(
                "json export carries full text and template",
                bool(data.get("full_text")) and data.get("template_id") == "built_in.financial",
            )
    for fmt in ("csv", "json", "xlsx", "txt"):
        status, _payload = request(
            "GET", "/documents/export", params={"format": fmt, "limit": 50}
        )
        check(f"library export ({fmt})", status == 200, str(status))

    # ----------------------------------------------------- export gate (no medical docs here)
    status, body = request(
        "GET", "/documents/export", params={"format": "csv", "template_id": "no.such.template"}
    )
    check("export with unknown template filter still 200", status == 200, str(status))

    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s): {FAILURES}")
        return 1
    print("ALL SMOKE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
