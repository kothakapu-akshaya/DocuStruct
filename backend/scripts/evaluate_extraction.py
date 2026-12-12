"""Ground-truth evaluation for structured extraction and financial validation.

The evaluator generates independent synthetic financial documents with known
values (including deliberately inconsistent totals), converts each document to
OCR-like layout lines, runs the extractor, and scores field, line-item,
validation and confidence behaviour.

Optional ``--ocr`` renders a subset and runs the real RapidOCR pipeline plus
the installed classifier, so the end-to-end path can be measured separately
from the synthetic-layout path.

All generated documents and results are private local data written under the
ignored ``experiments/`` directory. No real documents or personal data are
used.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.extraction import extract_document
from app.services.extraction.numbers import parse_date
from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken

SEED = 20261212
CENT = Decimal("0.01")
DATE_FMT = "%Y-%m-%d"


@dataclass
class GeneratedDocument:
    doc_id: str
    kind: str
    variant: str
    lines: list[str]
    ground_truth: dict[str, object]
    inconsistent: bool = False


@dataclass
class Corpus:
    documents: list[GeneratedDocument] = field(default_factory=list)
    seed: int = SEED

    def by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for document in self.documents:
            counts[document.kind] = counts.get(document.kind, 0) + 1
        return counts


def _money(value: Decimal, symbol: str = "") -> str:
    return f"{symbol}{value:,.2f}"


def _eu_money(value: Decimal, symbol: str = "") -> str:
    text = f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{symbol}{text}"


def _quantize(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def _random_date(rng: random.Random) -> tuple[date, str]:
    base = date(2024, 1, 1) + timedelta(days=rng.randrange(0, 1000))
    style = rng.choice(("iso", "dmy", "text"))
    if style == "iso":
        return base, base.isoformat()
    if style == "dmy":
        return base, base.strftime("%d/%m/%Y")
    return base, base.strftime("%d %b %Y")


MERCHANTS = [
    "Aurora Office Supply",
    "Northwind Consulting",
    "Harbor Contracting",
    "Meridian Wholesale",
    "City Water Authority",
    "Nexus Telecom",
    "Metro Property Group",
    "Corner Grocery",
    "Bean & Brew Cafe",
    "FuelStop Express",
    "Green Pharmacy",
    "Urban Living",
]
CUSTOMERS = [
    "Blue Oak Ltd",
    "Pinecrest Trading",
    "Redwood Systems",
    "Lakeside Council",
    "Harbour Foods",
    "Kestrel Design",
]
GOODS = [
    "Copy paper A4 500 sheets",
    "Toner cartridge black",
    "Gel pens blue box of 12",
    "Archive folders pack of 50",
    "Desk organisers",
    "Printer labels",
    "Whiteboard markers",
    "Envelopes DL window",
    "Data model review",
    "Analytics workshop",
    "Site preparation labor",
    "Electrical fixtures",
    "Packaging cartons bundle",
    "Safety gloves pair",
]
RECEIPT_ITEMS = [
    "Milk 2L",
    "Wholemeal bread",
    "Bananas 1kg",
    "Cheddar cheese",
    "Flat white",
    "Cappuccino",
    "Blueberry muffin",
    "Unleaded fuel",
    "Car wash",
    "Paracetamol 500mg",
]


def _items(rng: random.Random, kind: str) -> list[dict[str, object]]:
    pool = RECEIPT_ITEMS if kind == "receipt" else GOODS
    count = rng.randint(2, 4)
    chosen = rng.sample(pool, count)
    items: list[dict[str, object]] = []
    for description in chosen:
        quantity = Decimal(rng.randint(1, 8))
        unit = _quantize(Decimal(str(round(rng.uniform(1, 120), 2))))
        amount = _quantize(quantity * unit)
        items.append(
            {
                "description": description,
                "quantity": quantity,
                "unit_price": unit,
                "amount": amount,
            }
        )
    return items


def _invoice(rng: random.Random, doc_id: str, variant: str) -> GeneratedDocument:
    merchant = rng.choice(MERCHANTS[:4])
    customer = rng.choice(CUSTOMERS)
    document_date, date_text = _random_date(rng)
    invoice_id = f"INV-{rng.randint(1000, 99999)}-{rng.randint(10, 99)}"
    items = _items(rng, "invoice")
    subtotal = _quantize(sum((item["amount"] for item in items), Decimal("0")))
    discount = Decimal("0.00")
    if rng.random() < 0.35:
        discount = _quantize(subtotal * Decimal(str(rng.choice([0.02, 0.05]))))
    tax_rate = Decimal(str(rng.choice([0.0, 5.0, 10.0, 20.0])))
    tax = _quantize((subtotal - discount) * tax_rate / Decimal("100"))
    total = _quantize(subtotal - discount + tax)
    inconsistent = rng.random() < 0.20
    stated_total = total
    if inconsistent:
        stated_total = _quantize(total + Decimal(str(rng.choice([1.00, -2.00, 5.00]))))
    symbol = rng.choice(("$", "€", ""))
    use_eu = symbol == "€"
    money = _eu_money if use_eu else _money
    currency = "EUR" if use_eu else "USD" if symbol == "$" else None

    if variant == "A":
        lines = [
            "INVOICE",
            merchant,
            f"Invoice No: {invoice_id}",
            f"Invoice Date: {date_text}",
            f"Bill To: {customer}",
            "",
            f"{'Description':<28}{'Qty':>6}{'Unit Price':>12}{'Amount':>12}",
        ]
        for item in items:
            lines.append(
                f"{item['description']:<28}{int(item['quantity']):>6}"
                f"{money(item['unit_price'], symbol):>12}"
                f"{money(item['amount'], symbol):>12}"
            )
        lines += [
            "",
            f"Subtotal: {money(subtotal, symbol)}",
            f"Discount: {money(discount, symbol)}",
            f"Tax ({tax_rate:.1f}%): {money(tax, symbol)}",
            f"Total Due: {money(stated_total, symbol)}",
        ]
    elif variant == "B":
        lines = [
            merchant,
            "TAX INVOICE",
            f"Invoice # {invoice_id}",
            f"Date issued {date_text}",
            f"Prepared for {customer}",
            "",
            f"{'Item':<28}{'Units':>6}{'Rate':>12}{'Total':>12}",
        ]
        for item in items:
            lines.append(
                f"{item['description']:<28}{int(item['quantity']):>6}"
                f"{money(item['unit_price'], symbol):>12}"
                f"{money(item['amount'], symbol):>12}"
            )
        lines += [
            "",
            f"Sub Total: {money(subtotal, symbol)}",
            f"Less Discount: {money(discount, symbol)}",
            f"VAT: {money(tax, symbol)}",
            f"Grand Total: {money(stated_total, symbol)}",
        ]
    else:
        lines = [
            merchant,
            f"Document reference {invoice_id}",
            f"Tax point {date_text}",
            f"Customer {customer}",
            "",
            f"{'Particulars':<28}{'Qty':>6}{'Net':>12}{'Amount':>12}",
        ]
        for item in items:
            lines.append(
                f"{item['description']:<28}{int(item['quantity']):>6}"
                f"{money(item['unit_price'], symbol):>12}"
                f"{money(item['amount'], symbol):>12}"
            )
        lines += [
            "",
            f"Net Total: {money(subtotal, symbol)}",
            f"Discount: -{money(discount, symbol)}",
            f"GST: {money(tax, symbol)}",
            f"Total Payable: {money(stated_total, symbol)}",
        ]

    return GeneratedDocument(
        doc_id=doc_id,
        kind="invoice",
        variant=variant,
        lines=lines,
        ground_truth={
            "merchant": merchant,
            "customer": customer,
            "document_id": invoice_id,
            "document_date": document_date.isoformat(),
            "subtotal": subtotal,
            "discount": discount,
            "tax": tax,
            "adjustments": None,
            "total": stated_total,
            "currency": currency,
            "items": items,
        },
        inconsistent=inconsistent,
    )


def _receipt(rng: random.Random, doc_id: str, variant: str) -> GeneratedDocument:
    merchant = rng.choice(MERCHANTS[7:])
    document_date, date_text = _random_date(rng)
    receipt_id = f"TX-{rng.randint(1000, 99999)}"
    items = _items(rng, "receipt")
    subtotal = _quantize(sum((item["amount"] for item in items), Decimal("0")))
    tax_rate = Decimal(str(rng.choice([0.0, 5.0, 10.0])))
    tax = _quantize(subtotal * tax_rate / Decimal("100"))
    total = _quantize(subtotal + tax)
    inconsistent = rng.random() < 0.15
    stated_total = _quantize(total + Decimal("0.50")) if inconsistent else total
    symbol = rng.choice(("$", "", ""))
    money = _money
    lines = [
        merchant,
        f"Receipt No: {receipt_id}",
        f"Date: {date_text}",
        "",
        f"{'Item':<26}{'Qty':>6}{'Price':>10}{'Amount':>10}",
    ]
    for item in items:
        lines.append(
            f"{item['description']:<26}{int(item['quantity']):>6}"
            f"{money(item['unit_price'], symbol):>10}"
            f"{money(item['amount'], symbol):>10}"
        )
    lines += [
        "",
        f"Subtotal: {money(subtotal, symbol)}",
        f"Tax: {money(tax, symbol)}",
        f"TOTAL PAID: {money(stated_total, symbol)}",
        "Payment: CASH",
    ]
    return GeneratedDocument(
        doc_id=doc_id,
        kind="receipt",
        variant=variant,
        lines=lines,
        ground_truth={
            "merchant": merchant,
            "customer": None,
            "document_id": receipt_id,
            "document_date": document_date.isoformat(),
            "subtotal": subtotal,
            "discount": None,
            "tax": tax,
            "adjustments": None,
            "total": stated_total,
            "currency": "USD" if symbol == "$" else None,
            "items": items,
        },
        inconsistent=inconsistent,
    )


def _bill(rng: random.Random, doc_id: str, variant: str) -> GeneratedDocument:
    merchant = rng.choice(MERCHANTS[4:7])
    customer = rng.choice(CUSTOMERS)
    document_date, date_text = _random_date(rng)
    account = f"AC-{rng.randint(1000, 99999)}"
    items = _items(rng, "bill")
    subtotal = _quantize(sum((item["amount"] for item in items), Decimal("0")))
    tax_rate = Decimal(str(rng.choice([0.0, 5.0, 10.0])))
    tax = _quantize(subtotal * tax_rate / Decimal("100"))
    adjustments = _quantize(Decimal(str(round(rng.uniform(-10, 10), 2))))
    total = _quantize(subtotal + tax + adjustments)
    inconsistent = rng.random() < 0.15
    stated_total = _quantize(total + Decimal("2.00")) if inconsistent else total
    symbol = ""
    lines = [
        merchant,
        "BILL",
        f"Account Number: {account}",
        f"Statement Date: {date_text}",
        f"Customer: {customer}",
        "",
        f"{'Charge':<28}{'Usage':>6}{'Rate':>12}{'Amount':>12}",
    ]
    for item in items:
        lines.append(
            f"{item['description']:<28}{int(item['quantity']):>6}"
            f"{_money(item['unit_price']):>12}{_money(item['amount']):>12}"
        )
    lines += [
        "",
        f"Current Charges: {_money(subtotal)}",
        f"Tax: {_money(tax)}",
        f"Adjustments: {_money(adjustments)}",
        f"Amount Due: {_money(stated_total)}",
    ]
    return GeneratedDocument(
        doc_id=doc_id,
        kind="bill",
        variant=variant,
        lines=lines,
        ground_truth={
            "merchant": merchant,
            "customer": customer,
            "document_id": account,
            "document_date": document_date.isoformat(),
            "subtotal": subtotal,
            "discount": None,
            "tax": tax,
            "adjustments": adjustments,
            "total": stated_total,
            "currency": None,
            "items": items,
        },
        inconsistent=inconsistent,
    )


def build_corpus(seed: int = SEED, documents: int = 60) -> Corpus:
    rng = random.Random(seed)
    corpus = Corpus(seed=seed)
    for index in range(documents):
        kind = "invoice" if index % 2 == 0 else ("receipt" if index % 4 == 1 else "bill")
        variant = ("A", "B", "C")[index % 3]
        doc_id = f"{kind}-{index:04d}"
        if kind == "invoice":
            document = _invoice(rng, doc_id, variant)
        elif kind == "receipt":
            document = _receipt(rng, doc_id, variant)
        else:
            document = _bill(rng, doc_id, variant)
        corpus.documents.append(document)
    return corpus


def _ocr_from_lines(lines: list[str], *, confidence: float = 0.97) -> OcrResult:
    line_height = 40
    char_width = 12
    top = 50
    left = 50
    result: list[OcrLine] = []
    for index, text in enumerate(lines):
        if not text:
            continue
        tokens: list[OcrToken] = []
        cursor = 0
        for word in text.split():
            start = text.find(word, cursor)
            if start < 0:
                start = cursor
            cursor = start + len(word)
            x0 = left + start * char_width
            tokens.append(
                OcrToken(
                    text=word,
                    confidence=confidence,
                    bbox=BBox(
                        x0,
                        top + index * line_height,
                        x0 + len(word) * char_width,
                        top + index * line_height + line_height - 8,
                    ),
                )
            )
        bbox = BBox(
            left,
            top + index * line_height,
            left + max(1, len(text)) * char_width,
            top + index * line_height + line_height - 8,
        )
        result.append(OcrLine(text, confidence, bbox, tuple(tokens)))
    return OcrResult("synthetic_layout", result, 1.0)


def _normalise_field(name: str, value) -> str | None:
    if value is None:
        return None
    if name in {"subtotal", "discount", "tax", "adjustments", "total"}:
        try:
            return str(Decimal(str(value)).quantize(CENT))
        except Exception:
            return None
    if name == "document_date":
        iso, _ = parse_date(str(value))
        return iso or str(value).strip().lower()
    if name == "currency":
        return str(value).strip().upper() or None
    if name == "document_id":
        return "".join(str(value).lower().split())
    return " ".join(str(value).lower().split())


FIELD_NAMES = (
    "merchant",
    "customer",
    "document_id",
    "document_date",
    "subtotal",
    "discount",
    "tax",
    "adjustments",
    "total",
    "currency",
)


def _item_tuple(item) -> tuple[str, str | None, str | None, str | None]:
    description = " ".join((item.description or "").lower().split())
    def fmt(value):
        return str(value.quantize(CENT)) if value is not None else None
    return (description, fmt(item.quantity), fmt(item.unit_price), fmt(item.amount))


def _date_matches(raw: str | None, expected_iso: str | None) -> bool:
    """Accept either day-first or month-first reading of an ambiguous date."""

    if not raw or not expected_iso:
        return False
    iso, ambiguous = parse_date(raw)
    if iso and not ambiguous:
        return iso == expected_iso
    match = re.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})$", raw.strip())
    if match:
        first, second, year = (int(value) for value in match.groups())
        year = year + 2000 if year < 100 else year
        for month, day in ((first, second), (second, first)):
            try:
                candidate = date(year, month, day).isoformat()
            except ValueError:
                continue
            if candidate == expected_iso:
                return True
    return iso == expected_iso


def evaluate_document(document: GeneratedDocument, result) -> dict[str, object]:
    gt = document.ground_truth
    field_rows: dict[str, dict[str, object]] = {}
    for name in FIELD_NAMES:
        expected_raw = gt.get(name)
        if expected_raw is None:
            continue
        expected = _normalise_field(name, expected_raw)
        field = result.fields.get(name)
        predicted_raw = field.value if field is not None else None
        predicted = _normalise_field(name, predicted_raw)
        if name == "document_date":
            correct = _date_matches(predicted_raw, str(expected_raw))
        else:
            correct = expected is not None and predicted == expected
        flagged = bool(field is not None and field.needs_review)
        field_rows[name] = {
            "expected": expected,
            "predicted": predicted,
            "correct": correct,
            "missing": predicted is None,
            "flagged": flagged,
            "confidence": field.confidence if field is not None else None,
        }

    gt_items = gt["items"]
    predicted_items = [_item_tuple(item) for item in result.line_items]
    remaining = list(predicted_items)
    matched = 0
    for gt_item in gt_items:
        expected = (
            " ".join(gt_item["description"].lower().split()),
            str(gt_item["quantity"].quantize(CENT)),
            str(gt_item["unit_price"].quantize(CENT)),
            str(gt_item["amount"].quantize(CENT)),
        )
        if expected in remaining:
            remaining.remove(expected)
            matched += 1
    item_tp = matched
    item_fp = len(predicted_items) - matched
    item_fn = len(gt_items) - matched

    validation = result.validation
    if document.inconsistent:
        validation_correct = validation.status == "mismatch"
    else:
        validation_correct = validation.status == "ok"
    total_field = result.fields.get("total")
    total_preserved = (
        _normalise_field("total", total_field.value)
        == _normalise_field("total", gt.get("total"))
        if total_field is not None
        else False
    )

    return {
        "doc_id": document.doc_id,
        "kind": document.kind,
        "variant": document.variant,
        "inconsistent": document.inconsistent,
        "fields": field_rows,
        "line_items": {
            "gt": len(gt_items),
            "predicted": len(predicted_items),
            "tp": item_tp,
            "fp": item_fp,
            "fn": item_fn,
        },
        "validation": {
            "status": validation.status,
            "correct": validation_correct,
            "total_preserved": total_preserved,
        },
        "review": {
            "required": result.review_required,
            "reasons": result.review.get("reasons", []),
        },
        "confidence": result.confidence,
    }


def summarise(results: list[dict[str, object]]) -> dict[str, object]:
    field_stats: dict[str, dict[str, int]] = {}
    field_confidences: list[float] = []
    error_confidences: list[float] = []
    correct_confidences: list[float] = []
    error_fields = 0
    error_fields_flagged = 0
    field_tp = field_fp = field_fn = 0
    item_gt = item_pred = item_tp = 0
    validation_total = validation_correct = 0
    corrupted_total = corrupted_detected = 0
    total_preserved = 0
    review_docs = 0

    for row in results:
        if row["review"]["required"]:
            review_docs += 1
        for name, stats in row["fields"].items():
            bucket = field_stats.setdefault(
                name, {"total": 0, "correct": 0, "missing": 0, "flagged": 0, "tp": 0, "fp": 0, "fn": 0}
            )
            bucket["total"] += 1
            confidence = stats.get("confidence")
            if stats["correct"]:
                bucket["correct"] += 1
                bucket["tp"] += 1
                field_tp += 1
                if confidence is not None:
                    correct_confidences.append(confidence)
            else:
                bucket["fn"] += 1
                field_fn += 1
                error_fields += 1
                if stats["flagged"]:
                    error_fields_flagged += 1
                if confidence is not None:
                    error_confidences.append(confidence)
            if stats["missing"]:
                bucket["missing"] += 1
                bucket["fp"] += 1
                field_fp += 1
            if stats["flagged"]:
                bucket["flagged"] += 1
            if confidence is not None:
                field_confidences.append(confidence)
        items = row["line_items"]
        item_gt += items["gt"]
        item_pred += items["predicted"]
        item_tp += items["tp"]
        validation_total += 1
        if row["validation"]["correct"]:
            validation_correct += 1
        if row["inconsistent"]:
            corrupted_total += 1
            if row["validation"]["status"] == "mismatch":
                corrupted_detected += 1
            if row["validation"]["total_preserved"]:
                total_preserved += 1

    per_field = {}
    for name, bucket in sorted(field_stats.items()):
        per_field[name] = {
            **bucket,
            "accuracy": round(bucket["correct"] / bucket["total"], 4) if bucket["total"] else None,
            "missing_rate": round(bucket["missing"] / bucket["total"], 4) if bucket["total"] else None,
        }

    precision = field_tp / (field_tp + field_fp) if field_tp + field_fp else 0.0
    recall = field_tp / (field_tp + field_fn) if field_tp + field_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    item_precision = item_tp / item_pred if item_pred else 0.0
    item_recall = item_tp / item_gt if item_gt else 0.0
    item_f1 = (
        2 * item_precision * item_recall / (item_precision + item_recall)
        if item_precision + item_recall
        else 0.0
    )
    return {
        "documents": len(results),
        "document_review_rate": round(review_docs / len(results), 4) if results else None,
        "fields": per_field,
        "field_micro": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": field_tp,
            "fp": field_fp,
            "fn": field_fn,
        },
        "line_items": {
            "gt": item_gt,
            "predicted": item_pred,
            "tp": item_tp,
            "precision": round(item_precision, 4),
            "recall": round(item_recall, 4),
            "f1": round(item_f1, 4),
        },
        "validation": {
            "documents": validation_total,
            "correct": validation_correct,
            "accuracy": round(validation_correct / validation_total, 4) if validation_total else None,
            "inconsistent_documents": corrupted_total,
            "inconsistent_detected": corrupted_detected,
            "inconsistent_detection_rate": round(corrupted_detected / corrupted_total, 4) if corrupted_total else None,
            "totals_preserved_rate": round(total_preserved / corrupted_total, 4) if corrupted_total else None,
        },
        "confidence": {
            "mean_field_confidence": round(statistics.mean(field_confidences), 4) if field_confidences else None,
            "mean_correct_field_confidence": round(statistics.mean(correct_confidences), 4) if correct_confidences else None,
            "mean_incorrect_field_confidence": round(statistics.mean(error_confidences), 4) if error_confidences else None,
            "error_fields": error_fields,
            "error_fields_flagged": error_fields_flagged,
            "error_flag_coverage": round(error_fields_flagged / error_fields, 4) if error_fields else None,
        },
    }


def run_extraction_evaluation(corpus: Corpus, output: Path) -> dict[str, object]:
    results: list[dict[str, object]] = []
    latencies: list[float] = []
    for document in corpus.documents:
        ocr = _ocr_from_lines(document.lines)
        start = time.perf_counter()
        result = extract_document(
            [(0, ocr)],
            category=document.kind,
            route="financial_extraction",
            original_text=ocr.text,
        )
        latencies.append((time.perf_counter() - start) * 1000.0)
        results.append(evaluate_document(document, result))

    latencies_sorted = sorted(latencies)
    p95_index = min(len(latencies_sorted) - 1, int(len(latencies_sorted) * 0.95))
    report = {
        "corpus": {
            "seed": corpus.seed,
            "documents": len(corpus.documents),
            "kinds": corpus.by_kind(),
            "synthetic_notice": (
                "Project-generated synthetic layouts with exact ground truth. "
                "These are not real-world accuracy estimates."
            ),
        },
        "summary": summarise(results),
        "latency_ms": {
            "median": round(statistics.median(latencies), 3),
            "p95": round(latencies_sorted[p95_index], 3),
            "mean": round(statistics.mean(latencies), 3),
        },
        "documents": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def _render(document: GeneratedDocument) -> Image.Image:
    char_width = 15
    line_height = 34
    width = max(1200, max(len(line) for line in document.lines) * char_width + 120)
    height = max(800, len(document.lines) * line_height + 120)
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 24
        )
    except OSError:
        font = ImageFont.load_default()
    y = 60
    for line in document.lines:
        if line:
            draw.text((60, y), line, fill=(0, 0, 0), font=font)
        y += line_height
    return image


def run_ocr_evaluation(
    corpus: Corpus,
    count: int,
    *,
    classifier=None,
) -> dict[str, object]:
    import io

    from app.services.ocr import run_ocr

    results: list[dict[str, object]] = []
    latencies: list[float] = []
    classifier_agreement = 0
    classified = 0
    for document in corpus.documents[:count]:
        image = _render(document)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        start = time.perf_counter()
        ocr_run = run_ocr(buffer.getvalue(), f"{document.doc_id}.png")
        latencies.append((time.perf_counter() - start) * 1000.0)
        pages = [(page.index, page.ocr) for page in ocr_run.pages]
        text = "\n\n".join(page.ocr.text for page in ocr_run.pages)
        category = document.kind
        route = "financial_extraction"
        review_required = False
        if classifier is not None:
            try:
                prediction = classifier.classify(text)
                category = prediction.category
                route = prediction.route
                review_required = prediction.review_required
                classified += 1
                if prediction.category == document.kind:
                    classifier_agreement += 1
            except Exception:
                pass
        result = extract_document(
            pages,
            category=category,
            route=route,
            original_text=text,
            classification_review_required=review_required,
        )
        row = evaluate_document(document, result)
        row["ocr"] = {
            "engine": ocr_run.engine,
            "page_count": ocr_run.page_count,
            "mean_confidence": ocr_run.pages[0].ocr.mean_confidence if ocr_run.pages else None,
            "category": category,
            "route": route,
        }
        results.append(row)
    summary = summarise(results) if results else {}
    latencies_sorted = sorted(latencies)
    return {
        "count": count,
        "summary": summary,
        "classifier_agreement": (
            round(classifier_agreement / classified, 4) if classified else None
        ),
        "latency_ms": {
            "median": round(statistics.median(latencies), 3) if latencies else None,
            "p95": round(latencies_sorted[min(len(latencies_sorted) - 1, int(len(latencies_sorted) * 0.95))], 3) if latencies else None,
        },
        "documents": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=60)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--ocr", type=int, default=0, help="real OCR subset size")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../experiments/extraction/evaluation.json"),
    )
    args = parser.parse_args()

    corpus = build_corpus(seed=args.seed, documents=args.documents)
    report = run_extraction_evaluation(corpus, args.output)

    if args.ocr > 0:
        classifier = None
        try:
            from app.services.classification import get_classifier

            classifier = get_classifier()
        except Exception:
            classifier = None
        ocr_report = run_ocr_evaluation(corpus, args.ocr, classifier=classifier)
        report["ocr_subset"] = ocr_report
        args.output.write_text(
            json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
        )

    summary = report["summary"]
    print(json.dumps(
        {
            "corpus": report["corpus"],
            "field_micro": summary["field_micro"],
            "line_items": summary["line_items"],
            "validation": summary["validation"],
            "confidence": summary["confidence"],
            "latency_ms": report["latency_ms"],
            "ocr_subset": report.get("ocr_subset", {}).get("summary"),
            "output": str(args.output),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
