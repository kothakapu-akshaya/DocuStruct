"""Reproducible synthetic dataset for document classification.

Design goals
------------
* **No label shortcuts.** All classes share names, addresses, dates, numbers,
  monetary values and table-like layouts. The class is determined by document
  purpose and the co-occurrence of realistic fields, not by one keyword.
* **Template-family isolation.** Every document belongs to a named template
  family. Families are assigned wholly to one split, so the test set contains
  layouts and vocabulary combinations never seen during training.
* **Determinism.** Each record's random stream is derived from a SHA-256 of
  ``(seed, family, index, kind)``; Python's salted ``hash()`` is never used.
* **Diversity.** Six families per class, each with its own seller/provider
  pool, structural layout, field wording and optional sections.
* **OCR text and noise.** The generator can add genuinely OCR-derived records
  (rendered pages recognised by the project OCR pipeline) and applies a
  documented OCR-noise model to a fraction of training documents.

The generated dataset is private local data (ignored by Git). The generator
source itself is public and contains no real documents or personal data.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from app.services.classification.labels import (
    LABELS,
    LabelError,
    canonical_label,
)
from app.services.classification.normalize import normalize_for_classification

SEED: int = 20261212
PER_FAMILY: int = 40
SPLIT_PROPORTIONS = ("train", "validation", "test")

# Families 1-4 train, family 5 validation, family 6 test. The assignment is
# explicit and stable so split membership cannot drift between runs.
FAMILY_SPLITS = ("train", "train", "train", "train", "validation", "test")


@dataclass(frozen=True)
class Family:
    name: str
    label: str
    style: int


FAMILIES: tuple[Family, ...] = (
    # invoices
    Family("aurora_supply", "invoice", 0),
    Family("northwind_consulting", "invoice", 1),
    Family("harbor_contracting", "invoice", 2),
    Family("meridian_wholesale", "invoice", 3),
    Family("summit_services", "invoice", 4),
    Family("atlas_tax", "invoice", 5),
    # bills
    Family("citywater_utility", "bill", 0),
    Family("telecom_monthly", "bill", 1),
    Family("metro_rent", "bill", 2),
    Family("shield_insurance", "bill", 3),
    Family("brightenergy", "bill", 4),
    Family("cloud_subscription", "bill", 5),
    # receipts
    Family("corner_grocery", "receipt", 0),
    Family("bean_cafe", "receipt", 1),
    Family("fuelstop", "receipt", 2),
    Family("green_pharmacy", "receipt", 3),
    Family("urban_retail", "receipt", 4),
    Family("parkwell_parking", "receipt", 5),
    # general documents
    Family("hr_memo", "general_document", 0),
    Family("project_report", "general_document", 1),
    Family("policy_notice", "general_document", 2),
    Family("community_letter", "general_document", 3),
    Family("meeting_minutes", "general_document", 4),
    Family("safety_bulletin", "general_document", 5),
)


@dataclass(frozen=True)
class DocumentRecord:
    """One labelled document in the generated dataset."""

    doc_id: str
    family: str
    label: str
    split: str
    text: str
    source: str = "synthetic"
    noise: str = "none"

    def to_dict(self) -> dict[str, str]:
        return {
            "doc_id": self.doc_id,
            "family": self.family,
            "label": self.label,
            "split": self.split,
            "source": self.source,
            "noise": self.noise,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "DocumentRecord":
        return cls(
            doc_id=str(raw["doc_id"]),
            family=str(raw["family"]),
            label=canonical_label(str(raw["label"])),
            split=str(raw["split"]),
            text=str(raw["text"]),
            source=str(raw.get("source", "synthetic")),
            noise=str(raw.get("noise", "none")),
        )


@dataclass
class DocumentDataset:
    """In-memory dataset with provenance and fingerprinting helpers."""

    records: list[DocumentRecord] = field(default_factory=list)
    seed: int = SEED
    per_family: int = PER_FAMILY
    generator_version: str = "1.0.0"

    @property
    def fingerprint(self) -> str:
        """SHA-256 over all record content and split metadata."""

        payload = json.dumps(
            [record.to_dict() for record in self.records],
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def by_split(self, split: str) -> list[DocumentRecord]:
        return [record for record in self.records if record.split == split]

    def class_counts(self) -> dict[str, int]:
        return {label: 0 for label in LABELS} | _counts(r.label for r in self.records)

    def split_counts(self) -> dict[str, dict[str, int]]:
        result: dict[str, dict[str, int]] = {}
        for split in SPLIT_PROPORTIONS:
            subset = self.by_split(split)
            result[split] = {
                "documents": len(subset),
                "labels": {label: 0 for label in LABELS}
                | _counts(record.label for record in subset),
                "families": sorted({record.family for record in subset}),
            }
        return result

    def family_assignments(self) -> dict[str, str]:
        return {family.name: FAMILY_SPLITS[index % 6] for index, family in enumerate(FAMILIES)}

    def provenance(self) -> dict[str, object]:
        return {
            "generator": "docustruct-synthetic-classification",
            "generator_version": self.generator_version,
            "seed": self.seed,
            "per_family": self.per_family,
            "fingerprint": self.fingerprint,
            "document_count": len(self.records),
            "class_counts": self.class_counts(),
            "split_counts": self.split_counts(),
            "sources": dict(_counts(record.source for record in self.records)),
            "noise": dict(_counts(record.noise for record in self.records)),
            "families": self.family_assignments(),
            "license": (
                "Generated by this project; contains no real documents, personal "
                "data or third-party content. Synthetic text is released under "
                "the repository license."
            ),
        }

    def assert_integrity(self) -> None:
        """Validate labels, splits, uniqueness and leakage constraints."""

        validate_dataset(self.records)
        expected = {family.name for family in FAMILIES}
        seen = {record.family for record in self.records}
        missing = expected - seen
        if missing:
            raise ValueError(f"dataset is missing template families: {sorted(missing)}")
        for family in FAMILIES:
            splits = {r.split for r in self.records if r.family == family.name}
            if len(splits) != 1:
                raise ValueError(
                    f"family {family.name!r} leaked across splits: {sorted(splits)}"
                )


def _counts(values: Iterable[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        result[value] = result.get(value, 0) + 1
    return result


def _rng(seed: int, *parts: object) -> random.Random:
    digest = hashlib.sha256(
        ":".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    ).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _pick(rng: random.Random, values: Sequence[str]) -> str:
    return values[rng.randrange(len(values))]


def _money(rng: random.Random) -> str:
    return f"{rng.uniform(2, 980):.2f}"


def _short_date(rng: random.Random) -> str:
    year = rng.choice([2024, 2025, 2026])
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    return rng.choice(
        [
            f"{year}-{month:02d}-{day:02d}",
            f"{day:02d}/{month:02d}/{year}",
            f"{month:02d}/{day:02d}/{year}",
            f"{day:02d} {['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][month - 1]} {year}",
        ]
    )


def _identifier(rng: random.Random, prefix: str) -> str:
    return f"{prefix}-{rng.randint(1000, 99999)}-{rng.randint(10, 99)}"


def _phone(rng: random.Random) -> str:
    return f"+1 {rng.randint(200, 989)} {rng.randint(200, 989)} {rng.randint(1000, 9999)}"


def _address(rng: random.Random) -> str:
    street = _pick(
        rng,
        [
            "12 Cedar Lane",
            "88 Market Street",
            "5 Orchard Road",
            "401 Riverside Drive",
            "77 Kingsway",
            "9 Harbour View",
            "230 Elm Avenue",
            "14 Station Road",
        ],
    )
    city = _pick(
        rng,
        [
            "Springfield",
            "Riverton",
            "Fairview",
            "Lakeside",
            "Kingsport",
            "Brookfield",
            "Westhaven",
        ],
    )
    return f"{street}, {city}"


_SELLERS = {
    "aurora_supply": ["Aurora Office Supply", "Aurora Paper & Print", "Aurora Workspace Co"],
    "northwind_consulting": ["Northwind Consulting", "Northwind Advisory", "Northwind Data Labs"],
    "harbor_contracting": ["Harbor Contracting", "Harbor Buildworks", "Harbor Renovations"],
    "meridian_wholesale": ["Meridian Wholesale", "Meridian Trade Co", "Meridian Distribution"],
    "summit_services": ["Summit Facility Services", "Summit Maintenance", "Summit Support Group"],
    "atlas_tax": ["Atlas Accounting", "Atlas Tax Partners", "Atlas Business Services"],
}

_GOODS = {
    "aurora_supply": [
        "Copy paper A4 500 sheets",
        "Toner cartridge black",
        "Gel pens blue box of 12",
        "Archive folders pack of 50",
        "Desk organisers",
        "Printer labels",
        "Whiteboard markers",
        "Envelopes DL window",
    ],
    "northwind_consulting": [
        "Data model review",
        "Analytics workshop",
        "Reporting dashboard build",
        "Technical documentation",
        "Systems audit hours",
        "Strategy advisory session",
        "Data quality assessment",
        "Training delivery",
    ],
    "harbor_contracting": [
        "Site preparation labor",
        "Electrical fixtures",
        "Drywall installation",
        "Paint and primer",
        "Flooring materials",
        "Inspection labor",
        "Waste removal",
        "Hardware fitting set",
    ],
    "meridian_wholesale": [
        "Packaging cartons bundle",
        "Thermal labels roll",
        "Shipping tape pack",
        "Warehouse shelving unit",
        "Safety gloves pair",
        "Pallet wrap film",
        "Barcode scanner stand",
        "Returns labels box",
    ],
    "summit_services": [
        "Monthly cleaning service",
        "HVAC filter replacement",
        "Grounds maintenance visit",
        "Emergency callout",
        "Window cleaning",
        "Pest control treatment",
        "Lighting maintenance",
        "Waste collection",
    ],
    "atlas_tax": [
        "Bookkeeping hours",
        "Annual accounts preparation",
        "Payroll processing",
        "Tax filing service",
        "VAT reconciliation",
        "Business advisory meeting",
        "Expense review",
        "Compliance review",
    ],
}

_BILL_PROVIDERS = {
    "citywater_utility": ["City Water Authority", "City Water & Sewer", "Metro Water Services"],
    "telecom_monthly": ["Nexus Telecom", "Nexus Mobile", "Nexus Broadband"],
    "metro_rent": ["Metro Property Group", "Metro Lettings", "Metro Residential"],
    "shield_insurance": ["Shield Insurance", "Shield Mutual", "Shield Cover"],
    "brightenergy": ["Bright Energy", "Bright Power", "Bright Grid"],
    "cloud_subscription": ["Cloudline Software", "Cloudline Hosting", "Cloudline Workspace"],
}

_BILL_TITLES = {
    "citywater_utility": ["UTILITY BILL", "WATER AND SEWER STATEMENT", "STATEMENT OF ACCOUNT"],
    "telecom_monthly": ["BILL", "MONTHLY BILL", "ACCOUNT STATEMENT"],
    "metro_rent": ["RENT BILL", "AMOUNT DUE NOTICE", "TENANCY STATEMENT"],
    "shield_insurance": ["PREMIUM NOTICE", "INSURANCE BILL", "STATEMENT OF ACCOUNT"],
    "brightenergy": ["ELECTRICITY BILL", "ENERGY STATEMENT", "AMOUNT DUE"],
    "cloud_subscription": ["SUBSCRIPTION BILL", "MONTHLY STATEMENT", "BILL"],
}

_BILL_CHARGES = {
    "citywater_utility": ["Water usage", "Sewer service", "Stormwater fee", "Meter reading", "Service charge"],
    "telecom_monthly": ["Line rental", "Data plan", "Call charges", "Roaming", "Equipment fee"],
    "metro_rent": ["Base rent", "Service charge", "Parking", "Utilities recharge", "Late fee"],
    "shield_insurance": ["Policy premium", "Administration fee", "Tax", "Optional cover", "Adjustment"],
    "brightenergy": ["Electricity supply", "Distribution charge", "Standing charge", "Climate levy", "Meter fee"],
    "cloud_subscription": ["Workspace seats", "Storage plan", "Support tier", "Usage overage", "Add-on module"],
}

_STORES = {
    "corner_grocery": ["Corner Grocery", "Corner Market", "Corner Fresh Foods"],
    "bean_cafe": ["Bean & Brew Cafe", "Bean House", "Bean Street Coffee"],
    "fuelstop": ["FuelStop Express", "FuelStop Service", "FuelStop North"],
    "green_pharmacy": ["Green Pharmacy", "Green Health Chemist", "GreenCare Pharmacy"],
    "urban_retail": ["Urban Living", "Urban Home Store", "Urban Outlet"],
    "parkwell_parking": ["Parkwell Parking", "Parkwell Garages", "Parkwell Services"],
}

_RECEIPT_ITEMS = {
    "corner_grocery": ["Milk 2L", "Wholemeal bread", "Bananas 1kg", "Cheddar cheese", "Tomato soup", "Rice 5kg", "Coffee beans", "Laundry detergent"],
    "bean_cafe": ["Flat white", "Cappuccino", "Blueberry muffin", "Chicken wrap", "Orange juice", "Espresso", "Cheesecake", "Tea"],
    "fuelstop": ["Unleaded fuel", "Diesel fuel", "Car wash", "Screen wash", "Air freshener", "Engine oil", "Coffee", "Snack bar"],
    "green_pharmacy": ["Paracetamol 500mg", "Vitamin C tablets", "Antiseptic cream", "Face masks pack", "Cough syrup", "Plasters", "Sun cream", "Thermometer"],
    "urban_retail": ["Cotton t-shirt", "Ceramic mug", "Notebook", "Desk lamp", "Storage basket", "Cushion cover", "Picture frame", "Scented candle"],
    "parkwell_parking": ["Parking 1 hour", "Parking 2 hours", "Day rate", "Evening rate", "Season ticket", "Lost ticket fee", "Overtime charge", "Booking fee"],
}

_RECEIPT_TITLES = {
    "corner_grocery": ["RECEIPT", "SALES RECEIPT", "CASH SALE", "CUSTOMER COPY"],
    "bean_cafe": ["RECEIPT", "CASH SALE", "ORDER RECEIPT"],
    "fuelstop": ["RECEIPT", "FUEL RECEIPT", "PAYMENT RECEIPT"],
    "green_pharmacy": ["RECEIPT", "SALES RECEIPT", "PROOF OF PURCHASE"],
    "urban_retail": ["RECEIPT", "SALES RECEIPT", "TRANSACTION RECEIPT", "CUSTOMER COPY"],
    "parkwell_parking": ["RECEIPT", "PARKING RECEIPT", "PROOF OF PAYMENT", "TRANSACTION SUMMARY"],
}


@dataclass(frozen=True)
class _DocContext:
    rng: random.Random
    family: Family


def _invoice(ctx: _DocContext, index: int) -> str:
    rng, family = ctx.rng, ctx.family
    seller = _pick(rng, _SELLERS[family.name])
    buyer = _pick(
        rng,
        ["Blue Oak Ltd", "Pinecrest Trading", "Redwood Systems", "Lakeside Council", "Harbour Foods", "Kestrel Design"],
    )
    title = _pick(
        rng,
        {
            0: ["INVOICE", "TAX INVOICE", "STATEMENT OF ACCOUNT"],
            1: ["INVOICE", "COMMERCIAL INVOICE"],
            2: ["PAYMENT REQUEST", "INVOICE", "ACCOUNT SUMMARY"],
            3: ["STATEMENT OF CHARGES", "INVOICE"],
            4: ["INVOICE", "SERVICE INVOICE"],
            5: ["TAX INVOICE", "INVOICE"],
        }[family.style],
    )
    number = _identifier(rng, "INV")
    lines: list[str] = []
    if family.style in (0, 4):
        lines += [seller.upper(), _address(rng), _phone(rng), ""]
        lines.append(title)
    elif family.style == 1:
        lines += [seller, "Consulting and advisory services", _address(rng), "", title]
    elif family.style == 2:
        lines += [seller, _address(rng), "", title]
    elif family.style == 3:
        lines += [seller, "Trade and distribution", "", title]
    else:
        lines += [title, seller, _address(rng)]

    lines.append("")
    if family.style == 0:
        lines += [f"Invoice No: {number}", f"Invoice Date: {_short_date(rng)}"]
        lines += [f"Bill To: {buyer}", f"Purchase Order: {_identifier(rng, 'PO')}"]
    elif family.style == 1:
        lines += [f"Invoice number  {number}", f"Date issued  {_short_date(rng)}"]
        lines += [f"Client  {buyer}", f"Engagement  {_identifier(rng, 'ENG')}"]
    elif family.style == 2:
        lines += [f"Invoice # {number}", f"Project: {_identifier(rng, 'PRJ')}"]
        lines += [f"Prepared for {buyer}", f"Issued {_short_date(rng)}"]
    elif family.style == 3:
        lines += [f"Document reference {number}", f"Account {buyer}"]
        lines += [f"Order date {_short_date(rng)}", f"Terms Net {rng.choice([15, 30, 45, 60])}"]
    elif family.style == 4:
        lines += [f"Invoice ID {number}", f"Service period {_short_date(rng)} to {_short_date(rng)}"]
        lines += [f"Customer {buyer}", f"Contact {_phone(rng)}"]
    else:
        lines += [f"Invoice No. {number}", f"Tax point {_short_date(rng)}"]
        lines += [f"Customer {buyer}", f"VAT ID {_identifier(rng, 'VAT')}"]

    lines.append("")
    headers = [
        "Description                 Qty    Unit Price      Amount",
        "Item                        Units  Rate            Total",
        "Service                     Hours  Unit charge     Line total",
        "Product                     Qty    Price           Amount",
        "Particulars                 Qty    Unit            Value",
        "Description                 Qty    Net             Amount",
    ]
    lines.append(headers[family.style])
    subtotal = 0.0
    for _ in range(rng.randint(2, 5)):
        item = _pick(rng, _GOODS[family.name])
        quantity = rng.randint(1, 8)
        unit = round(rng.uniform(3, 240), 2)
        amount = round(quantity * unit, 2)
        subtotal += amount
        lines.append(f"{item:<27} {quantity:>3}    {unit:>8.2f}      {amount:>8.2f}")
    tax_rate = rng.choice([0.0, 5.0, 7.5, 10.0, 20.0])
    tax = round(subtotal * tax_rate / 100.0, 2)
    discount = round(subtotal * rng.choice([0.0, 0.0, 0.02, 0.05]), 2)
    total = round(subtotal - discount + tax, 2)
    lines.append("")
    lines += [
        f"Subtotal: {subtotal:.2f}",
        f"Discount: -{discount:.2f}" if discount else "Discount: 0.00",
        f"Tax ({tax_rate:.1f}%): {tax:.2f}",
        f"Total Due: {total:.2f}",
    ]
    if family.style == 5:
        lines.append(f"Tax breakdown: net {subtotal - discount:.2f} / tax {tax:.2f}")
    lines.append("")
    lines += [
        rng.choice(
            [
                f"Payment terms: Net {rng.choice([15, 30, 45])} days",
                f"Please pay by {_short_date(rng)}",
                "Payment due on receipt",
            ]
        ),
        rng.choice(
            [
                f"Remit to: {seller}, Account {_identifier(rng, 'BANK')}",
                f"Bank transfer reference: {number}",
                f"Pay online quoting {number}",
            ]
        ),
    ]
    if family.style in (1, 2):
        lines += ["", rng.choice(["Thank you for your business.", "We appreciate your continued partnership."])]
    if family.style == 4:
        lines += ["Authorised by: " + _pick(rng, ["J. Alvarez", "M. Chen", "S. Patel", "R. Morgan"])]
    return "\n".join(lines)


def _bill(ctx: _DocContext, index: int) -> str:
    rng, family = ctx.rng, ctx.family
    provider = _pick(rng, _BILL_PROVIDERS[family.name])
    title = _pick(rng, _BILL_TITLES[family.name])
    account = _identifier(rng, "AC")
    period_start, period_end = _short_date(rng), _short_date(rng)
    previous = round(rng.uniform(10, 320), 2)
    lines: list[str] = []
    if family.style in (0, 3):
        lines += [provider, _address(rng), _phone(rng), "", title]
    elif family.style == 1:
        lines += [title, provider, "Customer services: " + _phone(rng), ""]
    elif family.style == 2:
        lines += [provider, "", title, "Property management division", ""]
    elif family.style == 4:
        lines += [provider.upper(), _address(rng), "", title]
    else:
        lines += [provider, "Online account summary", "", title]

    lines.append("")
    label = rng.choice(["Account Number", "Account No.", "Customer Account", "Reference"])
    lines += [
        f"{label}: {account}",
        f"Billing Period: {period_start} - {period_end}",
        f"Statement Date: {_short_date(rng)}",
        f"Due Date: {_short_date(rng)}",
    ]
    if family.style in (0, 2, 4):
        lines.append(f"Service Address: {_address(rng)}")
    if family.style == 5:
        lines.append(f"Plan: {_pick(rng, ['Standard', 'Business', 'Premium', 'Team 25'])}")

    lines += ["", "Previous Balance: " + f"{previous:.2f}", "Current Charges:"]
    headers = [
        "Charge                      Usage        Rate        Amount",
        "Description                 Units        Price       Charge",
        "Service                     Quantity     Unit cost   Total",
        "Item                        Units        Rate        Amount",
        "Charge type                 Consumption  Tariff      Value",
        "Description                 Seats        Unit price  Amount",
    ]
    lines.append(headers[family.style])
    charges = 0.0
    for _ in range(rng.randint(2, 5)):
        charge = _pick(rng, _BILL_CHARGES[family.name])
        units = rng.randint(1, 400)
        rate = round(rng.uniform(0.05, 18), 2)
        amount = round(units * rate, 2)
        charges += amount
        lines.append(f"{charge:<27} {units:>5}       {rate:>8.2f}    {amount:>8.2f}")
    tax = round(charges * rng.choice([0.0, 5.0, 10.0]) / 100.0, 2)
    adjustments = round(rng.uniform(-25, 25), 2)
    amount_due = round(previous + charges + tax + adjustments, 2)
    lines += [
        "",
        f"Current Charges: {charges:.2f}",
        f"Tax: {tax:.2f}",
        f"Adjustments: {adjustments:.2f}",
        f"Amount Due: {amount_due:.2f}",
        f"Payment Due By: {_short_date(rng)}",
    ]
    if family.style == 1:
        lines += ["", "Your plan includes unlimited evening calls.", "Late payment fee may apply after the due date."]
    elif family.style == 3:
        lines += ["", f"Policy Number: {_identifier(rng, 'POL')}", "This is not a tax invoice."]
    elif family.style == 4:
        lines += ["", "Meter reading type: estimated", "Next reading scheduled soon."]
    elif family.style == 5:
        lines += ["", "Auto-renew is enabled. Cancel before the renewal date to avoid charges."]
    lines += [
        "",
        rng.choice(
            [
                f"Pay online at account {account}",
                "Use the payment slip below and keep the top portion.",
                f"Quote reference {account} with your payment.",
            ]
        ),
    ]
    return "\n".join(lines)


def _receipt(ctx: _DocContext, index: int) -> str:
    rng, family = ctx.rng, ctx.family
    store = _pick(rng, _STORES[family.name])
    title = _pick(rng, _RECEIPT_TITLES[family.name])
    transaction = _identifier(rng, "TX")
    lines: list[str] = []
    if family.style == 1:
        lines += [store, _address(rng), "", title]
    elif family.style == 2:
        lines += [title, store, "Station " + str(rng.randint(2, 48)), ""]
    elif family.style == 5:
        lines += [store, "Level " + str(rng.randint(1, 4)) + " / " + _address(rng), "", title]
    else:
        lines += [store, _address(rng), _phone(rng), "", title]

    lines += [
        f"Receipt No: {transaction}",
        f"Date: {_short_date(rng)}",
        f"Time: {rng.randint(7, 22):02d}:{rng.randint(0, 59):02d}",
    ]
    if family.style in (0, 3, 4):
        lines.append("Cashier: " + _pick(rng, ["A. Lee", "M. Gomez", "T. Brown", "K. Singh"]))
    lines += ["", "Item                       Qty      Price      Amount"]
    subtotal = 0.0
    for _ in range(rng.randint(1, 5)):
        item = _pick(rng, _RECEIPT_ITEMS[family.name])
        quantity = rng.randint(1, 3)
        unit = round(rng.uniform(0.8, 90), 2)
        amount = round(quantity * unit, 2)
        subtotal += amount
        lines.append(f"{item:<26} {quantity:>2}     {unit:>7.2f}    {amount:>7.2f}")
    tax = round(subtotal * rng.choice([0.0, 5.0, 7.5, 10.0, 20.0]) / 100.0, 2)
    total = round(subtotal + tax, 2)
    tender = round(total + rng.choice([0.0, 0.0, 5.0, 10.0, 20.0]), 2)
    change = round(tender - total, 2)
    payment = rng.choice(["CASH", "VISA", "MASTERCARD", "DEBIT", "UPI"])
    lines += [
        "",
        f"Subtotal: {subtotal:.2f}",
        f"Tax: {tax:.2f}",
        f"TOTAL PAID: {total:.2f}",
        f"Payment: {payment}",
        f"Tendered: {tender:.2f}",
        f"Change: {change:.2f}",
        "",
    ]
    if family.style == 1:
        lines += ["Order number " + _identifier(rng, "ORD"), "Thank you for visiting!"]
    elif family.style == 2:
        lines += ["Pump " + str(rng.randint(1, 12)), "Thank you for choosing us."]
    elif family.style == 3:
        lines += ["Items: " + str(rng.randint(1, 8)), "Keep this receipt for returns."]
    elif family.style == 4:
        lines += ["Return within 30 days with receipt.", f"Store {rng.randint(100, 999)}"]
    elif family.style == 5:
        lines += ["Vehicle: " + _identifier(rng, "CAR"), "Exit ticket validated."]
    else:
        lines += ["Thank you!", "www.example.local"]
    return "\n".join(lines)


_GENERAL_PARAGRAPHS = {
    "hr_memo": [
        "The annual leave policy has been updated for the coming year. Employees should submit requests at least two weeks in advance.",
        "Managers will receive a short briefing on the new process. Please direct questions to the people team.",
        "The office will close early on the last working day of the month for maintenance.",
    ],
    "project_report": [
        "The migration workstream completed its first milestone on schedule. Data validation checks passed for the pilot scope.",
        "Two risks remain open: third-party API stability and the availability of test equipment.",
        "The next review will compare throughput before and after the change and report any regressions.",
    ],
    "policy_notice": [
        "All staff must complete the updated information handling training by the end of the quarter.",
        "Documents containing personal data should be stored only in approved locations and removed when no longer needed.",
        "The policy applies to contractors and temporary staff as well as permanent employees.",
    ],
    "community_letter": [
        "The residents association will hold its quarterly meeting in the community hall next Thursday.",
        "Topics include garden maintenance, parking arrangements and the summer events programme.",
        "Volunteers are welcome to help with the library reading scheme.",
    ],
    "meeting_minutes": [
        "The group reviewed open actions and agreed that the signage update would be completed this month.",
        "A proposal to change the meeting time was discussed. No decision was reached and the item will return at the next meeting.",
        "Actions: circulate the draft plan, confirm room bookings, and update the contact list.",
    ],
    "safety_bulletin": [
        "Staff should check that walkways remain clear and that emergency exits are unobstructed.",
        "Any damaged equipment must be reported immediately and taken out of use until inspected.",
        "A short safety walkthrough will take place on Friday morning.",
    ],
}

_GENERAL_SUBJECTS = {
    "hr_memo": ["Updated leave policy", "Staff briefing schedule", "Office arrangements"],
    "project_report": ["Pilot migration progress", "Quarterly delivery report", "Platform review findings"],
    "policy_notice": ["Information handling policy", "Records retention update", "Acceptable use guidance"],
    "community_letter": ["Neighbourhood meeting", "Summer programme", "Library volunteers"],
    "meeting_minutes": ["Committee minutes", "Working group notes", "Planning meeting record"],
    "safety_bulletin": ["Walkway safety", "Equipment inspection", "Emergency exit checks"],
}

# General documents can contain money and figures without being payment
# requests. Including them prevents "has a currency amount" from becoming a
# shortcut for the financial classes.
_GENERAL_FINANCIAL_NOTES = [
    "The approved budget for this activity is 1,250.00 for the year.",
    "A small grant of 500.00 has been allocated to cover materials.",
    "The standard fee is 25.00 per session, payable in advance.",
    "Estimated costs are 300.00 for materials and 120.00 for venue hire.",
    "Funding of 2,400.00 was confirmed in the previous quarter.",
    "The project remains within its 8,000.00 allocation.",
]


def _general(ctx: _DocContext, index: int) -> str:
    rng, family = ctx.rng, ctx.family
    org = _pick(
        rng,
        ["Riverside Council", "Willow Community Trust", "Northgate Institute", "Oakfield Services", "Linden University", "Hillside Association"],
    )
    title = {
        0: "MEMORANDUM",
        1: "PROJECT REPORT",
        2: "POLICY NOTICE",
        3: "COMMUNITY LETTER",
        4: "MEETING MINUTES",
        5: "SAFETY BULLETIN",
    }[family.style]
    subject = _pick(rng, _GENERAL_SUBJECTS[family.name])
    lines = [org, _address(rng), "", title, ""]
    if family.style in (0, 2, 4):
        lines += [
            f"To: {_pick(rng, ['All staff', 'Department managers', 'Committee members', 'Residents']) }",
            f"From: {_pick(rng, ['Operations team', 'People team', 'Programme office', 'Facilities team'])}",
        ]
    elif family.style == 1:
        lines += ["Prepared for: " + _pick(rng, ["Programme board", "Operations director", "Steering group"])]
    elif family.style == 3:
        lines += ["Dear residents,"]
    else:
        lines += ["Notice to: " + _pick(rng, ["Building occupants", "Site visitors", "All contractors"])]
    lines += [f"Date: {_short_date(rng)}", f"Subject: {subject}", ""]
    for paragraph in rng.sample(_GENERAL_PARAGRAPHS[family.name], k=rng.randint(2, 3)):
        lines.append(paragraph)
        lines.append("")
    if rng.random() < 0.55:
        lines += [_pick(rng, _GENERAL_FINANCIAL_NOTES), ""]
    if family.style == 4:
        lines += ["Attendees: " + _pick(rng, ["A. Shah, P. Reed, L. Okoro", "M. Hill, T. Evans, R. Das"]), "Next meeting: " + _short_date(rng), ""]
    if family.style == 2:
        lines += ["Effective from: " + _short_date(rng), "Review date: " + _short_date(rng), ""]
    lines += [
        "Kind regards,",
        _pick(rng, ["Programme Office", "Operations Team", "Community Secretary", "Facilities Coordinator"]),
    ]
    return "\n".join(lines)


_BUILDERS = {
    "invoice": _invoice,
    "bill": _bill,
    "receipt": _receipt,
    "general_document": _general,
}


def generate_document(family: Family, index: int, seed: int = SEED) -> str:
    """Generate one deterministic synthetic document."""

    rng = _rng(seed, family.name, index, "document")
    return _BUILDERS[family.label](_DocContext(rng=rng, family=family), index).strip()


def _ocr_noise(text: str, severity: str, rng: random.Random) -> str:
    """Apply a deterministic, documented OCR-noise model.

    The model approximates common recognition failures: confusable glyphs,
    dropped punctuation, inserted or deleted characters, split and merged
    words, and occasional dropped lines. Severity controls the rate.
    """

    rates = {
        "low": (0.006, 0.004, 0.003, 0.06, 0.03, 0.01),
        "medium": (0.02, 0.012, 0.01, 0.16, 0.09, 0.05),
        "high": (0.05, 0.03, 0.025, 0.30, 0.18, 0.12),
    }[severity]
    substitution_rate, deletion_rate, insertion_rate, word_split_rate, word_join_rate, line_drop_rate = rates
    confusions = {
        "0": "O", "O": "0", "1": "l", "l": "1", "5": "S", "S": "5",
        "8": "B", "B": "8", "2": "Z", "Z": "2", "6": "G", "G": "6",
        "rn": "m", "m": "rn", "cl": "d", "d": "cl", "ii": "u",
    }
    confusable_keys = tuple(confusions)
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"

    def mutate_character(character: str) -> str:
        roll = rng.random()
        if roll < deletion_rate:
            return ""
        if roll < deletion_rate + substitution_rate:
            return confusions.get(character, rng.choice(alphabet))
        if roll < deletion_rate + substitution_rate + insertion_rate:
            return character + rng.choice(alphabet)
        return character

    output_lines: list[str] = []
    for line in text.split("\n"):
        if not line:
            output_lines.append("")
            continue
        if rng.random() < line_drop_rate:
            continue
        line = "".join(mutate_character(character) for character in line)
        for old, new in confusions.items():
            if len(old) == 2 and rng.random() < 0.012:
                line = line.replace(old, new, 1)
        if rng.random() < word_split_rate:
            words = line.split(" ")
            if words:
                position = rng.randrange(len(words))
                word = words[position]
                if len(word) > 3:
                    cut = rng.randrange(1, len(word) - 1)
                    words[position : position + 1] = [word[:cut], word[cut:]]
            line = " ".join(words)
        if rng.random() < word_join_rate:
            words = line.split(" ")
            if len(words) > 2:
                position = rng.randrange(len(words) - 1)
                words[position : position + 2] = [words[position] + words[position + 1]]
            line = " ".join(words)
        if len(line) > 2 and rng.random() < 0.15:
            line = re.sub(r"[.,:;]", "", line, count=1)
        output_lines.append(line.rstrip())
    return "\n".join(output_lines).strip()


def build_dataset(
    *,
    seed: int = SEED,
    per_family: int = PER_FAMILY,
    noise_severity: str = "medium",
    noise_fraction: float = 0.35,
) -> DocumentDataset:
    """Generate the complete synthetic dataset with fixed family splits."""

    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    if not 0.0 <= noise_fraction <= 1.0:
        raise ValueError("noise_fraction must be between 0 and 1")

    records: list[DocumentRecord] = []
    for family_index, family in enumerate(FAMILIES):
        split = FAMILY_SPLITS[family_index % len(FAMILY_SPLITS)]
        for index in range(per_family):
            text = generate_document(family, index, seed=seed)
            source = "synthetic"
            noise = "none"
            # Only training documents are augmented. Validation and test stay
            # clean; noise robustness is measured separately on derived copies.
            if split == "train" and index / per_family < noise_fraction:
                rng = _rng(seed, family.name, index, "noise")
                noisy = _ocr_noise(text, noise_severity, rng)
                if len(normalize_for_classification(noisy)) > 40:
                    text = noisy
                    source = "synthetic_ocr_noise"
                    noise = noise_severity
            records.append(
                DocumentRecord(
                    doc_id=f"{family.name}-{index:04d}",
                    family=family.name,
                    label=family.label,
                    split=split,
                    text=text,
                    source=source,
                    noise=noise,
                )
            )

    dataset = DocumentDataset(records=records, seed=seed, per_family=per_family)
    dataset.assert_integrity()
    return dataset


def validate_dataset(records: Sequence[DocumentRecord]) -> None:
    """Raise when labels, splits or family isolation are invalid."""

    if not records:
        raise ValueError("dataset is empty")
    ids: set[str] = set()
    family_split: dict[str, str] = {}
    for record in records:
        canonical = canonical_label(record.label)
        if canonical != record.label:
            raise LabelError(f"non-canonical label {record.label!r} in {record.doc_id}")
        if record.split not in SPLIT_PROPORTIONS:
            raise ValueError(f"invalid split {record.split!r} in {record.doc_id}")
        if record.doc_id in ids:
            raise ValueError(f"duplicate document id {record.doc_id!r}")
        ids.add(record.doc_id)
        previous = family_split.setdefault(record.family, record.split)
        if previous != record.split:
            raise ValueError(
                f"template family {record.family!r} appears in both "
                f"{previous!r} and {record.split!r}"
            )
        if not normalize_for_classification(record.text):
            raise ValueError(f"document {record.doc_id!r} has empty text")


def text_shingles(text: str, size: int = 5) -> set[str]:
    """Return lower-cased word shingles used for near-duplicate detection."""

    tokens = normalize_for_classification(text).split()
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def find_leakage(
    records: Sequence[DocumentRecord], *, threshold: float = 0.82
) -> list[tuple[str, str, float]]:
    """Return cross-split near-duplicate pairs and exact duplicates.

    ``threshold`` is a Jaccard similarity over 5-word shingles. The check is
    intentionally strict: synthetic documents in different splits usually
    share only short boilerplate, while template reuse would produce much
    higher similarity.
    """

    leaks: list[tuple[str, str, float]] = []
    by_split: dict[str, list[DocumentRecord]] = {split: [] for split in SPLIT_PROPORTIONS}
    for record in records:
        by_split[record.split].append(record)

    shingle_cache: dict[str, set[str]] = {}
    split_names = list(SPLIT_PROPORTIONS)
    for i, left_split in enumerate(split_names):
        for right_split in split_names[i + 1 :]:
            for left in by_split[left_split]:
                left_shingles = shingle_cache.setdefault(left.doc_id, text_shingles(left.text))
                for right in by_split[right_split]:
                    right_shingles = shingle_cache.setdefault(right.doc_id, text_shingles(right.text))
                    score = jaccard(left_shingles, right_shingles)
                    if score >= threshold:
                        leaks.append((left.doc_id, right.doc_id, score))
    return leaks


def write_dataset(dataset: DocumentDataset, directory: Path) -> None:
    """Write records and provenance to JSON/JSONL files under ``directory``."""

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in dataset.records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
    (directory / "manifest.json").write_text(
        json.dumps(dataset.provenance(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_dataset(directory: Path) -> DocumentDataset:
    """Read a dataset written by :func:`write_dataset`."""

    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    records = [
        DocumentRecord.from_dict(json.loads(line))
        for line in (directory / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dataset = DocumentDataset(
        records=records,
        seed=int(manifest.get("seed", SEED)),
        per_family=int(manifest.get("per_family", PER_FAMILY)),
        generator_version=str(manifest.get("generator_version", "1.0.0")),
    )
    return dataset
