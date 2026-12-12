"""Operational document-classification label definitions.

The label set is deliberately small and defined by the *purpose* of the
document, not by vocabulary that happens to occur in it:

``invoice``
    A supplier's itemised request for payment from a buyer. Includes tax
    invoices and commercial invoices.

``bill``
    A recurring or one-off demand for payment for a service or utility, with
    an account number and usually a billing period. Includes utility,
    telecom, rent, insurance and subscription bills.

``receipt``
    Evidence that a payment already happened. Usually contains a transaction
    identifier, a payment method and an amount paid.

``general_document``
    Any other printed document (letter, memo, notice, report, minutes,
    policy) that is neither a payment request nor proof of payment.

Ambiguous invoice/bill cases
----------------------------
Some documents call themselves a "statement" or "notice". The operational
rule used by the dataset generator and by evaluation is:

1. If the document has an explicit title such as "INVOICE" or "TAX INVOICE"
   and buyer/supplier invoice identifiers, label it ``invoice``.
2. If it has an explicit title such as "BILL" or "AMOUNT DUE NOTICE" plus a
   service account number and billing period, label it ``bill``.
3. A "statement" is an ``invoice`` when it itemises charges owed for goods
   or work and identifies an invoice number; it is a ``bill`` when it reports
   a recurring service account with an amount due and a payment due date.
4. If the evidence is genuinely mixed or absent, the document is routed to
   human review rather than being given a confident label.
"""

from __future__ import annotations

from typing import Final

LABELS: Final[tuple[str, ...]] = (
    "invoice",
    "bill",
    "receipt",
    "general_document",
)

GENERAL_LABEL: Final[str] = "general_document"

LABEL_DEFINITIONS: Final[dict[str, str]] = {
    "invoice": (
        "Supplier-issued itemised request for payment, identified by invoice "
        "number and buyer/seller details."
    ),
    "bill": (
        "Demand for payment for a service or utility, identified by an "
        "account number and usually a billing period."
    ),
    "receipt": (
        "Proof that a payment already occurred, identified by a transaction "
        "reference, payment method and amount paid."
    ),
    "general_document": (
        "Any other printed document such as a letter, memo, notice, report, "
        "policy or meeting minutes."
    ),
}

# Aliases accepted by dataset builders and internal callers. The public API
# always returns one of ``LABELS``.
LABEL_ALIASES: Final[dict[str, str]] = {
    "invoice": "invoice",
    "tax_invoice": "invoice",
    "commercial_invoice": "invoice",
    "bill": "bill",
    "utility_bill": "bill",
    "receipt": "receipt",
    "sales_receipt": "receipt",
    "general": "general_document",
    "general_document": "general_document",
    "other": "general_document",
    "unknown": "general_document",
}


class LabelError(ValueError):
    """Raised when a label is not part of the supported label set."""


def canonical_label(value: str) -> str:
    """Return the canonical label for ``value`` or raise :class:`LabelError`."""

    if not isinstance(value, str):
        raise LabelError(f"label must be a string, got {type(value).__name__}")
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return LABEL_ALIASES[key]
    except KeyError as exc:
        raise LabelError(
            f"unsupported label {value!r}; expected one of {', '.join(LABELS)}"
        ) from exc


def is_valid_label(value: str) -> bool:
    """Return True when ``value`` is a canonical supported label."""

    return isinstance(value, str) and value in LABELS


def label_index_map() -> dict[str, int]:
    """Return a stable label-to-index mapping used in metric reports."""

    return {label: index for index, label in enumerate(LABELS)}
