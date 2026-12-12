"""Generic fallback extraction and orchestration tests."""

from __future__ import annotations

from app.services.extraction import extract_document
from tests.helpers import ocr_from_lines


def test_generic_document_returns_key_values_and_contacts() -> None:
    ocr = ocr_from_lines(
        [
            "MEMORANDUM",
            "To: All staff",
            "Date: 2026-12-01",
            "Subject: Leave policy update",
            "Contact: hr@example.com or +1 555 123 4567",
            "The approved budget is $1,250.00 for the year.",
            "Kind regards",
        ]
    )
    result = extract_document(
        [(0, ocr)],
        category="general_document",
        route="generic_extraction",
        original_text=ocr.text,
    )
    assert result.financial is False
    assert result.fields == {}
    assert result.validation.status == "not_applicable"
    labels = {item["label"] for item in result.generic["key_values"]}
    assert {"To", "Date", "Subject", "Contact"} <= labels
    assert any(item["normalized"] == "2026-12-01" for item in result.generic["dates"])
    assert any(item["value"] == "1250.00" for item in result.generic["amounts"])
    assert result.generic["emails"][0]["value"] == "hr@example.com"
    assert result.generic["phones"][0]["value"] == "+1 555 123 4567"
    assert "2026-12-01" not in [item["value"] for item in result.generic["phones"]]


def test_generic_text_blocks_are_built() -> None:
    ocr = ocr_from_lines(["Title", "First paragraph line", "Second paragraph line"])
    result = extract_document(
        [(0, ocr)],
        category="general_document",
        route="generic_extraction",
        original_text=ocr.text,
    )
    assert result.generic["text_blocks"]
    assert "First paragraph line" in result.generic["text_blocks"][0]


def test_original_ocr_text_is_preserved() -> None:
    ocr = ocr_from_lines(["ACME", "Invoice No: INV-1", "Total Due: 5.00"])
    result = extract_document(
        [(0, ocr)], category="invoice", route="financial_extraction"
    )
    assert result.original_text == ocr.text
    assert "Total Due: 5.00" in result.original_text
    assert result.page_count == 1


def test_classification_review_is_carried_into_extraction_review() -> None:
    ocr = ocr_from_lines(
        ["ACME", "Invoice No: INV-1", "Date: 2026-12-01", "Total Due: 5.00"]
    )
    result = extract_document(
        [(0, ocr)],
        category="invoice",
        route="generic_extraction",
        classification_review_required=True,
    )
    assert result.review_required is True
    assert "classification_review_required" in result.review["reasons"]


def test_multiple_pages_are_supported() -> None:
    first = ocr_from_lines(["ACME", "Invoice No: INV-1", "Date: 2026-12-01"])
    second = ocr_from_lines(["Total Due: 5.00"])
    result = extract_document(
        [(0, first), (1, second)],
        category="invoice",
        route="financial_extraction",
    )
    assert result.page_count == 2
    assert result.fields["total"].value == "5.00"
    assert result.fields["total"].evidence[0].page == 1


def test_schema_describes_supported_contract() -> None:
    from app.services.extraction import extraction_schema

    schema = extraction_schema()
    names = {field["name"] for field in schema["fields"]}
    assert "total" in names and "line_items" in schema
    assert schema["line_items"]["fields"] == [
        "description",
        "quantity",
        "unit_price",
        "amount",
    ]
    assert len(schema["validation"]["checks"]) == 3


def test_extraction_runs_with_network_disabled(monkeypatch) -> None:
    import socket

    def blocked(*args, **kwargs):
        raise OSError("network access disabled for offline verification")

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    ocr = ocr_from_lines(
        [
            "ACME",
            "Invoice No: INV-1",
            "Date: 2026-12-01",
            "Subtotal: 5.00",
            "Total Due: 5.00",
        ]
    )
    result = extract_document(
        [(0, ocr)], category="invoice", route="financial_extraction"
    )
    assert result.fields["total"].value == "5.00"
    assert result.validation.status == "ok"
