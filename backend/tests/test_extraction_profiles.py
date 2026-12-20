"""Document profiles and generic full-text extraction tests (E08 / #17).

Covers expanded profile labels beyond the MVP four, unknown/review fallback,
template-metadata profile selection, generic profile structure (full text,
sections, key-values, entities, tables) and the classification-independent
full-text path.
"""

from __future__ import annotations

from app.services.extraction.layout import reconstruct_layout
from app.services.extraction.profiles import (
    EXPANDED_PROFILE_KEYS,
    MVP_CLASSIFICATION_LABELS,
    PROFILE_KEYS,
    detect_profile,
    detect_sections,
    generic_profile_result,
)
from app.services.extraction.template_engine import OUTPUT_SCHEMA_VERSION
from tests.helpers import ocr_from_lines


def _pages(lines, page: int = 1):
    return [(page, ocr_from_lines(lines))]


def test_expanded_profiles_cover_beyond_mvp_four():
    # Expanded, built-in profiles beyond invoice/bill/receipt/general_document.
    assert set(EXPANDED_PROFILE_KEYS) <= set(PROFILE_KEYS)
    assert set(EXPANDED_PROFILE_KEYS).isdisjoint(set(MVP_CLASSIFICATION_LABELS))

    cases = {
        "letter": [
            "Acme Corp",
            "123 Market Street",
            "Dear Ms Patel,",
            "Thank you for your enquiry. We are pleased to confirm.",
            "Yours sincerely,",
            "J Smith",
        ],
        "memo": [
            "MEMORANDUM",
            "To: All Staff",
            "From: HR Department",
            "Subject: Holiday Schedule",
            "Please note the office will be closed next week.",
        ],
        "notice": [
            "PUBLIC NOTICE",
            "Please note that the parking area will be closed.",
            "Hereby informed that repairs begin on Monday.",
        ],
        "report": [
            "Quarterly Report",
            "Executive Summary",
            "The findings show steady growth across regions.",
            "Conclusion: the trend is expected to continue.",
            "Recommendations: expand the pilot programme.",
        ],
        "form": [
            "Application Form",
            "Form No: AF-2026-11",
            "Applicant: Jane Doe",
            "Date of Birth: 1998-04-02",
            "Please fill all fields and sign below.",
        ],
    }
    for profile, lines in cases.items():
        decision = detect_profile("\n".join(lines))
        assert decision.profile == profile, (profile, decision.to_dict())
        assert decision.source == "rule_based"
        assert decision.confidence is not None

    table_doc = detect_profile(
        "Item List\nDescription Qty Unit Price Amount\nNotebook 3 1.50 4.50"
    )
    assert table_doc.profile == "table_document"


def test_unknown_document_falls_back_to_generic_with_review():
    gibberish = "zxqv blorp 42 qwerty plugh xyzzy frobnicate"
    decision = detect_profile(gibberish)
    assert decision.profile == "generic"
    assert decision.review_required is True
    assert decision.reasons == ["no_profile_keywords_matched"]
    assert decision.profile in PROFILE_KEYS


def test_ambiguous_profile_match_requires_review():
    text = "NOTICE\nInvoice\nReport\n"
    decision = detect_profile(text)
    assert decision.review_required is True
    assert "ambiguous_profile_match" in decision.reasons


def test_classification_metadata_enriches_profile():
    decision = detect_profile("some text", classification_category="invoice")
    assert decision.profile == "invoice"
    assert decision.source == "classifier"
    assert decision.method == "classifier_metadata"

    # Unknown classifier labels never break profile selection.
    decision = detect_profile("Dear Sam,", classification_category="nonsense_label")
    assert decision.profile == "letter"
    assert decision.source == "rule_based"


def test_template_meta_profile_selection_and_unknown_fallback():
    decision = detect_profile("any text", template_profile="memo")
    assert decision.profile == "memo"
    assert decision.source == "template"
    assert decision.review_required is False

    unknown = detect_profile("any text", template_profile="not_a_profile")
    assert unknown.profile == "generic"
    assert unknown.review_required is True
    assert "unknown_template_profile" in unknown.reasons


def test_generic_profile_returns_full_text_and_structured_output():
    lines = [
        "ACME LOGISTICS",
        "Dear Mr Rao,",
        "Reference: GR-2026-77",
        "Shipment Date: 2026-11-05",
        "Contact: dispatch@acme-logistics.example",
        "Please collect the consignment from the depot.",
        "Regards,",
        "Operations Team",
    ]
    result = generic_profile_result(_pages(lines), original_text="\n".join(lines))

    assert result["kind"] == "profile"
    assert result["schema_version"] == OUTPUT_SCHEMA_VERSION
    assert "Dear Mr Rao" in result["full_text"]
    assert result["profile"]["profile"] == "letter"
    assert result["classification"] is None  # classification-independent path

    key_values = result["key_values"]
    reference = next(kv for kv in key_values if kv["label"] == "Reference")
    assert reference["value"] == "GR-2026-77"
    assert reference["evidence"]["bbox"]
    assert reference["confidence"] is not None

    assert any(entity["type"] == "email" for entity in result["entities"])
    email = next(e for e in result["entities"] if e["type"] == "email")
    assert email["source"] == "rule_based"
    assert email["evidence"] and email["evidence"][0]["bbox"]
    assert any(entity["type"] == "date" for entity in result["entities"])

    assert isinstance(result["sections"], list)
    assert isinstance(result["text_blocks"], list)
    assert result["line_count"] > 0
    assert result["review"]["required"] in (True, False)


def test_generic_profile_works_without_any_classification():
    # The full-text path never consults the classifier: no classification
    # argument, unknown/low-confidence documents still produce full text.
    lines = ["Some unusual document", "with arbitrary printed content", "12345"]
    result = generic_profile_result(_pages(lines))
    assert "Some unusual document" in result["full_text"]
    assert result["classification"] is None
    assert result["page_count"] == 1
    assert result["profile"]["profile"] in PROFILE_KEYS


def test_generic_profile_attaches_classification_as_metadata_only():
    lines = ["Dear Sam,", "Thanks for the note.", "Best regards,"]
    result = generic_profile_result(
        _pages(lines),
        classification={
            "category": "general_document",
            "confidence": 0.42,
            "review_required": True,
        },
    )
    # Full text still produced even though classification requires review.
    assert "Thanks for the note" in result["full_text"]
    assert result["classification"]["category"] == "general_document"
    assert "classification_review_required" in result["review"]["reasons"]
    assert result["profile"]["source"] == "classifier"


def test_generic_tables_are_detected_where_possible():
    # Rows are padded so value columns line up under the header columns
    # (the deterministic matcher assigns cells by x-position).
    lines = [
        "Stock List",
        "Description Qty Price Amount",
        "Paper clips  4  1.25  5.00",
        "Staples      6  2.00  12.00",
    ]
    result = generic_profile_result(_pages(lines))
    assert result["tables"], result["tables"]
    table = result["tables"][0]
    assert table["row_count"] == 2
    row = table["rows"][0]
    assert row["cells"]["description"]["value"] == "Paper clips"
    assert row["cells"]["quantity"]["value"] == "4"
    assert row["cells"]["unit_price"]["value"] == "1.25"
    assert row["cells"]["amount"]["value"] == "5.00"
    assert row["cells"]["description"]["evidence"]
    assert row["cells"]["amount"]["confidence"] is not None


def test_detect_sections_finds_headings_with_evidence():
    lines = [
        "Introduction",
        "This section introduces the topic at hand.",
        "Methodology",
        "We describe the method used for collection.",
    ]
    sections = detect_sections(reconstruct_layout(_pages(lines)))
    headings = [section["heading"] for section in sections]
    assert headings == ["Introduction", "Methodology"]
    assert all(section["evidence"]["bbox"] for section in sections)
    assert all(section["lines"] >= 1 for section in sections)
