"""Template/schema CRUD API tests (E06 / #15).

Covers create/list/read/update/disable behaviour, versioning semantics,
built-in registration through the same model, and validation error responses.
All databases are isolated per test (tmp_path), never the worktree storage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.core import config as config_module
from app.db.models import TemplateVersion
from app.db.session import get_session_factory, init_db, reset_db_state
from app.main import create_app


@pytest.fixture()
def app_ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_url = f"sqlite:///{tmp_path / 'templates.db'}"
    settings = config_module.Settings(
        storage_dir=str(tmp_path / "storage"),
        database_url=db_url,
    )
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    reset_db_state()
    init_db(db_url)
    app = create_app()
    yield app, settings
    reset_db_state()


@pytest.fixture()
def client(app_ctx):
    app, settings = app_ctx
    with TestClient(app) as test_client:
        yield test_client, settings


def _valid_schema() -> dict[str, Any]:
    return {
        "fields": [
            {"key": "title", "label": "Title", "type": "text", "required": True},
            {"key": "amount", "type": "currency", "rules": {"min": 0}},
            {"key": "issued_on", "type": "date"},
            {"key": "priority", "type": "boolean", "default": False},
            {"key": "kind", "type": "select", "options": ["standard", "express"]},
            {
                "key": "items",
                "type": "table",
                "min_rows": 0,
                "max_rows": 50,
                "columns": [
                    {"key": "name", "type": "text", "required": True},
                    {"key": "qty", "type": "number", "rules": {"min": 0}},
                    {"key": "price", "type": "currency"},
                ],
            },
        ],
        "rules": [
            {
                "type": "sum_equals",
                "table": "items",
                "column": "price",
                "target_field": "amount",
                "tolerance": 0.01,
                "message": "Item prices should sum to the amount.",
            }
        ],
    }


def _create(client: TestClient, payload: dict[str, Any] | None = None, **overrides):
    body = {
        "template_id": "test.order",
        "name": "Test order form",
        "description": "Fixture template",
        "schema": _valid_schema(),
    }
    body.update(overrides)
    if payload is not None:
        body = payload
    return client.post("/api/templates", json=body)


def _db_rows(settings) -> list[TemplateVersion]:
    factory = get_session_factory(settings.database_url)
    db = factory()
    try:
        return list(db.scalars(select(TemplateVersion)).all())
    finally:
        db.close()


# --------------------------------------------------------------------------- #
# Create
# --------------------------------------------------------------------------- #

def test_create_persists_first_version(client) -> None:
    test_client, _settings = client
    response = _create(test_client)
    assert response.status_code == 201, response.text
    body = response.json()

    assert body["template_id"] == "test.order"
    assert body["version"] == "1"
    assert body["status"] == "draft"
    assert body["task"] == "extraction"
    assert body["built_in"] is False
    assert len(body["checksum"]) == 64
    assert body["schema"]["fields"][0]["key"] == "title"
    assert body["created_at"] and body["updated_at"]


def test_create_auto_generates_template_id(client) -> None:
    test_client, _settings = client
    response = _create(
        test_client,
        template_id=None,
        name="Shipping Manifest!!",
    )
    assert response.status_code == 201, response.text
    assert response.json()["template_id"] == "shipping-manifest"


def test_create_rejects_duplicate_template_id(client) -> None:
    test_client, _settings = client
    assert _create(test_client).status_code == 201
    second = _create(test_client)
    assert second.status_code == 409
    assert "already exists" in second.json()["detail"]


def test_create_rejects_reserved_builtin_prefix(client) -> None:
    test_client, _settings = client
    response = _create(test_client, template_id="built_in.custom")
    assert response.status_code == 409
    assert "reserved" in response.json()["detail"]


@pytest.mark.parametrize("bad_id", ["UPPER", "-leading", "has space", "a" * 129])
def test_create_rejects_invalid_template_id(client, bad_id: str) -> None:
    test_client, _settings = client
    response = _create(test_client, template_id=bad_id)
    assert response.status_code == 422, response.text


def test_create_rejects_invalid_status(client) -> None:
    test_client, _settings = client
    response = _create(test_client, status="disabled")
    assert response.status_code == 422


# --------------------------------------------------------------------------- #
# Validation errors
# --------------------------------------------------------------------------- #

_INVALID_DEFINITIONS: list[tuple[str, dict[str, Any], str]] = [
    (
        "duplicate field keys",
        {"fields": [{"key": "a", "type": "text"}, {"key": "a", "type": "number"}]},
        "fields[1].key",
    ),
    (
        "unknown field type",
        {"fields": [{"key": "a", "type": "integer"}]},
        "fields[0].type",
    ),
    (
        "pattern rule on number field",
        {"fields": [{"key": "a", "type": "number", "rules": {"pattern": "^x$"}}]},
        "fields[0].rules.pattern",
    ),
    (
        "invalid regular expression",
        {"fields": [{"key": "a", "type": "text", "rules": {"pattern": "([["}}]},
        "fields[0].rules.pattern",
    ),
    (
        "select without options",
        {"fields": [{"key": "a", "type": "select"}]},
        "fields[0].options",
    ),
    (
        "table without columns",
        {"fields": [{"key": "a", "type": "table"}]},
        "fields[0].columns",
    ),
    (
        "min_rows greater than max_rows",
        {
            "fields": [
                {
                    "key": "a",
                    "type": "table",
                    "min_rows": 5,
                    "max_rows": 2,
                    "columns": [{"key": "c", "type": "text"}],
                }
            ]
        },
        "fields[0].min_rows",
    ),
    (
        "unknown document rule type",
        {"fields": [{"key": "a", "type": "text"}], "rules": [{"type": "greater_than"}]},
        "rules[0]",
    ),
    (
        "rule referencing unknown field",
        {
            "fields": [{"key": "a", "type": "text"}],
            "rules": [{"type": "equals", "field_a": "a", "field_b": "missing"}],
        },
        "rules[0].field_b",
    ),
    (
        "sum_equals referencing missing column",
        {
            "fields": [
                {"key": "amt", "type": "currency"},
                {"key": "t", "type": "table", "columns": [{"key": "c", "type": "text"}]},
            ],
            "rules": [
                {"type": "sum_equals", "table": "t", "column": "zz", "target_field": "amt"}
            ],
        },
        "rules[0].column",
    ),
    (
        "extra top-level key",
        {**_valid_schema(), "version": 2},
        "version",
    ),
    (
        "wrong type for required",
        {"fields": [{"key": "a", "type": "text", "required": "yes"}]},
        "fields[0].required",
    ),
    (
        "wrong default type",
        {"fields": [{"key": "a", "type": "text", "default": 5}]},
        "fields[0].default",
    ),
    (
        "bad field key format",
        {"fields": [{"key": "Bad-Key", "type": "text"}]},
        "fields[0].key",
    ),
    (
        "duplicate column keys",
        {
            "fields": [
                {
                    "key": "t",
                    "type": "table",
                    "columns": [
                        {"key": "c", "type": "text"},
                        {"key": "c", "type": "number"},
                    ],
                }
            ]
        },
        "fields[0].columns[1].key",
    ),
    (
        "columns on scalar field",
        {"fields": [{"key": "a", "type": "text", "columns": [{"key": "c", "type": "text"}]}]},
        "fields[0].columns",
    ),
    (
        "options on non-select field",
        {"fields": [{"key": "a", "type": "text", "options": ["x"]}]},
        "fields[0].options",
    ),
    (
        "non-ISO date default",
        {"fields": [{"key": "d", "type": "date", "default": "not-a-date"}]},
        "fields[0].default",
    ),
    (
        "select default not in options",
        {
            "fields": [
                {"key": "s", "type": "select", "options": ["x", "y"], "default": "z"}
            ]
        },
        "fields[0].default",
    ),
    (
        "inverted numeric bounds",
        {"fields": [{"key": "n", "type": "currency", "rules": {"min": 10, "max": 5}}]},
        "fields[0].rules.max",
    ),
]


@pytest.mark.parametrize("name,definition,expected_path", _INVALID_DEFINITIONS)
def test_invalid_schema_definitions_are_rejected(
    client, name: str, definition: dict[str, Any], expected_path: str
) -> None:
    test_client, _settings = client
    response = _create(test_client, schema=definition)
    assert response.status_code == 422, f"{name}: {response.text}"

    errors = response.json()["detail"]["errors"]
    assert isinstance(errors, list) and errors
    assert any(
        error["path"] == expected_path or error["path"].startswith(expected_path)
        for error in errors
    ), f"{name}: expected path {expected_path!r} in {errors}"
    for error in errors:
        assert set(error) == {"path", "message"}


# --------------------------------------------------------------------------- #
# List / read
# --------------------------------------------------------------------------- #

def test_list_includes_builtins_and_user_templates(client) -> None:
    test_client, _settings = client
    _create(test_client)

    body = test_client.get("/api/templates").json()
    ids = {item["template_id"] for item in body["items"]}
    assert "built_in.financial" in ids
    assert "test.order" in ids
    assert body["total"] == len(body["items"])

    order = next(i for i in body["items"] if i["template_id"] == "test.order")
    assert order["latest_version"] == "1"
    assert order["version_count"] == 1
    assert "schema" not in order  # summaries stay light


def test_list_filters_by_status_search_and_disabled(client) -> None:
    test_client, _settings = client
    _create(test_client, template_id="test.alpha", name="Alpha form")
    _create(test_client, template_id="test.beta", name="Beta form", status="active")
    assert test_client.delete("/api/templates/test.beta").status_code == 204

    all_items = test_client.get("/api/templates").json()["items"]
    assert {i["template_id"] for i in all_items} >= {"test.alpha", "test.beta"}

    active = test_client.get("/api/templates", params={"status": "active"}).json()["items"]
    assert {i["template_id"] for i in active} == {
        "built_in.financial",
        "built_in.mediscript",
    }

    disabled = test_client.get("/api/templates", params={"status": "disabled"}).json()["items"]
    assert {i["template_id"] for i in disabled} == {"test.beta"}

    no_disabled = test_client.get(
        "/api/templates", params={"include_disabled": "false"}
    ).json()["items"]
    assert "test.beta" not in {i["template_id"] for i in no_disabled}

    search = test_client.get("/api/templates", params={"q": "alpha"}).json()["items"]
    assert {i["template_id"] for i in search} == {"test.alpha"}


def test_get_returns_latest_and_pinned_versions(client) -> None:
    test_client, _settings = client
    _create(test_client, schema=_valid_schema())
    updated = test_client.put(
        "/api/templates/test.order",
        json={"schema": {**_valid_schema(), "meta": {"rev": 2}}},
    )
    assert updated.status_code == 200, updated.text

    latest = test_client.get("/api/templates/test.order")
    assert latest.status_code == 200
    assert latest.json()["version"] == "2"
    assert latest.json()["schema"]["meta"] == {"rev": 2}

    pinned = test_client.get("/api/templates/test.order", params={"version": "1"})
    assert pinned.status_code == 200
    assert pinned.json()["version"] == "1"
    assert "meta" not in pinned.json()["schema"] or pinned.json()["schema"].get("meta") is None
    assert pinned.json()["checksum"] != latest.json()["checksum"]


def test_get_unknown_template_or_version_is_404(client) -> None:
    test_client, _settings = client
    _create(test_client)

    assert test_client.get("/api/templates/nope").status_code == 404
    assert (
        test_client.get("/api/templates/test.order", params={"version": "99"}).status_code
        == 404
    )
    assert (
        test_client.get("/api/templates/test.order", params={"version": "abc"}).status_code
        == 422
    )
    assert test_client.get("/api/templates/nope/versions").status_code == 404


# --------------------------------------------------------------------------- #
# Update / versioning
# --------------------------------------------------------------------------- #

def test_update_appends_version_and_preserves_history(client) -> None:
    test_client, _settings = client
    _create(test_client)
    v1 = test_client.get("/api/templates/test.order").json()

    changed = _valid_schema()
    changed["fields"][0]["label"] = "Order title"
    update = test_client.put(
        "/api/templates/test.order", json={"schema": changed, "status": "active"}
    )
    assert update.status_code == 200, update.text
    v2 = update.json()

    assert v2["version"] == "2"
    assert v2["status"] == "active"  # explicitly provided
    assert v2["name"] == v1["name"]  # metadata inherited
    assert v2["description"] == v1["description"]
    assert v2["checksum"] != v1["checksum"]

    # Historical version 1 is untouched.
    pinned = test_client.get("/api/templates/test.order", params={"version": "1"}).json()
    assert pinned == v1

    # And a third version continues the sequence.
    third = test_client.put("/api/templates/test.order", json={"schema": changed})
    assert third.json()["version"] == "3"


def test_update_missing_template_is_404(client) -> None:
    test_client, _settings = client
    response = test_client.put("/api/templates/ghost", json={"schema": _valid_schema()})
    assert response.status_code == 404


def test_update_with_invalid_schema_is_422(client) -> None:
    test_client, _settings = client
    _create(test_client)
    response = test_client.put(
        "/api/templates/test.order",
        json={"schema": {"fields": [{"key": "a", "type": "text"}, {"key": "a", "type": "text"}]}},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["errors"][0]["path"] == "fields[1].key"

    # Failed update must not create a version.
    versions = test_client.get("/api/templates/test.order/versions").json()
    assert versions["total"] == 1


def test_versions_endpoint_lists_full_history(client) -> None:
    test_client, _settings = client
    _create(test_client)
    test_client.put("/api/templates/test.order", json={"schema": _valid_schema()})
    test_client.put("/api/templates/test.order", json={"schema": _valid_schema()})

    body = test_client.get("/api/templates/test.order/versions").json()
    assert body["total"] == 3
    assert [item["version"] for item in body["items"]] == ["1", "2", "3"]
    assert all(item["checksum"] for item in body["items"])
    assert all("schema" not in item for item in body["items"])


# --------------------------------------------------------------------------- #
# Disable / status lifecycle
# --------------------------------------------------------------------------- #

def test_delete_soft_disables_and_keeps_versions(client) -> None:
    test_client, _settings = client
    _create(test_client)
    test_client.put("/api/templates/test.order", json={"schema": _valid_schema()})

    response = test_client.delete("/api/templates/test.order")
    assert response.status_code == 204

    latest = test_client.get("/api/templates/test.order").json()
    assert latest["status"] == "disabled"
    assert latest["version"] == "2"  # no new version, no deletion

    versions = test_client.get("/api/templates/test.order/versions").json()
    assert versions["total"] == 2  # history preserved

    # Re-enable through the status endpoint.
    patched = test_client.patch("/api/templates/test.order", json={"status": "active"})
    assert patched.status_code == 200
    assert patched.json()["status"] == "active"
    assert test_client.get("/api/templates/test.order/versions").json()["total"] == 2


def test_delete_unknown_template_is_404(client) -> None:
    test_client, _settings = client
    assert test_client.delete("/api/templates/ghost").status_code == 404


def test_patch_rejects_unknown_status(client) -> None:
    test_client, _settings = client
    _create(test_client)
    response = test_client.patch("/api/templates/test.order", json={"status": "archived"})
    assert response.status_code == 422


# --------------------------------------------------------------------------- #
# Built-in financial template
# --------------------------------------------------------------------------- #

def test_built_in_financial_template_is_registered_through_same_model(client) -> None:
    test_client, settings = client
    response = test_client.get("/api/templates/built_in.financial")
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["built_in"] is True
    assert body["version"] == "1"
    assert body["status"] == "active"
    assert body["task"] == "extraction"
    assert len(body["checksum"]) == 64

    fields = {f["key"]: f for f in body["schema"]["fields"]}
    # MVP financial field set represented as data, not code.
    for key in ("merchant", "customer", "document_id", "document_date", "total", "currency"):
        assert key in fields, key
    assert fields["total"]["type"] == "currency"
    assert fields["total"]["required"] is True
    line_items = fields["line_items"]
    assert line_items["type"] == "table"
    assert {c["key"] for c in line_items["columns"]} == {
        "description",
        "quantity",
        "unit_price",
        "amount",
    }
    assert body["schema"]["rules"][0]["type"] == "sum_equals"
    assert body["schema"]["rules"][0]["table"] == "line_items"


def test_builtin_registration_is_idempotent(client) -> None:
    test_client, settings = client
    test_client.get("/api/templates")
    test_client.get("/api/templates")
    _create(test_client)

    builtin_rows = [
        row for row in _db_rows(settings) if row.template_id == "built_in.financial"
    ]
    assert len(builtin_rows) == 1
    assert builtin_rows[0].version == "1"


def test_builtin_can_be_versioned_like_any_template(client) -> None:
    test_client, _settings = client
    test_client.get("/api/templates")

    updated = test_client.put(
        "/api/templates/built_in.financial",
        json={"schema": {**_valid_schema(), "meta": {"locale": "en"}}},
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["version"] == "2"
    assert updated.json()["built_in"] is True

    # Version 1 remains readable.
    pinned = test_client.get(
        "/api/templates/built_in.financial", params={"version": "1"}
    ).json()
    assert pinned["version"] == "1"
    assert pinned["built_in"] is True
    field_keys = {f["key"] for f in pinned["schema"]["fields"]}
    assert "merchant" in field_keys
