"""Schema/template registry package (E06 / #15).

Public surface:

- ``schema``: definition models, validation and checksums;
- ``builtins``: built-in template definitions (plain data);
- ``service``: versioned CRUD over the ``template_versions`` table.
"""

from app.services.templates.builtins import BUILTIN_TEMPLATES, FINANCIAL_TEMPLATE
from app.services.templates.schema import (
    BUILTIN_PREFIX,
    FIELD_TYPES,
    TEMPLATE_STATUSES,
    TemplateSchema,
    TemplateValidationError,
    validate_definition,
)
from app.services.templates.service import (
    TemplateConflictError,
    TemplateNotFoundError,
    create_template,
    ensure_builtin_templates,
    get_template,
    list_templates,
    list_versions,
    set_status,
    update_template,
)

__all__ = [
    "BUILTIN_PREFIX",
    "BUILTIN_TEMPLATES",
    "FIELD_TYPES",
    "FINANCIAL_TEMPLATE",
    "TEMPLATE_STATUSES",
    "TemplateConflictError",
    "TemplateNotFoundError",
    "TemplateSchema",
    "TemplateValidationError",
    "create_template",
    "ensure_builtin_templates",
    "get_template",
    "list_templates",
    "list_versions",
    "set_status",
    "update_template",
    "validate_definition",
]
