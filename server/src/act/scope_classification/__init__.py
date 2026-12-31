"""Context-aware GHG Scope 1 / 2 / 3 classification."""

from act.scope_classification.classifier import (
    EmissionScope,
    OrganizationalContext,
    ScopeClassificationResult,
    classify_scope,
)

__all__ = [
    "EmissionScope",
    "OrganizationalContext",
    "ScopeClassificationResult",
    "classify_scope",
]
