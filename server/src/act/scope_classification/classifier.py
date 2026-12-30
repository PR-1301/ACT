"""Context-aware GHG Scope 1 / 2 / 3 classification (FR-011).

Document type or fuel name alone MUST NOT assign a definitive Scope without
sufficient organizational ownership, control, or accounting-method context.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from act.activity_classification import ActivityType, ClassifiedActivity


class EmissionScope(str, Enum):
    """GHG Protocol emission scope (plus ``UNCLASSIFIED`` when context is missing)."""

    SCOPE_1 = "scope_1"
    SCOPE_2 = "scope_2"
    SCOPE_3 = "scope_3"
    UNCLASSIFIED = "unclassified"


class OrganizationalContext(BaseModel):
    """Organizational ownership, control, and accounting methodology context."""

    asset_control: Literal[
        "owned_or_controlled",
        "leased_operational_control",
        "third_party",
        "unknown",
    ] = "unknown"
    purchase_purpose: Literal[
        "direct_combustion",
        "third_party_transport",
        "purchased_energy",
        "employee_business_travel",
        "upstream_value_chain",
        "downstream_value_chain",
        "resale_or_reimbursement",
        "unknown",
    ] = "unknown"
    energy_purchased_from_external_utility: bool | None = None
    refrigerant_source_owned_or_controlled: bool | None = None
    water_accounting_method: Literal[
        "scope_3_upstream_supply",
        "out_of_scope",
        "unknown",
    ] = "unknown"
    manual_scope_override: EmissionScope | None = None
    manual_override_reason: str | None = None


class ScopeClassificationResult(BaseModel):
    """Audit-ready Scope assignment linked to a ``ClassifiedActivity``."""

    activity_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    activity_type: ActivityType
    scope: EmissionScope
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1)
    review_status: Literal["classified", "requires_review", "manually_overridden"]
    requires_review: bool
    missing_context_fields: list[str] = Field(default_factory=list)


_FUEL_ACTIVITIES: frozenset[ActivityType] = frozenset(
    {
        ActivityType.FUEL_COMBUSTION_PETROL,
        ActivityType.FUEL_COMBUSTION_DIESEL,
        ActivityType.FUEL_COMBUSTION_LPG,
        ActivityType.FUEL_COMBUSTION_NATURAL_GAS,
        ActivityType.FUEL_COMBUSTION_OTHER,
    }
)
_PURCHASED_ENERGY_ACTIVITIES: frozenset[ActivityType] = frozenset(
    {
        ActivityType.PURCHASED_ELECTRICITY,
        ActivityType.PURCHASED_STEAM,
        ActivityType.PURCHASED_HEATING,
        ActivityType.PURCHASED_COOLING,
    }
)
_CONTROLLED_ASSET_VALUES: frozenset[str] = frozenset(
    {"owned_or_controlled", "leased_operational_control"}
)


def classify_scope(
    activity: ClassifiedActivity,
    context: OrganizationalContext | None = None,
) -> ScopeClassificationResult:
    """Assign GHG Scope using both the activity and organizational context."""
    ctx = context if context is not None else OrganizationalContext()

    # 1. Explicit manual override (audit trail preserved).
    if ctx.manual_scope_override is not None:
        reason = ctx.manual_override_reason or "Manually assigned by reviewer."
        return ScopeClassificationResult(
            activity_id=activity.activity_id,
            document_id=activity.document_id,
            activity_type=activity.activity_type,
            scope=ctx.manual_scope_override,
            confidence=1.0,
            explanation=f"Manual override applied: {reason}",
            review_status="manually_overridden",
            requires_review=ctx.manual_scope_override == EmissionScope.UNCLASSIFIED,
        )

    act_type = activity.activity_type

    if act_type == ActivityType.UNKNOWN_ACTIVITY:
        return ScopeClassificationResult(
            activity_id=activity.activity_id,
            document_id=activity.document_id,
            activity_type=act_type,
            scope=EmissionScope.UNCLASSIFIED,
            confidence=0.0,
            explanation="Activity type is unknown; cannot assign a Scope.",
            review_status="requires_review",
            requires_review=True,
            missing_context_fields=["activity_type"],
        )

    # 2. Fuel combustion (Scope 1 vs Scope 3 depends strictly on ownership/control).
    if act_type in _FUEL_ACTIVITIES:
        if ctx.purchase_purpose == "resale_or_reimbursement":
            return ScopeClassificationResult(
                activity_id=activity.activity_id,
                document_id=activity.document_id,
                activity_type=act_type,
                scope=EmissionScope.UNCLASSIFIED,
                confidence=0.2,
                explanation="Fuel purchased for resale or reimbursement requires methodology review.",
                review_status="requires_review",
                requires_review=True,
                missing_context_fields=["accounting_boundary"],
            )
        if ctx.asset_control in _CONTROLLED_ASSET_VALUES:
            return ScopeClassificationResult(
                activity_id=activity.activity_id,
                document_id=activity.document_id,
                activity_type=act_type,
                scope=EmissionScope.SCOPE_1,
                confidence=min(0.95, max(0.75, activity.confidence)),
                explanation=(
                    f"Direct fuel combustion ({act_type.value}) in source with "
                    f"asset_control='{ctx.asset_control}'."
                ),
                review_status="requires_review" if activity.requires_review else "classified",
                requires_review=activity.requires_review,
            )
        if ctx.asset_control == "third_party" or ctx.purchase_purpose == "third_party_transport":
            return ScopeClassificationResult(
                activity_id=activity.activity_id,
                document_id=activity.document_id,
                activity_type=act_type,
                scope=EmissionScope.SCOPE_3,
                confidence=min(0.9, max(0.75, activity.confidence)),
                explanation="Fuel used in third-party non-controlled transport/assets.",
                review_status="requires_review" if activity.requires_review else "classified",
                requires_review=activity.requires_review,
            )
        return ScopeClassificationResult(
            activity_id=activity.activity_id,
            document_id=activity.document_id,
            activity_type=act_type,
            scope=EmissionScope.UNCLASSIFIED,
            confidence=0.0,
            explanation=(
                "Cannot assign Scope from fuel document alone; confirm whether the "
                "equipment/vehicle is owned or controlled by the organization or a third party."
            ),
            review_status="requires_review",
            requires_review=True,
            missing_context_fields=["asset_control"],
        )

    # 3. Refrigerants & HVAC maintenance.
    if act_type == ActivityType.REFRIGERANT_LEAKAGE_OR_SERVICE:
        if ctx.refrigerant_source_owned_or_controlled is True or ctx.asset_control in _CONTROLLED_ASSET_VALUES:
            return ScopeClassificationResult(
                activity_id=activity.activity_id,
                document_id=activity.document_id,
                activity_type=act_type,
                scope=EmissionScope.SCOPE_1,
                confidence=0.9,
                explanation="Direct refrigerant leakage/service on organization-controlled HVAC equipment.",
                review_status="requires_review" if activity.requires_review else "classified",
                requires_review=activity.requires_review,
            )
        if ctx.refrigerant_source_owned_or_controlled is False or ctx.asset_control == "third_party":
            return ScopeClassificationResult(
                activity_id=activity.activity_id,
                document_id=activity.document_id,
                activity_type=act_type,
                scope=EmissionScope.SCOPE_3,
                confidence=0.8,
                explanation="Refrigerant service on third-party equipment outside organizational control.",
                review_status="requires_review" if activity.requires_review else "classified",
                requires_review=activity.requires_review,
            )
        return ScopeClassificationResult(
            activity_id=activity.activity_id,
            document_id=activity.document_id,
            activity_type=act_type,
            scope=EmissionScope.UNCLASSIFIED,
            confidence=0.0,
            explanation="Confirm whether HVAC/refrigerant equipment is organization-controlled.",
            review_status="requires_review",
            requires_review=True,
            missing_context_fields=["refrigerant_source_owned_or_controlled"],
        )

    # 4. Purchased electricity, steam, heating, cooling (Scope 2).
    if act_type in _PURCHASED_ENERGY_ACTIVITIES:
        if ctx.energy_purchased_from_external_utility is True or ctx.purchase_purpose == "purchased_energy":
            return ScopeClassificationResult(
                activity_id=activity.activity_id,
                document_id=activity.document_id,
                activity_type=act_type,
                scope=EmissionScope.SCOPE_2,
                confidence=min(0.95, max(0.8, activity.confidence)),
                explanation=f"Externally purchased energy ({act_type.value}) consumed by the organization.",
                review_status="requires_review" if activity.requires_review else "classified",
                requires_review=activity.requires_review,
            )
        return ScopeClassificationResult(
            activity_id=activity.activity_id,
            document_id=activity.document_id,
            activity_type=act_type,
            scope=EmissionScope.UNCLASSIFIED,
            confidence=0.0,
            explanation=(
                "Confirm energy is purchased from an external utility/supplier "
                "(not self-generated on-site fuel) before assigning Scope 2."
            ),
            review_status="requires_review",
            requires_review=True,
            missing_context_fields=["energy_purchased_from_external_utility"],
        )

    # 5. Water (MUST follow explicit accounting methodology, per FR-011).
    if act_type == ActivityType.WATER_SUPPLY_OR_CONSUMPTION:
        if ctx.water_accounting_method == "scope_3_upstream_supply":
            return ScopeClassificationResult(
                activity_id=activity.activity_id,
                document_id=activity.document_id,
                activity_type=act_type,
                scope=EmissionScope.SCOPE_3,
                confidence=0.85,
                explanation="Classified as Scope 3 per selected 'scope_3_upstream_supply' methodology.",
                review_status="requires_review" if activity.requires_review else "classified",
                requires_review=activity.requires_review,
            )
        if ctx.water_accounting_method == "out_of_scope":
            return ScopeClassificationResult(
                activity_id=activity.activity_id,
                document_id=activity.document_id,
                activity_type=act_type,
                scope=EmissionScope.UNCLASSIFIED,
                confidence=0.85,
                explanation="Water activity marked out_of_scope by configured accounting methodology.",
                review_status="classified",
                requires_review=False,
            )
        return ScopeClassificationResult(
            activity_id=activity.activity_id,
            document_id=activity.document_id,
            activity_type=act_type,
            scope=EmissionScope.UNCLASSIFIED,
            confidence=0.0,
            explanation=(
                "Water activities must follow the applicable accounting methodology "
                "rather than automatically being assigned to Scope 3."
            ),
            review_status="requires_review",
            requires_review=True,
            missing_context_fields=["water_accounting_method"],
        )

    # 6. Transportation / freight.
    if act_type in (ActivityType.TRANSPORTATION_SERVICE, ActivityType.FREIGHT_SHIPPING):
        if ctx.asset_control in _CONTROLLED_ASSET_VALUES:
            return ScopeClassificationResult(
                activity_id=activity.activity_id,
                document_id=activity.document_id,
                activity_type=act_type,
                scope=EmissionScope.SCOPE_1,
                confidence=0.85,
                explanation="Transportation performed with organization-owned or controlled vehicles.",
                review_status="requires_review" if activity.requires_review else "classified",
                requires_review=activity.requires_review,
            )
        if ctx.asset_control == "third_party" or ctx.purchase_purpose in (
            "third_party_transport",
            "upstream_value_chain",
            "downstream_value_chain",
        ):
            return ScopeClassificationResult(
                activity_id=activity.activity_id,
                document_id=activity.document_id,
                activity_type=act_type,
                scope=EmissionScope.SCOPE_3,
                confidence=0.9,
                explanation="Third-party transportation/freight outside organizational vehicle control.",
                review_status="requires_review" if activity.requires_review else "classified",
                requires_review=activity.requires_review,
            )
        return ScopeClassificationResult(
            activity_id=activity.activity_id,
            document_id=activity.document_id,
            activity_type=act_type,
            scope=EmissionScope.UNCLASSIFIED,
            confidence=0.0,
            explanation="Confirm whether vehicles are organization-controlled or operated by a third party.",
            review_status="requires_review",
            requires_review=True,
            missing_context_fields=["asset_control"],
        )

    # 7. Business travel, waste, purchased goods/materials (Scope 3 when confirmed).
    if act_type in (
        ActivityType.BUSINESS_TRAVEL,
        ActivityType.WASTE_DISPOSAL_OR_TREATMENT,
        ActivityType.PURCHASED_GOODS_MATERIALS,
    ):
        if ctx.asset_control == "third_party" or ctx.purchase_purpose in (
            "employee_business_travel",
            "upstream_value_chain",
            "downstream_value_chain",
        ):
            return ScopeClassificationResult(
                activity_id=activity.activity_id,
                document_id=activity.document_id,
                activity_type=act_type,
                scope=EmissionScope.SCOPE_3,
                confidence=min(0.9, max(0.75, activity.confidence)),
                explanation=f"Value-chain activity ({act_type.value}) confirmed outside operational control.",
                review_status="requires_review" if activity.requires_review else "classified",
                requires_review=activity.requires_review,
            )
        return ScopeClassificationResult(
            activity_id=activity.activity_id,
            document_id=activity.document_id,
            activity_type=act_type,
            scope=EmissionScope.UNCLASSIFIED,
            confidence=0.0,
            explanation=(
                f"Confirm value-chain boundary/control context before finalizing Scope 3 "
                f"for '{act_type.value}'."
            ),
            review_status="requires_review",
            requires_review=True,
            missing_context_fields=["asset_control", "purchase_purpose"],
        )

    return ScopeClassificationResult(
        activity_id=activity.activity_id,
        document_id=activity.document_id,
        activity_type=act_type,
        scope=EmissionScope.UNCLASSIFIED,
        confidence=0.0,
        explanation="No Scope rule matched for this activity type.",
        review_status="requires_review",
        requires_review=True,
    )
