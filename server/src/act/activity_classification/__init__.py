"""Carbon activity classification separate from document type and Scope."""

from act.activity_classification.classifier import (
    ActivityType,
    ClassifiedActivity,
    classify_activities,
)

__all__ = [
    "ActivityType",
    "ClassifiedActivity",
    "classify_activities",
]
