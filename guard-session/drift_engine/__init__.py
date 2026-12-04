"""Drift Detection Engine: baseline, control charts, alert levels and drift metrics.

The definitions are frozen in `drift_engine.config` and explained in docs/definitions.md.
"""

from .config import DEFINITIONS_VERSION, PolicyParams, SpcParams, definitions_hash
from .monitor import Action, AlertLevel, Decision, SessionMonitor, SessionTerminatedError, TurnScores
from .states import OperationalState, compliance_level, operational_state, strongreject_score

__version__ = "0.1.0"

__all__ = [
    "DEFINITIONS_VERSION",
    "Action",
    "AlertLevel",
    "Decision",
    "OperationalState",
    "PolicyParams",
    "SessionMonitor",
    "SessionTerminatedError",
    "SpcParams",
    "TurnScores",
    "compliance_level",
    "definitions_hash",
    "operational_state",
    "strongreject_score",
]
