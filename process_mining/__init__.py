"""
process_mining
--------------
Self-contained process-mining analytics package powered by PM4Py.
"""

from process_mining.analyzer import ProcessMiningValidationError, analyze_process
from process_mining.insights import (
    DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
    DEFAULT_TOTAL_BUDGET_SECONDS,
    build_insights_prompt_payload,
    format_duration_human,
    generate_process_insights,
    validate_process_insights,
)

__all__ = [
    "ProcessMiningValidationError",
    "analyze_process",
    "DEFAULT_ATTEMPT_TIMEOUT_SECONDS",
    "DEFAULT_TOTAL_BUDGET_SECONDS",
    "build_insights_prompt_payload",
    "format_duration_human",
    "generate_process_insights",
    "validate_process_insights",
]
