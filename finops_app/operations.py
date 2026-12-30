"""Read-only vs. mutative FinOps operations.

Mutative Athena/Power BI operations are never executed by default: callers must
supply the exact operation confirmation token. Backends are injectable for
offline tests and are imported lazily only for real confirmed executions.
"""
from __future__ import annotations

from copy import deepcopy

from . import reporting
from .selection import canonical_selection

OPERATION_TOKENS = {
    "refresh_powerbi": "CONFIRM_REFRESH_POWERBI",
    "update_powerbi_views": "CONFIRM_UPDATE_POWERBI_VIEWS",
}

_CATALOG = [
    {"name": "powerbi_check", "mutative": False, "confirmation": None,
     "description": "Validate Power BI configuration without network."},
    {"name": "powerbi_report", "mutative": False, "confirmation": None,
     "description": "Return the validated report link without network."},
    {"name": "powerbi_history", "mutative": False, "confirmation": None,
     "description": "Read the latest Power BI refresh metadata."},
    {"name": "preview", "mutative": False, "confirmation": None,
     "description": "Compute local period preview totals from CSV data."},
    {"name": "narration", "mutative": False, "confirmation": None,
     "description": "Generate local dashboard graph narration."},
    {"name": "load_views", "mutative": False, "confirmation": None,
     "description": "Read current Athena views used by the dashboard."},
    {"name": "refresh_powerbi", "mutative": True,
     "confirmation": OPERATION_TOKENS["refresh_powerbi"],
     "description": "Trigger a Power BI dataset refresh (external mutation)."},
    {"name": "update_powerbi_views", "mutative": True,
     "confirmation": OPERATION_TOKENS["update_powerbi_views"],
     "description": "Update Athena Power BI views for a period (external mutation)."},
]


class ConfirmationRequired(RuntimeError):
    """Raised when a mutative operation lacks its exact explicit token."""

    def __init__(self, operation: str):
        self.operation = operation
        self.expected_token = OPERATION_TOKENS[operation]
        super().__init__(f"Explicit confirmation required for {operation}")


def _default_refresh_powerbi():
    import agent_entree_finopsrag as legacy
    return bool(legacy.trigger_powerbi_refresh())


def _default_update_powerbi_views(selection):
    import agent_entree_finopsrag as legacy
    return bool(legacy.update_powerbi_views_from_selection(selection))


def _default_load_views():
    from load_athena_views import load_current_powerbi_views
    return load_current_powerbi_views()


class FinOpsOperations:
    def __init__(self, connector, *, update_views=None, refresh_powerbi=None,
                 load_views=None):
        self.connector = connector
        self._update_views = update_views
        self._refresh_powerbi = refresh_powerbi
        self._load_views = load_views

    def catalog(self):
        return deepcopy(_CATALOG)

    # Read-only operations
    def powerbi_check(self):
        return self.connector.check()

    def powerbi_report(self):
        return self.connector.report()

    def powerbi_history(self):
        return self.connector.latest_refresh()

    def preview(self, selection, root):
        return reporting.preview_summary(selection, root)

    def narration(self, selection, root):
        return reporting.generate_narration(selection, root)

    def load_views(self):
        backend = self._load_views or _default_load_views
        return backend()

    # Mutative operations: require exact explicit confirmation first
    def _require_confirmation(self, operation, confirmation):
        token = OPERATION_TOKENS[operation]
        if not isinstance(confirmation, str) or confirmation != token:
            raise ConfirmationRequired(operation)

    def refresh_powerbi(self, *, confirmation=None):
        self._require_confirmation("refresh_powerbi", confirmation)
        backend = self._refresh_powerbi or _default_refresh_powerbi
        result = backend()
        return {"status": "executed", "operation": "refresh_powerbi",
                "backend_result": result}

    def update_powerbi_views(self, selection, *, confirmation=None):
        self._require_confirmation("update_powerbi_views", confirmation)
        canonical = canonical_selection(selection)
        backend = self._update_views or _default_update_powerbi_views
        result = backend(canonical)
        return {"status": "executed", "operation": "update_powerbi_views",
                "selection": canonical, "backend_result": result}
