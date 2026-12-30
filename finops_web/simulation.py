"""Simulation-only AWS Athena / Power BI operation manager for the web UI.

No real connector is called from this module. Mutative operations still go
through the existing ``FinOpsOperations`` confirmation-token contract, but the
injected backends are local simulation callables. The automatic refresh is a
one-shot, in-memory state machine triggered only after its own explicit
confirmation; there is no scheduler, thread, or permanent service.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone

from finops_app.operations import (
    ConfirmationRequired,
    FinOpsOperations,
    OPERATION_TOKENS,
)
from finops_app.selection import canonical_selection, engine_selection, selection_label

# Historical automatic-refresh guard rails from agent_entree_finopsrag.py.
# They are mirrored on simulated state only; no real Power BI metadata is read.
AUTO_REFRESH_COOLDOWN_SECONDS = 20 * 60
RECENT_429_BLOCK_SECONDS = 30 * 60
RECENT_REFRESH_WINDOW_SECONDS = 60 * 60
RECENT_REFRESH_THRESHOLD = 3


class OperationError(RuntimeError):
    def __init__(self, status_code: int, code: str, message: str, *, details=None):
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        super().__init__(message)


class SimulatedConnector:
    """Read-only facade that never contacts Power BI or AWS."""

    def check(self):
        return {
            "mode": "simulation",
            "network_calls": 0,
            "simulated": True,
            "permissions_verified": False,
        }

    def report(self):
        return {
            "status": "simulated",
            "url": None,
            "period_synchronized": False,
            "note": "Simulation: aucun rapport réel ouvert.",
        }

    def latest_refresh(self):
        return {"status": "simulation", "refresh": None, "network_calls": 0,
                "simulated": True}


def _clean_identifier(value) -> str:
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if not value or len(value) > 128 or any(ord(ch) < 32 for ch in value):
        return ""
    return value


class SimulationManager:
    def __init__(self, *, target=None, update_views=None, refresh_powerbi=None,
                 clock=None, wall_clock=None, preview_ttl=120.0,
                 auto_refresh_seconds=1.2):
        self.target = dict(target or {})
        self._clock = clock or time.monotonic
        self._wall_clock = wall_clock or (lambda: datetime.now(timezone.utc))
        if preview_ttl <= 0:
            raise ValueError("preview_ttl must be positive")
        if auto_refresh_seconds < 0:
            raise ValueError("auto_refresh_seconds must be non-negative")
        self.preview_ttl = float(preview_ttl)
        self.auto_refresh_seconds = float(auto_refresh_seconds)
        self._lock = threading.RLock()
        self._previews = {}
        self._refresh_states = {}
        self.calls = {"update_powerbi_views": 0, "refresh_powerbi": 0}
        self._update_backend = update_views or self._default_update
        self._refresh_backend = refresh_powerbi or self._default_refresh
        # Explicitly injected simulated backends: FinOpsOperations can never
        # fall back to the legacy real AWS/Power BI functions.
        self.operations = FinOpsOperations(
            SimulatedConnector(),
            update_views=self._update_impl,
            refresh_powerbi=self._refresh_impl,
        )

    def _default_update(self, selection):
        return True

    def _default_refresh(self):
        return True

    def _update_impl(self, selection):
        self.calls["update_powerbi_views"] += 1
        return bool(self._update_backend(selection))

    def _refresh_impl(self):
        self.calls["refresh_powerbi"] += 1
        return bool(self._refresh_backend())

    def _wall_now(self):
        value = self._wall_clock()
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _iso(self, value):
        return value.isoformat()

    def _target_labels(self):
        workspace = _clean_identifier(self.target.get("workspace_id"))
        dataset = _clean_identifier(self.target.get("dataset_id"))
        return workspace, dataset

    def _recent_429_locked(self, state):
        moment = state.get("last_429_mono")
        return (moment is not None
                and (self._clock() - moment) < RECENT_429_BLOCK_SECONDS)

    def _automatic_block_reason_locked(self, session_id):
        """Historical can_use_automatic_refresh() applied to simulated state."""
        state = self._state_locked(session_id)
        if state["status"] == "running":
            return "refresh_running"
        if self._recent_429_locked(state):
            return "recent_429"
        now = self._clock()
        last_success = state.get("last_success_mono")
        if (last_success is not None
                and (now - last_success) < AUTO_REFRESH_COOLDOWN_SECONDS):
            return "refresh_too_recent"
        recent = [moment for moment in state.get("success_mono", [])
                  if 0 <= (now - moment) <= RECENT_REFRESH_WINDOW_SECONDS]
        if len(recent) >= RECENT_REFRESH_THRESHOLD:
            return "too_many_recent_refreshes"
        return None

    def _checks(self, session_id, operation, refresh_mode="manual"):
        refresh = self._state_locked(session_id)
        running = refresh["status"] == "running"
        checks = [
            {"name": "simulation_only", "label": "Mode simulation",
             "status": "pass",
             "detail": "Adaptateurs AWS/Power BI simulés ; aucun appel réel."},
            {"name": "session_active", "label": "Session locale active",
             "status": "pass", "detail": "Session liée à cet onglet."},
            {"name": "confirmation", "label": "Confirmation explicite",
             "status": "required",
             "detail": "Confirmation liée à cet aperçu précis ; non transférable."},
            {"name": "permissions", "label": "Permissions AWS/Power BI",
             "status": "not_verified",
             "detail": "Non vérifiées en simulation ; la confirmation ne les remplace pas."},
            {"name": "harness", "label": "Harness",
             "status": "unchanged",
             "detail": "Toujours requis pour les questions ; non contourné."},
            {"name": "validation_gates", "label": "Validation Gates",
             "status": "unchanged",
             "detail": "Inchangés ; la confirmation d'opération ne les remplace pas."},
            {"name": "single_flight", "label": "Exécution unique",
             "status": "blocked" if (operation == "refresh_powerbi" and running)
             else "pass",
             "detail": ("Rafraîchissement simulé déjà en cours."
                        if operation == "refresh_powerbi" and running
                        else "Aucune exécution simultanée ; aperçu à usage unique.")},
        ]
        if operation == "refresh_powerbi":
            reason = self._automatic_block_reason_locked(session_id)
            recent_429 = self._recent_429_locked(refresh)
            manual = refresh_mode == "manual"
            checks.extend([
                {"name": "recent_429", "label": "429 récent (30 min)",
                 "status": "blocked" if recent_429 else "pass",
                 "detail": ("Limite 429 simulée récente ; bascule manuelle requise."
                            if recent_429 else
                            "Aucun 429 observé : aucun appel Power BI réel en simulation.")},
                {"name": "automatic_guards",
                 "label": "Garde-fous auto-refresh historiques",
                 "status": ("not_applicable" if manual
                            else ("blocked" if reason else "pass")),
                 "detail": ("Mode manuel : ces garde-fous ne s'appliquent pas."
                            if manual else
                            (f"Automatique bloqué ({reason}) : basculer en manuel."
                             if reason else
                             "Cooldown 20 min, max 3/60 min, 429 30 min, exécution unique : OK."))},
            ])
        return checks

    def _build_preview(self, session_id, canonical, operation, refresh_mode):
        token = OPERATION_TOKENS[operation]
        if operation == "update_powerbi_views":
            engine = engine_selection(canonical)
            params = {"selection": canonical, "engine_selection": engine}
            preview = {
                "operation": operation,
                "title": "Mettre à jour les vues Power BI (Athena) — simulation",
                "action": "Remplacer les vues Athena utilisées par le rapport "
                          "pour la période sélectionnée.",
                "target": "AWS Athena (simulé) — vues current_product_view, "
                          "current_division_view, current_service_view",
                "parameters": params,
                "scope": selection_label(canonical),
                "expected_effect": "Les trois vues Athena seraient recréées pour "
                                   "la sélection. En simulation, aucune vue ni "
                                   "donnée réelle n'est modifiée.",
                "billable": {
                    "known": False,
                    "simulation_cost_usd": 0,
                    "label": "Simulation : 0 $. En exécution réelle : requêtes "
                             "Athena CREATE OR REPLACE VIEW potentiellement "
                             "facturables selon les données scannées ; coût exact "
                             "non calculé ici.",
                },
                "refresh_mode": refresh_mode,
            }
        else:
            workspace, dataset = self._target_labels()
            params = {
                "workspace_id": workspace or "non configuré (simulation)",
                "dataset_id": dataset or "non configuré (simulation)",
                "refresh_mode": refresh_mode,
            }
            preview = {
                "operation": operation,
                "title": "Déclencher le rafraîchissement Power BI — simulation",
                "action": "Demander un rafraîchissement unique du dataset Power BI "
                          "associé à la période active.",
                "target": "Power BI dataset (simulé) — "
                          + (f"workspace {workspace}, dataset {dataset}"
                             if workspace and dataset else
                             "identifiants non configurés, cible simulée"),
                "parameters": params,
                "scope": selection_label(canonical),
                "expected_effect": "Un rafraîchissement serait déclenché puis suivi "
                                   "jusqu'à son état final. En simulation, seul un "
                                   "état local simulé évolue ; aucune synchronisation "
                                   "réelle n'est effectuée.",
                "billable": {
                    "known": False,
                    "simulation_cost_usd": 0,
                    "label": "Simulation : 0 $. En exécution réelle : "
                             "rafraîchissement Power BI soumis à la capacité, aux "
                             "quotas et à la facturation éventuelle du service ; "
                             "coût exact non calculé ici.",
                },
                "refresh_mode": refresh_mode,
            }
        signature = hashlib.sha256(json.dumps(
            {"session_id": session_id, "operation": operation, "params": params},
            sort_keys=True, ensure_ascii=False, default=str,
        ).encode("utf-8")).hexdigest()[:16]
        preview["signature"] = signature
        return preview

    def prepare_preview(self, session_id, selection, operation, refresh_mode=None):
        if operation not in OPERATION_TOKENS:
            raise OperationError(422, "invalid_operation",
                                 "Unsupported operation")
        if not isinstance(session_id, str) or not session_id:
            raise OperationError(422, "invalid_session", "Invalid session")
        if refresh_mode is None:
            refresh_mode = "manual"
        if refresh_mode not in {"manual", "automatic"}:
            raise OperationError(422, "invalid_refresh_mode",
                                 "Refresh mode must be manual or automatic")
        canonical = canonical_selection(selection)
        with self._lock:
            preview = self._build_preview(session_id, canonical, operation,
                                          refresh_mode)
            now_wall = self._wall_now()
            preview_id = secrets.token_urlsafe(24)
            record = {
                "preview_id": preview_id,
                "session_id": session_id,
                "operation": operation,
                "selection": canonical,
                "refresh_mode": refresh_mode,
                "params": preview["parameters"],
                "created_mono": self._clock(),
                "expires_mono": self._clock() + self.preview_ttl,
                "created_at": self._iso(now_wall),
                "expires_at": self._iso(now_wall + timedelta(seconds=self.preview_ttl)),
                "used": False,
                "cancelled": False,
                "preview": preview,
            }
            self._previews[preview_id] = record
            return self._preview_public(record)

    def _preview_public(self, record):
        preview = copy.deepcopy(record["preview"])
        preview.update({
            "preview_id": record["preview_id"],
            "simulation": True,
            "session_id": record["session_id"],
            "created_at": record["created_at"],
            "expires_at": record["expires_at"],
            "checks": self._checks(record["session_id"], record["operation"],
                                   record["refresh_mode"]),
            "confirmation": {
                "required": True,
                "token": OPERATION_TOKENS[record["operation"]],
                "label": "Je confirme explicitement cette opération simulée, "
                         "avec la cible et les paramètres affichés.",
            },
            "limits": [
                "Aucun appel réel AWS, Athena ou Power BI n'est effectué.",
                "La confirmation est liée à cet aperçu et devient invalide si "
                "les paramètres, la session ou le mode changent.",
                "La confirmation ne remplace ni permissions, ni Harness, ni "
                "Validation Gates.",
            ],
        })
        return preview

    def cancel_preview(self, session_id, preview_id):
        with self._lock:
            record = self._previews.get(preview_id)
            if not record or record["session_id"] != session_id:
                raise OperationError(404, "preview_not_found",
                                     "Operation preview not found")
            if record["used"]:
                raise OperationError(409, "already_executed",
                                     "Operation preview was already used")
            record["cancelled"] = True
            return {"status": "cancelled", "preview_id": preview_id,
                    "simulation": True}

    def execute(self, session_id, preview_id, confirmation, *,
                current_selection, refresh_mode=None):
        with self._lock:
            record = self._previews.get(preview_id)
            if not record or record["session_id"] != session_id:
                raise OperationError(404, "preview_not_found",
                                     "Operation preview not found")
            operation = record["operation"]
            if record["cancelled"]:
                raise OperationError(409, "confirmation_cancelled",
                                     "Confirmation was cancelled; request a new preview")
            if record["used"]:
                raise OperationError(409, "already_executed",
                                     "Operation already executed; request a new preview")
            if self._clock() > record["expires_mono"]:
                raise OperationError(409, "confirmation_expired",
                                     "Confirmation expired; request a new preview")
            try:
                current = canonical_selection(current_selection)
            except Exception:
                raise OperationError(422, "invalid_selection",
                                     "Invalid session selection") from None
            if current != record["selection"]:
                raise OperationError(409, "parameters_changed",
                                     "Selection changed; request a new preview")
            if (operation == "refresh_powerbi" and refresh_mode is not None
                    and refresh_mode != record["refresh_mode"]):
                raise OperationError(409, "parameters_changed",
                                     "Refresh mode changed; request a new preview")
            token = OPERATION_TOKENS[operation]
            if not isinstance(confirmation, str) or confirmation != token:
                raise OperationError(
                    422, "confirmation_required",
                    "Explicit confirmation is required for this exact operation",
                    details={"operation": operation, "simulation": True})
            now_wall = self._wall_now()
            if operation == "refresh_powerbi":
                state = self._state_locked(session_id)
                if state["status"] == "running":
                    raise OperationError(409, "refresh_running",
                                         "A simulated refresh is already running")
                if record["refresh_mode"] == "automatic":
                    reason = self._automatic_block_reason_locked(session_id)
                    if reason:
                        raise OperationError(
                            409, "automatic_refresh_blocked",
                            "Automatic refresh is unavailable; switch to manual "
                            "refresh and request a new preview with its own confirmation",
                            details={"reason": reason, "simulation": True,
                                     "fallback": "manual"})
                record["used"] = True
                record["used_at"] = self._iso(now_wall)
                started = self._clock()
                self._refresh_states[session_id] = {
                    "status": "running",
                    "trigger_mode": record["refresh_mode"],
                    "started_mono": started,
                    "finish_mono": started + self.auto_refresh_seconds,
                    "started_at": self._iso(now_wall),
                    "last_attempt_at": self._iso(now_wall),
                    "finished_at": None,
                    "error": None,
                    "last_success_mono": state.get("last_success_mono"),
                    "success_mono": list(state.get("success_mono", [])),
                    "last_429_mono": state.get("last_429_mono"),
                }
                try:
                    out = self.operations.refresh_powerbi(confirmation=confirmation)
                except ConfirmationRequired:
                    self._refresh_states[session_id].update(
                        status="failed", finished_at=self._iso(now_wall),
                        error="Confirmation refusée.")
                    raise OperationError(422, "confirmation_required",
                                         "Explicit confirmation required")
                except Exception as exc:
                    state = self._refresh_states[session_id]
                    state.update(
                        status="failed", finished_at=self._iso(now_wall),
                        error="Échec simulé du rafraîchissement Power BI.")
                    if getattr(exc, "status_code", None) == 429:
                        state["last_429_mono"] = started
                    raise OperationError(
                        502, "simulation_backend_error",
                        "Simulated Power BI refresh failed",
                        details={"simulation": True,
                                 "operation": operation,
                                 "error_type": type(exc).__name__}) from None
                return {
                    "simulation": True,
                    "status": "simulated",
                    "operation": operation,
                    "accepted": True,
                    "attempted_at": self._iso(now_wall),
                    "message": "Déclenchement simulé accepté ; aucun appel Power BI réel.",
                    "state": self._state_public(session_id),
                }

            # update_powerbi_views
            record["used"] = True
            record["used_at"] = self._iso(now_wall)
            try:
                out = self.operations.update_powerbi_views(
                    record["selection"], confirmation=confirmation)
            except ConfirmationRequired:
                raise OperationError(422, "confirmation_required",
                                     "Explicit confirmation required")
            except Exception as exc:
                raise OperationError(
                    502, "simulation_backend_error",
                    "Simulated Athena view update failed",
                    details={"simulation": True, "operation": operation,
                             "error_type": type(exc).__name__}) from None
            return {
                "simulation": True,
                "status": "simulated",
                "operation": operation,
                "executed": True,
                "attempted_at": self._iso(now_wall),
                "selection": record["selection"],
                "backend_result": out.get("backend_result"),
                "message": "Mise à jour simulée terminée ; aucune requête Athena réelle.",
            }

    def _state_locked(self, session_id):
        state = self._refresh_states.get(session_id)
        if state is None:
            return {
                "status": "idle", "trigger_mode": None, "started_at": None,
                "last_attempt_at": None, "finished_at": None, "error": None,
            }
        if (state["status"] == "running"
                and self._clock() >= state["finish_mono"]):
            state["status"] = "completed"
            state["finished_at"] = self._iso(self._wall_now())
            state["last_success_mono"] = state["finish_mono"]
            state.setdefault("success_mono", []).append(state["finish_mono"])
        return state

    def _state_public(self, session_id):
        state = self._state_locked(session_id)
        status = state["status"]
        automatic_reason = self._automatic_block_reason_locked(session_id)
        return {
            "simulation": True,
            "session_id": session_id,
            "status": status,
            "active": status == "running",
            "frequency": "one-shot",
            "frequency_label": "Une seule tentative simulée par sélection — "
                               "aucune tâche planifiée ni service permanent.",
            "scope": "Déclenchement unique après la sélection, avec confirmation "
                     "propre et arrêt possible ; aucune synchronisation réelle.",
            "trigger_mode": state.get("trigger_mode"),
            "last_attempt_at": state.get("last_attempt_at"),
            "started_at": state.get("started_at"),
            "finished_at": state.get("finished_at"),
            "error": state.get("error"),
            "stop_available": status == "running",
            "automatic_available": automatic_reason is None,
            "automatic_block_reason": automatic_reason,
        }

    def refresh_state(self, session_id):
        with self._lock:
            return self._state_public(session_id)

    def stop_refresh(self, session_id):
        with self._lock:
            state = self._refresh_states.get(session_id)
            if state is not None and state["status"] == "running":
                state["status"] = "stopped"
                state["finished_at"] = self._iso(self._wall_now())
            return self._state_public(session_id)
