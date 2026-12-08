"""Public service facade for M6 experiment configuration versioning and cache invalidation."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from typing import Any, Callable

from tutor_match_ab.core import ExpWalStore, StaleConfigVersionError

from .config_publisher import (
    compute_experiment_config_hash,
    persist_canonical_version,
    record_to_snapshot,
    resolve_experiment_control_variant,
)
from .contracts import (
    ConfigPublishOutcome,
    InvalidationEvent,
    PublishedConfigSnapshot,
    RollbackOverride,
)

InvalidationCallback = Callable[[InvalidationEvent], None]


class ExpStateRegistryService:
    """Coordinates SQLite WAL optimistic-lock config publishing and downstream cache invalidation."""

    def __init__(self, store: ExpWalStore, default_config_key: str = "tutor_match_ab_default") -> None:
        self.store = store
        self.default_config_key = default_config_key
        self._hooks: dict[str, InvalidationCallback] = {}
        self._invalidation_generation = 0
        self._last_hash_by_key: dict[str, str] = {}

    def register_invalidation_hook(self, module_name: str, callback: InvalidationCallback) -> None:
        """Register a downstream module callback invoked whenever config_hash changes."""
        self._hooks[module_name] = callback

    def registered_hook_names(self) -> tuple[str, ...]:
        """Return sorted list of modules subscribed to config_hash invalidation."""
        return tuple(sorted(self._hooks))

    def get_active_snapshot(self, config_key: str | None = None) -> PublishedConfigSnapshot | None:
        """Read the latest persisted configuration snapshot from SQLite WAL."""
        key = config_key or self.default_config_key
        record = self.store.get_config(key)
        if record is None:
            return None
        snapshot = record_to_snapshot(record)
        self._last_hash_by_key[key] = snapshot.config_hash
        return snapshot

    def bootstrap_config(
        self,
        initial_payload: dict[str, Any],
        *,
        config_key: str | None = None,
        updated_by: str = "system_bootstrap",
    ) -> PublishedConfigSnapshot:
        """Load existing persisted config or initialize version 1 if empty."""
        key = config_key or str(initial_payload.get("config_key") or self.default_config_key)
        existing = self.get_active_snapshot(key)
        if existing is not None:
            return existing
        snapshot = persist_canonical_version(
            store=self.store,
            config_key=key,
            expected_version=0,
            raw_payload=initial_payload,
            change_reason="initial_bootstrap",
            updated_by=updated_by,
        )
        self._broadcast_invalidation(
            config_key=key,
            previous_hash=None,
            new_hash=snapshot.config_hash,
            new_version=snapshot.version,
            reason="initial_bootstrap",
        )
        return snapshot

    def publish_config(
        self,
        new_payload: dict[str, Any],
        *,
        expected_version: int,
        change_reason: str = "config_publish",
        updated_by: str = "operator",
        config_key: str | None = None,
    ) -> ConfigPublishOutcome:
        """Publish a new configuration version using BEGIN IMMEDIATE optimistic locking."""
        key = config_key or str(new_payload.get("config_key") or self.default_config_key)
        previous = self.get_active_snapshot(key)
        prev_hash = previous.config_hash if previous else self._last_hash_by_key.get(key)

        try:
            snapshot = persist_canonical_version(
                store=self.store,
                config_key=key,
                expected_version=expected_version,
                raw_payload=new_payload,
                change_reason=change_reason,
                updated_by=updated_by,
            )
        except StaleConfigVersionError as exc:
            return ConfigPublishOutcome(
                accepted=False,
                status_code=exc.error_code,
                snapshot=None,
                invalidation=None,
                error_message=str(exc),
                current_version=exc.current_version,
                current_hash=exc.current_hash,
                degraded_storage=self.store.degraded_storage,
                storage_fallback_reason=self.store.storage_fallback_reason,
            )

        event = self._broadcast_invalidation(
            config_key=key,
            previous_hash=prev_hash,
            new_hash=snapshot.config_hash,
            new_version=snapshot.version,
            reason=change_reason,
        )
        return ConfigPublishOutcome(
            accepted=True,
            status_code="PUBLISHED",
            snapshot=snapshot,
            invalidation=event,
            current_version=snapshot.version,
            current_hash=snapshot.config_hash,
            degraded_storage=self.store.degraded_storage,
            storage_fallback_reason=self.store.storage_fallback_reason,
        )

    def commit_breaker_rollback(
        self,
        *,
        expected_version: int,
        experiment_id: str,
        layer_id: str,
        control_variant: str,
        voucher_id: str,
        trigger_reason: str,
        voucher_payload: dict[str, Any] | None = None,
        scope: str = "EXPERIMENT",
        scope_instruments: tuple[str, ...] = (),
        evidence_fingerprint: str = "",
        updated_by: str = "dropout_breaker",
        config_key: str | None = None,
    ) -> ConfigPublishOutcome:
        """Persist a circuit-breaker control rollback override under optimistic lock and invalidate caches.

        The override records the system-adjudicated ``scope`` (whole experiment vs. a subset of
        instruments) and the ``evidence_fingerprint`` backing it, so routing applies exactly the
        traffic the credential authorizes and audit can tie the override back to its evidence.
        """
        key = config_key or self.default_config_key
        current = self.get_active_snapshot(key)
        if current is None:
            return ConfigPublishOutcome(
                accepted=False,
                status_code="CONFIG_NOT_INITIALIZED",
                snapshot=None,
                invalidation=None,
                error_message=f"Config '{key}' has not been initialized",
                degraded_storage=self.store.degraded_storage,
                storage_fallback_reason=self.store.storage_fallback_reason,
            )

        now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        next_payload = copy.deepcopy(current.payload)
        rollbacks = dict(next_payload.get("active_rollbacks", {}))

        # The credential must point at the variant the router will actually dispatch to. Resolve
        # the config-authoritative control variant and rewrite a mismatched telemetry-supplied
        # value so the voucher, override and served traffic all agree.
        authoritative_control = resolve_experiment_control_variant(next_payload, experiment_id)
        reconciled = False
        if authoritative_control is not None and authoritative_control != control_variant:
            control_variant = authoritative_control
            trigger_reason = trigger_reason + "|CONTROL_VARIANT_RECONCILED_TO_CONFIG"
            reconciled = True
        if authoritative_control is None:
            # No rule declares this experiment; refuse to persist a rollback that cannot be routed
            # to a real control arm (the override is what routing dispatches to).
            return ConfigPublishOutcome(
                accepted=False,
                status_code="CONTROL_VARIANT_NOT_ROUTABLE",
                snapshot=None,
                invalidation=None,
                error_message=f"Experiment '{experiment_id}' has no routable control arm in config",
                current_version=current.version,
                current_hash=current.config_hash,
                degraded_storage=self.store.degraded_storage,
                storage_fallback_reason=self.store.storage_fallback_reason,
            )

        override = RollbackOverride(
            experiment_id=experiment_id,
            layer_id=layer_id,
            control_variant=control_variant,
            voucher_id=voucher_id,
            trigger_reason=trigger_reason,
            applied_at_utc=now_iso,
            scope=scope,
            scope_instruments=tuple(sorted(scope_instruments)),
            evidence_fingerprint=evidence_fingerprint,
        )
        rollbacks[experiment_id] = override.to_dict()
        next_payload["active_rollbacks"] = rollbacks

        outcome = self.publish_config(
            next_payload,
            expected_version=expected_version,
            change_reason=f"breaker_rollback:{experiment_id}",
            updated_by=updated_by,
            config_key=key,
        )
        if outcome.accepted and outcome.snapshot is not None:
            record_payload = dict(voucher_payload or override.to_dict())
            if reconciled:
                # Keep the persisted credential's control variant aligned with what routing serves.
                record_payload["control_variant"] = control_variant
                record_payload["trigger_reasons"] = list(
                    dict.fromkeys(
                        list(record_payload.get("trigger_reasons", ()) or ())
                        + ["CONTROL_VARIANT_RECONCILED_TO_CONFIG"]
                    )
                )
            record_payload["config_version"] = outcome.snapshot.version
            record_payload["config_hash"] = outcome.snapshot.config_hash
            self.store.record_rollback_voucher(
                voucher_id=voucher_id,
                experiment_id=experiment_id,
                layer_id=layer_id,
                control_variant=control_variant,
                config_version=outcome.snapshot.version,
                config_hash=outcome.snapshot.config_hash,
                trigger_reason=trigger_reason,
                voucher_payload=record_payload,
            )
        return outcome

    def clear_breaker_rollback(
        self,
        *,
        expected_version: int,
        experiment_id: str,
        updated_by: str = "dropout_breaker_recovery",
        config_key: str | None = None,
    ) -> ConfigPublishOutcome:
        """Remove an active circuit-breaker rollback override after cooldown recovery."""
        key = config_key or self.default_config_key
        current = self.get_active_snapshot(key)
        if current is None:
            return ConfigPublishOutcome(
                accepted=False,
                status_code="CONFIG_NOT_INITIALIZED",
                snapshot=None,
                invalidation=None,
                error_message=f"Config '{key}' has not been initialized",
            )
        next_payload = copy.deepcopy(current.payload)
        rollbacks = dict(next_payload.get("active_rollbacks", {}))
        rollbacks.pop(experiment_id, None)
        next_payload["active_rollbacks"] = rollbacks
        return self.publish_config(
            next_payload,
            expected_version=expected_version,
            change_reason=f"breaker_recovered:{experiment_id}",
            updated_by=updated_by,
            config_key=key,
        )

    def list_history(self, config_key: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """List configuration version history from WAL storage."""
        return self.store.list_config_history(config_key or self.default_config_key, limit=limit)

    def list_vouchers(self, limit: int = 50) -> list[dict[str, Any]]:
        """List stored rollback vouchers."""
        return self.store.list_rollback_vouchers(limit=limit)

    @staticmethod
    def preview_config_hash(payload: dict[str, Any]) -> str:
        """Compute canonical config_hash without mutating persisted state."""
        return compute_experiment_config_hash(payload)

    def _broadcast_invalidation(
        self,
        *,
        config_key: str,
        previous_hash: str | None,
        new_hash: str,
        new_version: int,
        reason: str,
    ) -> InvalidationEvent:
        self._invalidation_generation += 1
        self._last_hash_by_key[config_key] = new_hash
        notified = tuple(sorted(self._hooks))
        event = InvalidationEvent(
            config_key=config_key,
            previous_hash=previous_hash,
            new_hash=new_hash,
            new_version=new_version,
            reason=reason,
            generation=self._invalidation_generation,
            notified_modules=notified,
        )
        for module_name in notified:
            self._hooks[module_name](event)
        return event
