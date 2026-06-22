#!/usr/bin/env python3
"""Team-facing deck state tracker.

This wrapper keeps the low-level ``DeckState`` details out of agents. Call
``update(obs_dict)`` every turn, then inspect ``state`` or the returned
``UpdateResult``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    from .calculator import CardId, DeckState
    from .search_scopes import load_card_table, resolve_cg_root, search_scope_for_effect
except ImportError:
    from calculator import CardId, DeckState
    from search_scopes import load_card_table, resolve_cg_root, search_scope_for_effect


UPDATE_RECOVERABLE_ERRORS = (ValueError, TypeError, KeyError, IndexError)


@dataclass(frozen=True)
class UpdateResult:
    """Result of applying one observation to the tracker."""

    warnings: list[dict[str, object]]
    exact_deck_known: bool
    deck_size: int


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(key, int):
        try:
            return obj[key]
        except (IndexError, KeyError, TypeError):
            return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _option_effect_card_id(obs: dict[str, Any]) -> int | None:
    effect = _get(_get(obs, "select"), "effect")
    if effect is None:
        return None
    card_id = _get(effect, "id")
    return None if card_id is None else int(card_id)


def _latest_played_card_id(obs: dict[str, Any], player_index: int) -> int | None:
    for log in reversed(_get(obs, "logs", [])):
        if _get(log, "playerIndex") == player_index and _get(log, "type") == 10 and _get(log, "cardId") is not None:
            return int(_get(log, "cardId"))
    return None


class DeckTracker:
    """High-level wrapper around ``DeckState`` for agents and teammates."""

    def __init__(
        self,
        state: DeckState,
        *,
        card_table: dict[int, Any] | None = None,
        reveal_top_cards: bool = True,
    ) -> None:
        self.state = state
        self.card_table = card_table
        self.reveal_top_cards = reveal_top_cards
        self.last_warnings: list[dict[str, object]] = []

    @classmethod
    def from_deck(cls, deck: Iterable[CardId], *, cg_root: str | Path | None = None) -> "DeckTracker":
        return cls(DeckState.from_deck(deck), card_table=load_card_table(resolve_cg_root(cg_root)))

    @classmethod
    def from_deck_csv(
        cls,
        path: str | Path,
        *,
        cg_root: str | Path | None = None,
    ) -> "DeckTracker":
        return cls(DeckState.from_deck_csv(path), card_table=load_card_table(resolve_cg_root(cg_root)))

    def update(self, obs: dict[str, Any], player_index: int | None = None) -> UpdateResult:
        """Update state from an observation without raising on unsupported cases."""
        self.state.clear_warnings()
        try:
            current = _get(obs, "current")
            if player_index is None and current is not None:
                player_index = int(_get(current, "yourIndex"))
            event_card_id = None if player_index is None else _option_effect_card_id(obs) or _latest_played_card_id(obs, player_index)
            search_scope = None
            if event_card_id is not None and self.card_table is not None:
                search_scope = search_scope_for_effect(
                    event_card_id,
                    self.state.initial_deck_counts.elements(),
                    self.card_table,
                )
            self.state.update_from_observation(
                obs,
                player_index=player_index,
                reveal_top_cards=self.reveal_top_cards,
                search_scope_card_ids=search_scope,
            )
        except UPDATE_RECOVERABLE_ERRORS as exc:
            self.state.add_warning(
                "deck_tracker_update_error",
                "deck tracker update failed; volatile deck knowledge was reset",
                error=str(exc),
            )
            self._reset_volatile_knowledge()

        self.last_warnings = list(self.state.warnings)
        return UpdateResult(
            warnings=self.last_warnings,
            exact_deck_known=self.state.deck_counts_known,
            deck_size=self.state.current_deck_size(),
        )

    def summary(self) -> dict[str, object]:
        """Return a serializable summary for logs, debugging, or agent features."""
        summary = self.state.summary()
        summary["warnings"] = list(self.last_warnings or self.state.warnings)
        return summary

    def _reset_volatile_knowledge(self) -> None:
        self.state.known_deck_counts = None
        self.state.required_deck_cards.clear()
        self.state.inferred_side_cards.clear()
        self.state.shuffle_deck()
