#!/usr/bin/env python3
"""Deck state tracking helpers for Pokemon TCG AI Battle.

This module keeps structured state of the player's deck for agents or
higher-level wrappers.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


CardId = int

OUT_OF_DECK_ZONES = ("hand", "discard", "field", "temporary")
SHUFFLE_LOG_TYPE = 0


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


def _counter(cards: Iterable[CardId]) -> Counter[CardId]:
    return Counter(int(card) for card in cards)


def _subtract_or_raise(source: Counter[CardId], cards: Iterable[CardId], label: str) -> None:
    counts = _counter(cards)
    missing = counts - source
    if missing:
        raise ValueError(f"cannot remove unavailable cards from {label}: {dict(missing)}")
    source.subtract(counts)
    source += Counter()


def card_ids_from_cards(cards: Iterable[Any], *, skip_none: bool = True) -> list[CardId]:
    """Extract card IDs from simulator card dicts/dataclasses or raw integers."""
    if cards is None:
        return []
    ids: list[CardId] = []
    for card in cards:
        if card is None:
            if skip_none:
                continue
            raise ValueError("card list contains None")
        if isinstance(card, int):
            ids.append(card)
        elif isinstance(card, dict):
            ids.append(int(card["id"]))
        else:
            ids.append(int(getattr(card, "id")))
    return ids


def card_id_from_card(card: Any) -> CardId | None:
    ids = card_ids_from_cards([card])
    return ids[0] if ids else None


def card_serial_from_card(card: Any) -> int | None:
    serial = _get(card, "serial")
    return None if serial is None else int(serial)


def card_ids_from_pokemon(pokemon: Any) -> list[CardId]:
    """Collect a Pokemon card and its attached/underlying cards."""
    if pokemon is None:
        return []
    pokemon_id = card_id_from_card(pokemon)
    ids = [] if pokemon_id is None else [pokemon_id]
    ids.extend(card_ids_from_cards(_get(pokemon, "energyCards", [])))
    ids.extend(card_ids_from_cards(_get(pokemon, "tools", [])))
    ids.extend(card_ids_from_cards(_get(pokemon, "preEvolution", [])))
    return ids


def card_serials_from_pokemon(pokemon: Any) -> set[int]:
    serials: set[int] = set()
    pokemon_serial = card_serial_from_card(pokemon)
    if pokemon_serial is not None:
        serials.add(pokemon_serial)
    for key in ("energyCards", "tools", "preEvolution"):
        for card in _get(pokemon, key, []):
            serial = card_serial_from_card(card)
            if serial is not None:
                serials.add(serial)
    return serials


def visible_card_serials_from_observation(obs: dict[str, Any], player_index: int) -> set[int]:
    current = _get(obs, "current")
    player = _get(_get(current, "players", []), player_index)
    serials: set[int] = set()
    for key in ("hand", "discard", "prize"):
        for card in _get(player, key, []):
            serial = card_serial_from_card(card)
            if serial is not None:
                serials.add(serial)
    for pokemon in _get(player, "active", []):
        serials.update(card_serials_from_pokemon(pokemon))
    for pokemon in _get(player, "bench", []):
        serials.update(card_serials_from_pokemon(pokemon))
    for stadium in _get(current, "stadium", []):
        stadium_player = _get(stadium, "playerIndex")
        if stadium_player is None or stadium_player == player_index:
            serial = card_serial_from_card(stadium)
            if serial is not None:
                serials.add(serial)
    return serials


def field_card_ids_from_observation(obs: dict[str, Any], player_index: int) -> list[CardId]:
    current = _get(obs, "current")
    player = _get(_get(current, "players", []), player_index)
    ids: list[CardId] = []
    for pokemon in _get(player, "active", []):
        ids.extend(card_ids_from_pokemon(pokemon))
    for pokemon in _get(player, "bench", []):
        ids.extend(card_ids_from_pokemon(pokemon))

    for stadium in _get(current, "stadium", []):
        stadium_player = _get(stadium, "playerIndex")
        if stadium_player is None or stadium_player == player_index:
            stadium_id = card_id_from_card(stadium)
            if stadium_id is not None:
                ids.append(stadium_id)
    return ids


def visible_side_card_ids_from_observation(obs: dict[str, Any], player_index: int) -> list[CardId]:
    current = _get(obs, "current")
    player = _get(_get(current, "players", []), player_index)
    return card_ids_from_cards(_get(player, "prize", []))


def temporary_card_ids_from_observation(obs: dict[str, Any], player_index: int) -> list[CardId]:
    """Collect cards temporarily outside normal zones while an effect resolves."""
    ids: list[CardId] = []
    select = _get(obs, "select") or {}
    visible_serials = visible_card_serials_from_observation(obs, player_index)
    for key in ("effect", "contextCard"):
        card = _get(select, key)
        if card is None:
            continue
        card_player = _get(card, "playerIndex")
        if card_player is None or card_player == player_index:
            serial = card_serial_from_card(card)
            if serial is not None and serial in visible_serials:
                continue
            card_id = card_id_from_card(card)
            if card_id is not None:
                ids.append(card_id)
    if _get(select, "effect") is None and select:
        for log in reversed(_get(obs, "logs", [])):
            if _get(log, "type") == 10 and _get(log, "playerIndex") == player_index:
                serial = _get(log, "serial")
                if serial is not None and int(serial) in visible_serials:
                    break
                card_id = _get(log, "cardId")
                if card_id is not None:
                    ids.append(int(card_id))
                break
    return ids


@dataclass
class DeckState:
    """Track known deck, hand, discard, field, side, and deck order information."""

    initial_deck_counts: Counter[CardId]
    side_count: int = 6
    deck_count: int | None = None
    zones: dict[str, Counter[CardId]] = field(default_factory=dict)
    known_deck_counts: Counter[CardId] | None = None
    required_deck_cards: Counter[CardId] = field(default_factory=Counter)
    visible_side_cards: Counter[CardId] = field(default_factory=Counter)
    inferred_side_cards: Counter[CardId] = field(default_factory=Counter)
    top_ordered: list[CardId] = field(default_factory=list)
    top_unordered: Counter[CardId] = field(default_factory=Counter)
    bottom_ordered: list[CardId] = field(default_factory=list)
    bottom_unordered: Counter[CardId] = field(default_factory=Counter)
    warnings: list[dict[str, object]] = field(default_factory=list)

    @classmethod
    def from_deck(cls, deck: Iterable[CardId], side_count: int = 6) -> "DeckState":
        cards = list(deck)
        if len(cards) != 60:
            raise ValueError(f"expected a 60-card deck, got {len(cards)} cards")
        return cls(initial_deck_counts=_counter(cards), side_count=side_count)

    @classmethod
    def from_deck_csv(cls, path: str | Path, side_count: int = 6) -> "DeckState":
        deck = [
            int(line.strip())
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls.from_deck(deck, side_count=side_count)

    def clone(self) -> "DeckState":
        return DeckState(
            initial_deck_counts=Counter(self.initial_deck_counts),
            side_count=self.side_count,
            deck_count=self.deck_count,
            zones={name: Counter(cards) for name, cards in self.zones.items()},
            known_deck_counts=None if self.known_deck_counts is None else Counter(self.known_deck_counts),
            required_deck_cards=Counter(self.required_deck_cards),
            visible_side_cards=Counter(self.visible_side_cards),
            inferred_side_cards=Counter(self.inferred_side_cards),
            top_ordered=list(self.top_ordered),
            top_unordered=Counter(self.top_unordered),
            bottom_ordered=list(self.bottom_ordered),
            bottom_unordered=Counter(self.bottom_unordered),
            warnings=[dict(warning) for warning in self.warnings],
        )

    @property
    def deck_counts_known(self) -> bool:
        return self.known_deck_counts is not None

    def set_zone(self, zone: str, cards: Iterable[CardId]) -> None:
        """Set a known out-of-deck zone such as hand, discard, field, or temporary."""
        if zone not in OUT_OF_DECK_ZONES:
            raise ValueError(f"unsupported zone {zone!r}; expected one of {OUT_OF_DECK_ZONES}")
        self.zones[zone] = _counter(cards)
        self._validate_counts()

    def add_to_zone(self, zone: str, cards: Iterable[CardId]) -> None:
        """Add cards to a known out-of-deck zone and remove them from known deck."""
        if zone not in OUT_OF_DECK_ZONES:
            raise ValueError(f"unsupported zone {zone!r}; expected one of {OUT_OF_DECK_ZONES}")
        cards = list(cards)
        self.zones.setdefault(zone, Counter()).update(_counter(cards))
        if self.known_deck_counts is not None:
            _subtract_or_raise(self.known_deck_counts, cards, "known deck")
            self._remove_from_ordering(cards)
        self._validate_counts()

    @property
    def known_side_cards(self) -> Counter[CardId]:
        counts = Counter(self.visible_side_cards)
        counts.update(self.inferred_side_cards)
        return counts

    def sync_from_observation(self, obs: dict[str, Any], player_index: int | None = None) -> None:
        """Rebuild visible state from ``obs.current``.

        This is the preferred way to keep hand/discard/field/visible side/deck
        count current. Extra knowledge such as inferred side cards and top/bottom
        order is preserved, then pruned if it conflicts with the visible state.
        """
        current = _get(obs, "current")
        if current is None:
            raise ValueError("observation does not contain current state")
        if player_index is None:
            player_index = int(_get(current, "yourIndex"))
        player = _get(_get(current, "players", []), player_index)
        if player is None:
            raise ValueError(f"observation does not contain player {player_index}")

        hand = _get(player, "hand")
        if hand is not None:
            self.zones["hand"] = _counter(card_ids_from_cards(hand))
        self.zones["discard"] = _counter(card_ids_from_cards(_get(player, "discard", [])))
        self.zones["field"] = _counter(field_card_ids_from_observation(obs, player_index))
        self.zones["temporary"] = _counter(temporary_card_ids_from_observation(obs, player_index))
        self._dedupe_temporary_zone(against_known_deck=False)
        self.visible_side_cards = _counter(visible_side_card_ids_from_observation(obs, player_index))
        self.side_count = len(_get(player, "prize", []))
        self.deck_count = int(_get(player, "deckCount", 0))

        self._prune_inferred_side_cards()
        self._prune_inferred_side_cards_to_side_count()
        self._prune_ordering_against_visible_state()
        self._drop_known_deck_if_conflicts()
        self._validate_counts()

    def update_from_observation(
        self,
        obs: dict[str, Any],
        player_index: int | None = None,
        *,
        reveal_select_deck: bool = True,
        infer_side_from_deck: bool = True,
        search_scope_card_ids: Iterable[CardId] | None = None,
        reveal_top_cards: bool = False,
        top_ordered: bool = True,
        clear_order_on_shuffle: bool = True,
    ) -> None:
        """Sync visible state and optionally apply extra deck information."""
        current = _get(obs, "current")
        if current is None:
            return
        if player_index is None:
            player_index = int(_get(current, "yourIndex"))

        if clear_order_on_shuffle and self._has_shuffle_log(obs, player_index):
            self.shuffle_deck()

        self.sync_from_observation(obs, player_index=player_index)

        select_deck = _get(_get(obs, "select"), "deck")
        if reveal_select_deck and select_deck is not None:
            select_deck_ids = card_ids_from_cards(select_deck)
            if self.deck_count is None or len(select_deck_ids) == self.deck_count:
                self.reveal_deck_cards(select_deck_ids)
                if infer_side_from_deck:
                    self.infer_side_cards_from_known_deck(strict=False)
            else:
                if search_scope_card_ids is None:
                    self.add_warning(
                        "partial_select_deck_without_scope",
                        "partial select.deck was observed without a search scope; side inference was skipped",
                        select_deck_count=len(select_deck_ids),
                        deck_count=self.deck_count,
                    )
                    self.require_deck_cards(select_deck_ids)
                else:
                    self.infer_side_cards_from_search_result(
                        search_scope_card_ids,
                        select_deck_ids,
                        strict=False,
                    )

        if reveal_top_cards and _get(current, "looking") is not None:
            self.reveal_top_cards_from_observation(obs, ordered=top_ordered)

    def reveal_deck_cards(self, cards: Iterable[CardId]) -> None:
        """Set current deck contents from a full ``select.deck`` observation.

        This records card counts, not draw order. Use ``set_top_ordered`` or
        ``set_top_unordered`` for effects that expose top-card information.
        """
        self.known_deck_counts = _counter(cards)
        self.required_deck_cards.clear()
        self.inferred_side_cards.subtract(self.known_deck_counts)
        self.inferred_side_cards += Counter()
        self._dedupe_temporary_zone(against_known_deck=True)
        self._drop_ordering_if_conflicts_with_known_deck()
        self._validate_known_deck_compatible()
        self._validate_ordering()

    def reveal_select_deck(self, obs: dict[str, Any]) -> None:
        """Set current deck contents from ``obs['select']['deck']``."""
        deck_cards = (obs.get("select") or {}).get("deck")
        if deck_cards is None:
            raise ValueError("observation does not contain select.deck")
        self.reveal_deck_cards(card_ids_from_cards(deck_cards))

    def require_deck_cards(self, cards: Iterable[CardId]) -> None:
        """Record weaker information: each listed card exists in deck at least once."""
        self.required_deck_cards.update(_counter(cards))
        if self.known_deck_counts is not None:
            missing = self.required_deck_cards - self.known_deck_counts
            if missing:
                raise ValueError(f"required cards are not in known deck: {dict(missing)}")

    def add_warning(self, code: str, message: str, **details: object) -> None:
        """Record a conservative fallback or unsupported observation."""
        warning = {"code": code, "message": message}
        warning.update(details)
        self.warnings.append(warning)

    def clear_warnings(self) -> None:
        self.warnings.clear()

    def infer_side_cards_from_search_result(
        self,
        eligible_cards: Iterable[CardId],
        found_cards: Iterable[CardId],
        *,
        strict: bool = True,
    ) -> Counter[CardId]:
        """Infer side cards only within a known search scope.

        Use this for partial search observations such as "search your deck for a
        Pokemon". ``eligible_cards`` is the set of card IDs that the effect
        could legally find from the initial deck. ``found_cards`` is the actual
        candidate list exposed by the simulator. Cards outside the scope are not
        considered missing and are never inferred as side cards here.
        """
        eligible_ids = {int(card_id) for card_id in eligible_cards}
        found_counts = _counter(found_cards)
        eligible_initial_counts = Counter(
            {card_id: count for card_id, count in self.initial_deck_counts.items() if card_id in eligible_ids}
        )
        known_non_side_out = Counter(
            {card_id: count for card_id, count in self.known_non_side_out_of_deck_counts().items() if card_id in eligible_ids}
        )
        visible_side = Counter(
            {card_id: count for card_id, count in self.visible_side_cards.items() if card_id in eligible_ids}
        )

        inferred_side_cards = eligible_initial_counts - found_counts - known_non_side_out
        inferred_side_cards.subtract(visible_side)
        inferred_side_cards += Counter()

        merged = Counter(self.inferred_side_cards)
        for card_id, count in inferred_side_cards.items():
            merged[card_id] = max(merged[card_id], count)

        if sum(self.visible_side_cards.values()) + sum(merged.values()) > self.side_count:
            if not strict:
                self.add_warning(
                    "search_scope_side_inference_overflow",
                    "search-scope side inference exceeded side count; inference was skipped",
                    found_cards=dict(found_counts),
                    inferred_cards=dict(inferred_side_cards),
                    side_count=self.side_count,
                )
                self.require_deck_cards(found_counts.elements())
                return Counter(self.inferred_side_cards)
            raise ValueError("search-scope side inference exceeds side_count")

        self.inferred_side_cards = merged
        self.require_deck_cards(found_counts.elements())
        self._validate_counts()
        return Counter(inferred_side_cards)

    def infer_side_cards_from_known_deck(self, strict: bool = True) -> Counter[CardId]:
        """Infer side cards after current deck counts are known.

        This assumes all non-side out-of-deck zones that matter have already
        been recorded in ``zones``. For your own player state, that usually
        means hand, discard, and field. Any initial-deck card that is neither in
        the known current deck nor in those known zones is treated as a known
        side card.
        """
        if self.known_deck_counts is None:
            raise ValueError("cannot infer side cards until deck contents are known")

        known_non_side_out = self.known_non_side_out_of_deck_counts()
        inferred_side_cards = self.initial_deck_counts - self.known_deck_counts - known_non_side_out
        inferred_side_cards.subtract(self.visible_side_cards)
        inferred_side_cards += Counter()
        unknown_side_count = self.side_count - sum(self.visible_side_cards.values())
        inferred_count = sum(inferred_side_cards.values())
        if inferred_count > unknown_side_count:
            if not strict:
                self.add_warning(
                    "full_deck_side_inference_overflow",
                    "full-deck side inference exceeded unknown side count; inference was skipped",
                    inferred_cards=dict(inferred_side_cards),
                    inferred_count=inferred_count,
                    side_count=self.side_count,
                    visible_side_count=sum(self.visible_side_cards.values()),
                    unknown_side_count=unknown_side_count,
                )
                return Counter(self.inferred_side_cards)
            raise ValueError(
                "inferred more side cards than unknown side count; "
                "record all non-side zones before inferring side cards"
            )

        self.inferred_side_cards = inferred_side_cards
        self._validate_counts()
        return Counter(inferred_side_cards)

    def reveal_side_cards(self, cards: Iterable[CardId], replace: bool = False) -> None:
        """Record side cards directly revealed by an effect."""
        revealed = _counter(cards)
        if replace:
            self.visible_side_cards = revealed
        else:
            self.visible_side_cards.update(revealed)
        self._validate_counts()

    def take_known_side_card_to_hand(self, card_id: CardId) -> CardId:
        """Move a known side card to hand after taking a side card."""
        card_id = int(card_id)
        known_side_cards = self.known_side_cards
        if known_side_cards[card_id] <= 0:
            raise ValueError(f"card is not known in side cards: {card_id}")
        self._subtract_known_side_card(card_id)
        self.side_count -= 1
        self.zones.setdefault("hand", Counter()).update([card_id])
        self._validate_counts()
        return card_id

    def take_unknown_side_card_to_hand(self, card_id: CardId | None = None) -> CardId | None:
        """Record taking a side card whose previous identity was not known."""
        unknown_side_count = self.side_count - sum(self.known_side_cards.values())
        if unknown_side_count <= 0:
            raise ValueError("no unknown side cards remain")
        self.side_count -= 1
        if card_id is not None:
            self.zones.setdefault("hand", Counter()).update([int(card_id)])
        self._validate_counts()
        return None if card_id is None else int(card_id)

    def set_top_ordered(self, cards: Iterable[CardId]) -> None:
        """Record top-of-deck cards whose order is known."""
        self.top_ordered = [int(card) for card in cards]
        self.top_unordered.clear()
        self._validate_ordering()

    def set_top_unordered(self, cards: Iterable[CardId]) -> None:
        """Record cards known to be in the top block, but in unknown order."""
        self.top_unordered = _counter(cards)
        self.top_ordered.clear()
        self._validate_ordering()

    def reveal_top_cards_from_observation(self, obs: dict[str, Any], ordered: bool = True) -> None:
        """Record ``obs['current']['looking']`` as top-card information.

        The simulator field is named ``looking``. This state object stores it as
        top-deck information because the observed effects expose cards from the
        top of the deck.
        """
        top_cards = (obs.get("current") or {}).get("looking")
        if top_cards is None:
            raise ValueError("observation does not contain current.looking")
        card_ids = card_ids_from_cards(top_cards)
        if ordered:
            self.set_top_ordered(card_ids)
        else:
            self.set_top_unordered(card_ids)

    def clear_top(self) -> None:
        self.top_ordered.clear()
        self.top_unordered.clear()

    def move_top_ordered_to_hand(self, indexes: Iterable[int]) -> list[CardId]:
        """Move known ordered top cards at ``indexes`` to hand and remove from deck."""
        indexes = sorted(set(int(index) for index in indexes), reverse=True)
        moved: list[CardId] = []
        for index in indexes:
            if index < 0 or index >= len(self.top_ordered):
                raise IndexError(f"top index out of range: {index}")
            moved.append(self.top_ordered.pop(index))
        moved.reverse()
        if self.known_deck_counts is not None:
            _subtract_or_raise(self.known_deck_counts, moved, "known deck")
        self.zones.setdefault("hand", Counter()).update(moved)
        self._validate_counts()
        self._validate_ordering()
        return moved

    def move_top_ordered_to_bottom(self, indexes: Iterable[int], ordered: bool = False) -> list[CardId]:
        """Move known ordered top cards to bottom while keeping them in deck."""
        indexes = sorted(set(int(index) for index in indexes), reverse=True)
        moved: list[CardId] = []
        for index in indexes:
            if index < 0 or index >= len(self.top_ordered):
                raise IndexError(f"top index out of range: {index}")
            moved.append(self.top_ordered.pop(index))
        moved.reverse()
        self.place_on_bottom(moved, ordered=ordered)
        self._validate_ordering()
        return moved

    def place_on_bottom(self, cards: Iterable[CardId], ordered: bool = False) -> None:
        """Record cards known to be on the bottom of the deck."""
        card_list = [int(card) for card in cards]
        if ordered:
            self.bottom_ordered.extend(card_list)
        else:
            self.bottom_unordered.update(card_list)
        self._validate_ordering()

    def shuffle_deck(self) -> None:
        """Clear top/bottom ordering information while preserving deck counts."""
        self.top_ordered.clear()
        self.top_unordered.clear()
        self.bottom_ordered.clear()
        self.bottom_unordered.clear()

    def known_non_side_out_of_deck_counts(self) -> Counter[CardId]:
        counts: Counter[CardId] = Counter()
        for zone_counts in self.zones.values():
            counts.update(zone_counts)
        return counts

    def known_out_of_deck_counts(self) -> Counter[CardId]:
        counts = self.known_non_side_out_of_deck_counts()
        counts.update(self.known_side_cards)
        return counts

    def possible_deck_counts(self) -> Counter[CardId]:
        """Return the broadest card-count estimate for the current deck."""
        if self.known_deck_counts is not None:
            return Counter(self.known_deck_counts)
        counts = Counter(self.initial_deck_counts)
        _subtract_or_raise(counts, self.known_out_of_deck_counts().elements(), "initial deck")
        return counts

    def known_count_in_deck(self, card_id: CardId) -> int | None:
        """Return exact count if known, otherwise the lower-bound requirement."""
        card_id = int(card_id)
        if self.known_deck_counts is not None:
            return self.known_deck_counts[card_id]
        return self.required_deck_cards[card_id] or None

    def current_deck_size(self) -> int:
        """Return exact deck size if known, otherwise a size estimate."""
        if self.known_deck_counts is not None:
            return sum(self.known_deck_counts.values())
        if self.deck_count is not None:
            return self.deck_count
        known_non_side_out = sum(self.known_non_side_out_of_deck_counts().values())
        return sum(self.initial_deck_counts.values()) - known_non_side_out - self.side_count

    def summary(self) -> dict[str, object]:
        return {
            "deck_counts_known": self.deck_counts_known,
            "deck_size": self.current_deck_size(),
            "known_non_side_out_of_deck": dict(self.known_non_side_out_of_deck_counts()),
            "visible_side_cards": dict(self.visible_side_cards),
            "inferred_side_cards": dict(self.inferred_side_cards),
            "known_side_cards": dict(self.known_side_cards),
            "side_count": self.side_count,
            "unknown_side_count": self.side_count - sum(self.known_side_cards.values()),
            "required_deck_cards": dict(self.required_deck_cards),
            "top_ordered": list(self.top_ordered),
            "top_unordered": dict(self.top_unordered),
            "bottom_ordered": list(self.bottom_ordered),
            "bottom_unordered": dict(self.bottom_unordered),
            "warnings": list(self.warnings),
        }

    def _remove_from_ordering(self, cards: Iterable[CardId]) -> None:
        to_remove = _counter(cards)
        kept_top: list[CardId] = []
        for card in self.top_ordered:
            if to_remove[card] > 0:
                to_remove[card] -= 1
            else:
                kept_top.append(card)
        self.top_ordered = kept_top

        self.top_unordered.subtract(to_remove)
        self.top_unordered += Counter()

        kept_bottom: list[CardId] = []
        for card in self.bottom_ordered:
            if to_remove[card] > 0:
                to_remove[card] -= 1
            else:
                kept_bottom.append(card)
        self.bottom_ordered = kept_bottom
        self.bottom_unordered.subtract(to_remove)
        self.bottom_unordered += Counter()

    def _subtract_known_side_card(self, card_id: CardId) -> None:
        if self.visible_side_cards[card_id] > 0:
            self.visible_side_cards[card_id] -= 1
            self.visible_side_cards += Counter()
            return
        self.inferred_side_cards[card_id] -= 1
        self.inferred_side_cards += Counter()

    def _prune_inferred_side_cards(self) -> None:
        visible_out = self.known_non_side_out_of_deck_counts()
        self.inferred_side_cards.subtract(visible_out)
        self.inferred_side_cards += Counter()

    def _prune_inferred_side_cards_to_side_count(self) -> None:
        overflow = sum(self.known_side_cards.values()) - self.side_count
        if overflow <= 0:
            return
        for card_id in sorted(list(self.inferred_side_cards)):
            if overflow <= 0:
                break
            drop = min(overflow, self.inferred_side_cards[card_id])
            self.inferred_side_cards[card_id] -= drop
            overflow -= drop
        self.inferred_side_cards += Counter()

    def _prune_ordering_against_visible_state(self) -> None:
        self._remove_from_ordering(self.known_non_side_out_of_deck_counts().elements())

    def _dedupe_temporary_zone(self, *, against_known_deck: bool) -> None:
        temporary = self.zones.get("temporary")
        if not temporary:
            return
        normal_after_dedupe = Counter()
        for zone in ("hand", "discard", "field"):
            normal_after_dedupe.update(self.zones.get(zone, Counter()))
        normal_after_dedupe.update(self.known_side_cards)
        capped = Counter()
        for card_id, count in temporary.items():
            known_in_deck = self.known_deck_counts[card_id] if against_known_deck and self.known_deck_counts is not None else 0
            available = self.initial_deck_counts[card_id] - normal_after_dedupe[card_id] - known_in_deck
            if available > 0:
                capped[card_id] = min(count, available)
        temporary.clear()
        temporary.update(capped)
        overflow = (normal_after_dedupe + temporary) - self.initial_deck_counts
        if overflow:
            self.add_warning(
                "temporary_zone_pruned_to_initial_counts",
                "temporary cards exceeded initial deck counts after dedupe; overflow was pruned",
                overflow=dict(overflow),
            )
            temporary.subtract(overflow)
            temporary += Counter()

    def _drop_known_deck_if_conflicts(self) -> None:
        if self.known_deck_counts is None or self.deck_count is None:
            return
        if sum(self.known_deck_counts.values()) != self.deck_count:
            self.known_deck_counts = None
            self.required_deck_cards.clear()
            self.shuffle_deck()
            return
        total_known = self.known_out_of_deck_counts() + self.known_deck_counts
        if total_known - self.initial_deck_counts:
            self.known_deck_counts = None
            self.required_deck_cards.clear()
            self.shuffle_deck()

    def _drop_ordering_if_conflicts_with_known_deck(self) -> None:
        if self.known_deck_counts is None:
            return
        ordered_counts = _counter(self.top_ordered)
        ordered_counts.update(self.top_unordered)
        ordered_counts.update(self.bottom_ordered)
        ordered_counts.update(self.bottom_unordered)
        if ordered_counts - self.known_deck_counts:
            self.shuffle_deck()

    def _has_shuffle_log(self, obs: dict[str, Any], player_index: int) -> bool:
        for log in _get(obs, "logs", []):
            if _get(log, "type") == SHUFFLE_LOG_TYPE and _get(log, "playerIndex") == player_index:
                return True
        return False

    def _validate_counts(self) -> None:
        missing = self.known_out_of_deck_counts() - self.initial_deck_counts
        if missing:
            raise ValueError(f"known zones exceed initial deck counts: {dict(missing)}")
        if sum(self.known_side_cards.values()) > self.side_count:
            raise ValueError("known side cards exceed side_count")
        if self.known_deck_counts is not None:
            self._validate_known_deck_compatible()

    def _validate_known_deck_compatible(self) -> None:
        assert self.known_deck_counts is not None
        total_known = self.known_out_of_deck_counts() + self.known_deck_counts
        missing = total_known - self.initial_deck_counts
        if missing:
            raise ValueError(f"known deck conflicts with known zones: {dict(missing)}")

    def _validate_ordering(self) -> None:
        ordered_counts = _counter(self.top_ordered)
        ordered_counts.update(self.top_unordered)
        ordered_counts.update(self.bottom_ordered)
        ordered_counts.update(self.bottom_unordered)
        if self.known_deck_counts is not None:
            missing = ordered_counts - self.known_deck_counts
            if missing:
                raise ValueError(f"known ordering cards are not in known deck: {dict(missing)}")
