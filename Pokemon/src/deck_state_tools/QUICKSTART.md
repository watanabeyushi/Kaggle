# Deck State Tools Quickstart

Location in this repo: `src/deck_state_tools/`

## Local development

```python
from pathlib import Path

from src.deck_state_tools import DeckTracker

deck_path = Path("input/raw/decks/mega-abomasnow-ex/deck.csv")
tracker = DeckTracker.from_deck_csv(deck_path)
```

`cg_root` is optional. It auto-detects `input/raw/cg-lib`, Kaggle Input, or a
submission layout where `cg/` sits next to `deck_state_tools/`.

## Kaggle submission

Package `deck_state_tools/` into `submission.tar.gz` next to `main.py` and `cg/`,
then use:

```python
from pathlib import Path

from deck_state_tools import DeckTracker

deck_path = Path(__file__).with_name("deck.csv")
tracker = DeckTracker.from_deck_csv(deck_path)
```

## Agent usage

```python
def agent(obs_dict):
    if obs_dict["select"] is None:
        return my_deck

    update = tracker.update(obs_dict)
    state = tracker.state

    # UpdateResult
    warnings = update.warnings
    exact_deck_known = update.exact_deck_known
    deck_size = update.deck_size

    # DeckState
    known_deck_counts = state.known_deck_counts
    required_deck_cards = state.required_deck_cards
    known_side_cards = state.known_side_cards
    top_ordered = state.top_ordered
    top_unordered = state.top_unordered
    bottom_ordered = state.bottom_ordered
    bottom_unordered = state.bottom_unordered
```

## Meaning

| Field | Meaning |
|---|---|
| `update.warnings` | Unsupported cases or conservative fallback notes |
| `update.exact_deck_known` | Whether current deck contents are exact |
| `update.deck_size` | Current deck size |
| `state.known_deck_counts` | Exact current deck card counts, or `None` |
| `state.required_deck_cards` | Cards known to exist in deck, without exact full deck |
| `state.known_side_cards` | Directly visible side cards plus inferred side cards |
| `state.top_ordered` | Known top cards in known order |
| `state.top_unordered` | Known top block, order unknown |
| `state.bottom_ordered` | Known bottom cards in known order |
| `state.bottom_unordered` | Known bottom block, order unknown |

This module does not return probabilities yet. It only tracks deck, side, top,
and bottom state.
