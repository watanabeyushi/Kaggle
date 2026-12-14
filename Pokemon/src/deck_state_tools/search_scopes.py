#!/usr/bin/env python3
"""Search-scope helpers for deck-state side inference.

This module maps known effect card IDs to the card IDs they can search from a
player's initial deck. Unknown or complicated effects should return ``None`` so
callers stay conservative.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path
from typing import Any, Callable, Iterable


CardId = int

_LEGACY_CG_ROOT = "pokemon-tcg-ai-battle/sample_submission"


def resolve_cg_root(cg_root: str | Path | None = None) -> Path:
    """Return a directory that contains the ``cg`` package."""
    if cg_root is not None:
        return Path(cg_root).resolve()

    matches = glob.glob("/kaggle/input/**/cg-lib", recursive=True)
    if matches:
        return Path(matches[0]).resolve()

    package_root = Path(__file__).resolve().parent
    local_candidates = [
        package_root.parent.parent / "input" / "raw" / "cg-lib",
        package_root.parent,
    ]
    for candidate in local_candidates:
        if (candidate / "cg").is_dir():
            return candidate.resolve()

    submission_root = package_root.parent
    if (submission_root / "cg").is_dir():
        return submission_root.resolve()

    return Path(_LEGACY_CG_ROOT).resolve()


CARD_TYPE_POKEMON = 0
CARD_TYPE_ITEM = 1
CARD_TYPE_TOOL = 2
CARD_TYPE_SUPPORTER = 3
CARD_TYPE_STADIUM = 4
CARD_TYPE_BASIC_ENERGY = 5
ENERGY_FIGHTING = 6
ENERGY_GRASS = 1
ENERGY_FIRE = 2
ENERGY_WATER = 3
ENERGY_LIGHTNING = 4
ENERGY_PSYCHIC = 5
ENERGY_DARKNESS = 7
ENERGY_METAL = 8


def load_card_table(cg_root: str | Path | None = None) -> dict[CardId, Any]:
    """Load official card metadata from the bundled simulator package."""
    root = str(resolve_cg_root(cg_root))
    sys.path.insert(0, root)
    try:
        from cg.api import all_card_data

        return {int(card.cardId): card for card in all_card_data()}
    finally:
        try:
            sys.path.remove(root)
        except ValueError:
            pass


def card_ids_matching(
    initial_deck: Iterable[CardId],
    card_table: dict[CardId, Any],
    predicate: Callable[[Any], bool],
) -> set[CardId]:
    """Return unique card IDs from ``initial_deck`` that satisfy ``predicate``."""
    matched: set[CardId] = set()
    for card_id in initial_deck:
        card = card_table.get(int(card_id))
        if card is not None and predicate(card):
            matched.add(int(card_id))
    return matched


def is_pokemon(card: Any) -> bool:
    return int(getattr(card, "cardType")) == CARD_TYPE_POKEMON


def is_basic_pokemon(card: Any) -> bool:
    return is_pokemon(card) and bool(getattr(card, "basic", False))


def is_basic_energy(card: Any) -> bool:
    return int(getattr(card, "cardType")) == CARD_TYPE_BASIC_ENERGY


def is_energy(card: Any) -> bool:
    return int(getattr(card, "cardType")) in (CARD_TYPE_BASIC_ENERGY, 6)


def is_stage1_pokemon(card: Any) -> bool:
    return is_pokemon(card) and bool(getattr(card, "stage1", False))


def is_evolution_pokemon(card: Any) -> bool:
    return is_pokemon(card) and not bool(getattr(card, "basic", False))


def is_trainer(card: Any) -> bool:
    return int(getattr(card, "cardType")) in (CARD_TYPE_ITEM, CARD_TYPE_TOOL, CARD_TYPE_SUPPORTER, CARD_TYPE_STADIUM)


def is_item(card: Any) -> bool:
    return int(getattr(card, "cardType")) == CARD_TYPE_ITEM


def is_tool(card: Any) -> bool:
    return int(getattr(card, "cardType")) == CARD_TYPE_TOOL


def is_supporter(card: Any) -> bool:
    return int(getattr(card, "cardType")) == CARD_TYPE_SUPPORTER


def is_stadium(card: Any) -> bool:
    return int(getattr(card, "cardType")) == CARD_TYPE_STADIUM


def is_basic_energy_type(energy_type: int) -> Callable[[Any], bool]:
    return lambda card: is_basic_energy(card) and int(getattr(card, "energyType")) == energy_type


def evolves_from(name: str) -> Callable[[Any], bool]:
    return lambda card: is_pokemon(card) and getattr(card, "evolvesFrom", None) == name


def name_starts(prefix: str) -> Callable[[Any], bool]:
    return lambda card: getattr(card, "name", "").startswith(prefix)


def name_contains(text: str) -> Callable[[Any], bool]:
    return lambda card: text in getattr(card, "name", "")


def has_rule_box(card: Any) -> bool:
    return bool(
        getattr(card, "ex", False)
        or getattr(card, "megaEx", False)
        or getattr(card, "tera", False)
        or getattr(card, "aceSpec", False)
    )


def search_scope_for_effect(
    effect_card_id: CardId,
    initial_deck: Iterable[CardId],
    card_table: dict[CardId, Any],
) -> set[CardId] | None:
    """Return searchable card IDs for known deck-search effects.

    The result is a set of card IDs, not copies. ``DeckState`` uses the initial
    deck counts to recover the number of eligible copies.
    """
    effect_card_id = int(effect_card_id)

    predicates: dict[int, Callable[[Any], bool]] = {
        # Ultra Ball: Search your deck for a Pokemon.
        1121: is_pokemon,
        # Buddy-Buddy Poffin: Basic Pokemon with 70 HP or less.
        1086: lambda card: is_basic_pokemon(card) and int(getattr(card, "hp", 0)) <= 70,
        # Fighting Gong: Basic Fighting Energy or Basic Fighting Pokemon.
        1142: lambda card: (
            is_basic_energy(card) and int(getattr(card, "energyType")) == ENERGY_FIGHTING
        )
        or (
            is_basic_pokemon(card) and int(getattr(card, "energyType")) == ENERGY_FIGHTING
        ),
        # Poke Pad: Pokemon that does not have a Rule Box.
        1152: lambda card: is_pokemon(card) and not has_rule_box(card),
        # Bug Catching Set: Grass Pokemon or Grass Energy cards.
        1094: lambda card: (
            is_pokemon(card) and int(getattr(card, "energyType")) == ENERGY_GRASS
        )
        or (
            is_energy(card) and int(getattr(card, "energyType")) == ENERGY_GRASS
        ),
        # Cyrano: Pokemon ex.
        1205: lambda card: is_pokemon(card) and bool(getattr(card, "ex", False)),
        # Mega Signal: Mega Evolution Pokemon ex.
        1145: lambda card: is_pokemon(card)
        and bool(getattr(card, "megaEx", False))
        and bool(getattr(card, "ex", False)),
        # Crispin: Basic Energy cards.
        1198: is_basic_energy,
        # Froakie attack Flock: Froakie.
        33: lambda card: getattr(card, "name", "") == "Froakie",
        # Eevee attack Ascension: a card that evolves from Eevee.
        43: evolves_from("Eevee"),
        # Applin attack Find a Friend: Pokemon.
        42: is_pokemon,
        # Wiglett attack Lucky Find: Item cards.
        50: is_item,
        # Drilbur ability Dig Dig Dig: Basic Fighting Energy.
        81: is_basic_energy_type(ENERGY_FIGHTING),
        # Miraidon attack Peak Acceleration: Basic Energy cards.
        87: is_basic_energy,
        # Volbeat, Litwick, Jynx attacks: Basic Pokemon.
        88: is_basic_pokemon,
        97: is_basic_pokemon,
        101: is_basic_pokemon,
        # Palafin ability Zero to Hero: Palafin ex.
        106: lambda card: getattr(card, "name", "") == "Palafin ex",
        # Teal Mask Ogerpon attack Mountain Stroll: Basic Energy cards.
        95: is_basic_energy,
        # Okidogi ex attack Poisonous Musculature: Basic Darkness Energy.
        138: is_basic_energy_type(ENERGY_DARKNESS),
        # Eevee attack Colorful Catch: Basic Energy cards.
        145: is_basic_energy,
        # Meltan attack Knickknack Carrying: Pokemon Tool cards.
        168: is_tool,
        # Exeggcute attack Precocious Evolution: a card that evolves from Exeggcute.
        177: evolves_from("Exeggcute"),
        # Smoochum attack Delightful Kiss: Basic Psychic Energy.
        183: is_basic_energy_type(ENERGY_PSYCHIC),
        # Gimmighoul attack Minor Errand-Running: Basic Energy cards.
        186: is_basic_energy,
        # Trapinch and Swinub attack Call for Family: Basic Pokemon.
        187: is_basic_pokemon,
        281: is_basic_pokemon,
        # Scatterbug attack Call for Family: Basic Pokemon.
        199: is_basic_pokemon,
        # Joltik attack Jolting Charge: Basic Grass or Lightning Energy.
        160: lambda card: is_basic_energy_type(ENERGY_GRASS)(card)
        or is_basic_energy_type(ENERGY_LIGHTNING)(card),
        # Dialga attack Time Manipulation: any card.
        195: lambda card: True,
        # Tapu Koko attack Summon Lightning: Lightning Pokemon.
        213: lambda card: is_pokemon(card) and int(getattr(card, "energyType")) == ENERGY_LIGHTNING,
        # Terapagos attack Prism Charge: Basic Energy cards.
        234: is_basic_energy,
        # Lillie's Comfey attack Inviting Flowers: Basic Lillie's Pokemon.
        280: lambda card: is_basic_pokemon(card) and getattr(card, "name", "").startswith("Lillie"),
        # Hop's Silicobra attack Turf Maker: Stadium cards.
        288: is_stadium,
        # Zacian ex attack Steel Armament: Basic Metal Energy.
        336: is_basic_energy_type(ENERGY_METAL),
        # Dwebble attack Ascension: a card that evolves from Dwebble.
        344: evolves_from("Dwebble"),
        # Teal Mask Ogerpon attack Grass Kagura: Basic Grass Energy.
        349: is_basic_energy_type(ENERGY_GRASS),
        # Emolga, Numel, Mantine, Mimikyu, Toxel, N's Vanillite: Basic Pokemon.
        510: is_basic_pokemon,
        661: is_basic_pokemon,
        720: is_basic_pokemon,
        767: is_basic_pokemon,
        833: is_basic_pokemon,
        862: is_basic_pokemon,
        # Thundurus attack Charge: Basic Lightning Energy.
        514: is_basic_energy_type(ENERGY_LIGHTNING),
        # Axew and Charcadet attack Gather Strength: Basic Energy cards.
        548: is_basic_energy,
        796: is_basic_energy,
        # Heatmor attack Licking Catch: Fire Pokemon or Basic Fire Energy.
        572: lambda card: (
            is_pokemon(card) and int(getattr(card, "energyType")) == ENERGY_FIRE
        )
        or is_basic_energy_type(ENERGY_FIRE)(card),
        # Exeggcute attack Jam-Packed: Basic Grass Energy.
        653: is_basic_energy_type(ENERGY_GRASS),
        # Celebi attack Traverse Time: Grass Pokemon or Stadium cards.
        655: lambda card: (
            is_pokemon(card) and int(getattr(card, "energyType")) == ENERGY_GRASS
        )
        or is_stadium(card),
        # Xerneas attack Geo Gate: Basic Psychic Pokemon.
        751: lambda card: is_basic_pokemon(card) and int(getattr(card, "energyType")) == ENERGY_PSYCHIC,
        # Delibird attack Quick Gift: any card.
        757: lambda card: True,
        # Cresselia attack Swelling Light: Basic Psychic Energy.
        764: is_basic_energy_type(ENERGY_PSYCHIC),
        # Piplup attack Call for Support: Supporter cards.
        804: is_supporter,
        # Togedemaru attack Find a Friend: Pokemon.
        838: is_pokemon,
        # Fan Rotom ability Fan Call: Colorless Pokemon with 100 HP or less.
        174: lambda card: is_pokemon(card)
        and int(getattr(card, "energyType")) == 0
        and int(getattr(card, "hp", 0)) <= 100,
        # Hearthflame / Wellspring / Cornerstone Mask Ogerpon attacks.
        358: is_basic_energy_type(ENERGY_FIRE),
        370: is_basic_energy_type(ENERGY_WATER),
        386: is_basic_energy_type(ENERGY_FIGHTING),
        # Misty's Lapras attack Swim Together: Misty's Pokemon.
        364: lambda card: is_pokemon(card) and name_starts("Misty")(card),
        # Team Rocket's Mareep and Patrat attack Procurement: Item cards.
        426: is_item,
        626: is_item,
        # Team Rocket's Pupitar attack Explosive Ascension.
        441: evolves_from("Team Rocket's Pupitar"),
        # Team Rocket's Koffing ability Smog Signals.
        461: lambda card: is_pokemon(card) and name_contains("Koffing")(card),
        # Team Rocket's Murkrow attack Deceit: Supporter cards.
        463: is_supporter,
        # Purrloin attack Invite Evil: Darkness Pokemon.
        608: lambda card: is_pokemon(card) and int(getattr(card, "energyType")) == ENERGY_DARKNESS,
        # Steven's Baltoy attack Summoning Sign: Basic Steven's Pokemon.
        635: lambda card: is_basic_pokemon(card) and name_starts("Steven")(card),
        # Misdreavus attack Ascension: a card that evolves from Misdreavus.
        875: evolves_from("Misdreavus"),
        # Rotom attack Roto Call: Pokemon with Rotom in their name.
        877: lambda card: is_pokemon(card) and name_contains("Rotom")(card),
        # Noibat attack Knickknack Carrying: Pokemon Tool cards.
        907: is_tool,
        # Fidough and Mawile attack Call for Family / Pleasant Aroma: Basic Pokemon.
        967: is_basic_pokemon,
        987: is_basic_pokemon,
        # Ninjask and Silcoon evolution abilities.
        713: lambda card: getattr(card, "name", "") == "Shedinja",
        851: lambda card: getattr(card, "name", "") in {"Silcoon", "Cascoon"},
        # Pecharunt ability Final Chain: any card.
        898: lambda card: True,
        # Larry's Starly attack Minor Errand-Running: Basic Energy cards.
        1003: is_basic_energy,
        # Mega Audino ex and Snorlax attacks: Basic Energy cards.
        1006: is_basic_energy,
        1072: is_basic_energy,
        # Shaymin attack Send Flowers: Energy cards.
        1013: is_energy,
        # Rowlet attack Find a Friend: Pokemon.
        1020: is_pokemon,
        # Meowth ex ability Last-Ditch Catch: Supporter cards.
        1071: is_supporter,
        # Fletchling attack Chirp: Pokemon with Fighting resistance.
        1075: lambda card: is_pokemon(card) and getattr(card, "resistance", None) == ENERGY_FIGHTING,
        # Telepath Psychic Energy: Basic Psychic Pokemon.
        19: lambda card: is_basic_pokemon(card) and int(getattr(card, "energyType")) == ENERGY_PSYCHIC,
        # Farfetch'd ability Impromptu Carrier: Pokemon Tool cards.
        123: is_tool,
        # Scrafty / Greninja ex / Thwackey / Gholdengo / Salazzle ex: any card search.
        21: lambda card: True,
        40: lambda card: True,
        90: lambda card: True,
        700: lambda card: True,
        1026: lambda card: True,
        # Sawsbuck: Stadium cards.
        72: is_stadium,
        # Noctowl: Trainer cards.
        173: is_trainer,
        # Altaria / Flareon ex / Whimsicott ex / Cinderace: Basic Energy cards.
        194: is_basic_energy,
        239: is_basic_energy,
        561: is_basic_energy,
        666: is_basic_energy,
        # Mamoswine ex / Kirlia: Pokemon.
        283: is_pokemon,
        746: is_pokemon,
        # Yanmega ex: Basic Grass Energy.
        340: is_basic_energy_type(ENERGY_GRASS),
        # Ethan's Quilava: Ethan's Adventure.
        353: lambda card: getattr(card, "name", "") == "Ethan's Adventure",
        # Cynthia's Gabite: Cynthia's Pokemon.
        380: lambda card: is_pokemon(card) and name_starts("Cynthia")(card),
        # Musharna: Fennel cards.
        517: lambda card: "Fennel" in getattr(card, "name", ""),
        # Genesect ex: Evolution Metal Pokemon.
        547: lambda card: is_evolution_pokemon(card) and int(getattr(card, "energyType")) == ENERGY_METAL,
        # Steven's Metagross ex: Basic Psychic or Metal Energy.
        641: lambda card: is_basic_energy_type(ENERGY_PSYCHIC)(card)
        or is_basic_energy_type(ENERGY_METAL)(card),
        # Marnie's Grimmsnarl ex / Toxtricity: Basic Darkness Energy.
        648: is_basic_energy_type(ENERGY_DARKNESS),
        834: is_basic_energy_type(ENERGY_DARKNESS),
        # Heliolisk: Basic Lightning Energy.
        871: is_basic_energy_type(ENERGY_LIGHTNING),
        # Erika's Tangela: Erika's Pokemon.
        915: lambda card: is_pokemon(card) and name_starts("Erika")(card),
        # Mega Gardevoir ex: Basic Psychic Energy.
        747: is_basic_energy_type(ENERGY_PSYCHIC),
        # Dragonair: Evolution Pokemon.
        903: is_evolution_pokemon,
        # Aromatisse: Item cards.
        1045: lambda card: int(getattr(card, "cardType")) == CARD_TYPE_ITEM,
        # Hyper Aroma: Stage 1 Pokemon.
        1082: is_stage1_pokemon,
        # Boxed Order: Item cards.
        1084: lambda card: int(getattr(card, "cardType")) == CARD_TYPE_ITEM,
        # Energy Search Pro / Energy Search: Basic Energy cards.
        1100: is_basic_energy,
        1119: is_basic_energy,
        # Call Bell: Supporter cards.
        1101: is_supporter,
        # Pokegear 3.0: Supporter cards.
        1122: is_supporter,
        # Treasure Tracker: Pokemon Tool cards.
        1111: is_tool,
        # Hop's Bag: Basic Hop's Pokemon.
        1115: lambda card: is_basic_pokemon(card) and name_starts("Hop")(card),
        # Master Ball: Pokemon.
        1125: is_pokemon,
        # Precious Trolley: Basic Pokemon.
        1126: is_basic_pokemon,
        # Tera Orb: Tera Pokemon.
        1127: lambda card: is_pokemon(card) and bool(getattr(card, "tera", False)),
        # Team Rocket's Great Ball / Petrel: Trainer cards.
        1132: is_trainer,
        1219: is_trainer,
        # Secret Box: Item, Tool, Supporter, and Stadium cards.
        1092: is_trainer,
        # Team Rocket's Transceiver: Team Rocket Supporter.
        1134: lambda card: is_supporter(card) and name_contains("Team Rocket")(card),
        # Energy Coin: Basic Energy cards.
        1135: is_basic_energy,
        # Perrin: Pokemon.
        1183: is_pokemon,
        # Ciphermaniac's Codebreaking: any 2 cards.
        1188: lambda card: True,
        # Colress's Tenacity: Stadium card or Energy card.
        1194: lambda card: is_stadium(card) or is_energy(card),
        # Janine's Secret Art: Basic Darkness Energy.
        1195: is_basic_energy_type(ENERGY_DARKNESS),
        # Larry's Skill: Pokemon, Supporter, or Basic Energy.
        1206: lambda card: is_pokemon(card) or is_supporter(card) or is_basic_energy(card),
        # Ethan's Adventure: Ethan's Pokemon or Basic Fire Energy.
        1215: lambda card: (is_pokemon(card) and name_starts("Ethan")(card))
        or is_basic_energy_type(ENERGY_FIRE)(card),
        # Team Rocket's Proton: Basic Team Rocket's Pokemon.
        1220: lambda card: is_basic_pokemon(card) and name_starts("Team Rocket")(card),
        # Hilda: Evolution Pokemon or Energy card.
        1225: lambda card: is_evolution_pokemon(card) or is_energy(card),
        # Dawn: Pokemon.
        1231: is_pokemon,
        # Firebreather: Basic Fire Energy.
        1232: is_basic_energy_type(ENERGY_FIRE),
        # Canari: Lightning Pokemon.
        1233: lambda card: is_pokemon(card) and int(getattr(card, "energyType")) == ENERGY_LIGHTNING,
        # Brilliant Blender: any 5 cards, then discard them.
        1128: lambda card: True,
        # Amulet of Hope and Cassiopeia: any cards.
        1169: lambda card: True,
        1196: lambda card: True,
        # Brock's Scouting: Basic Pokemon or Evolution Pokemon, i.e. Pokemon.
        1210: is_pokemon,
        # Spikemuth Gym: Marnie's Pokemon.
        1259: lambda card: is_pokemon(card) and name_starts("Marnie")(card),
    }

    predicate = predicates.get(effect_card_id)
    if predicate is None:
        return None
    return card_ids_matching(initial_deck, card_table, predicate)
