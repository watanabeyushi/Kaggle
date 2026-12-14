import os
from collections import defaultdict

from cg.api import AreaType, CardType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class

try:
    from deck_state_tools import DeckTracker
except ImportError:
    from src.deck_state_tools import DeckTracker

"""
Festival Grounds Deck
Starter rule-based agent foundation.

This file intentionally keeps the heuristics broad so deck-specific logic can be
added incrementally after battle logs reveal the important decisions.
"""

# Load deck.csv in the submission bundle.
file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path
with open(file_path, "r") as file:
    csv = file.read().split("\n")
my_deck = [int(csv[i]) for i in range(60)]

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}
deck_tracker = DeckTracker.from_deck(my_deck)

# Pokemon
Grookey = 89  # x4
Thwackey = 90  # x4
Applin = 92  # x4
Dipplin = 93  # x4
Goldeen = 100  # x2
Seaking = 240  # x1
Rellor = 73  # x1
Rabsca = 74  # x1

# Items / Tools
Buddy_Buddy_Poffin = 1086  # x4
Poke_Pad = 1152  # x4
Bug_Catching_Set = 1094  # x4
Secret_Box = 1092  # x1 (ACE SPEC)
Night_Stretcher = 1097  # x1
Switch = 1123  # x1
Brave_Bangle = 1175  # x2
Balloon = 1174  # x2

# Supporters / Stadium
Lillie_Determination = 1227  # x4
Boss_Orders = 1182  # x2
Karate_Kings_Training = 1211  # x2
Suguri = 1191  # x1
Suirens_Care = 1184  # x1
Festival_Grounds = 1245  # x4

# Energy
Basic_Grass_Energy = 1  # x4
Crow_Grass_Energy = 18  # x2

BASIC_POKEMON = {Grookey, Applin, Goldeen, Rellor}
EVOLUTION_POKEMON = {Thwackey, Dipplin, Seaking, Rabsca}
FESTIVAL_DANCE_POKEMON = {Dipplin, Goldeen, Seaking}
MAIN_ATTACKER = Dipplin
SEARCH_ENGINE = Thwackey
BENCH_PROTECTOR = Rabsca
PROTECTOR_BASIC = Rellor
ATTACKERS = {Dipplin, Seaking}
ENERGY_CARDS = {Basic_Grass_Energy, Crow_Grass_Energy}
TOOLS = {Brave_Bangle, Balloon}
SEARCH_ITEMS = {Buddy_Buddy_Poffin, Poke_Pad, Bug_Catching_Set, Secret_Box}
DRAW_SUPPORTERS = {Lillie_Determination}
DAMAGE_SUPPORTERS = {Karate_Kings_Training, Suguri}
RECOVERY_SUPPORTERS = {Suirens_Care}
MAX_ENERGY_BY_POKEMON = {
    Grookey: 2,
    Thwackey: 2,
    Applin: 1,
    Dipplin: 1,
    Goldeen: 2,
    Seaking: 1,
    Rellor: 1,
    Rabsca: 1,
}

Staryu = 1030
Staryu_Alt = 360
Starmie_ex = 1031
Dreepy = 119
Drakloak = 120
Dragapult_ex = 121
Wellspring_Ogerpon_ex = 108
BENCH_DAMAGE_THREATS = {Wellspring_Ogerpon_ex, Starmie_ex, Dragapult_ex}
BENCH_DAMAGE_THREAT_SIGNALS = BENCH_DAMAGE_THREATS | {Staryu, Staryu_Alt, Dreepy, Drakloak}
BIG_HP_THREATS = {Dragapult_ex}
MAX_BENCH = 5
DECK_SIDE_PENALTY = 45000
DECK_IN_DECK_BONUS = 18000
DECK_TOP_BONUS = 12000
DECK_REQUIRED_BONUS = 8000
POFFIN_TARGETS = {Grookey, Applin, Goldeen, Rellor}
POKE_PAD_TARGETS = BASIC_POKEMON | EVOLUTION_POKEMON
BUG_CATCHING_TARGETS = {Grookey, Thwackey, Applin, Dipplin, Basic_Grass_Energy, Crow_Grass_Energy}
SECRET_BOX_TARGETS = {
    Buddy_Buddy_Poffin,
    Poke_Pad,
    Bug_Catching_Set,
    Night_Stretcher,
    Switch,
    Brave_Bangle,
    Balloon,
    Lillie_Determination,
    Boss_Orders,
    Karate_Kings_Training,
    Suguri,
    Suirens_Care,
    Festival_Grounds,
}


def get_card(obs: Observation, area: AreaType, index: int, player_index: int) -> Pokemon | Card | None:
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK:
            return obs.select.deck[index]
        case AreaType.HAND:
            return ps.hand[index]
        case AreaType.DISCARD:
            return ps.discard[index]
        case AreaType.ACTIVE:
            return ps.active[index]
        case AreaType.BENCH:
            return ps.bench[index]
        case AreaType.PRIZE:
            return ps.prize[index]
        case AreaType.STADIUM:
            return obs.current.stadium[index]
        case AreaType.LOOKING:
            return obs.current.looking[index]
        case _:
            return None


def pokemon_energy(pokemon: Pokemon | Card | None) -> int:
    if not isinstance(pokemon, Pokemon):
        return 0
    return len(pokemon.energies)


def stadium_id(state) -> int:
    if not state.stadium:
        return 0
    stadium = state.stadium[0]
    return stadium.id if stadium is not None else 0


def count_cards(cards) -> defaultdict[int, int]:
    counts: defaultdict[int, int] = defaultdict(int)
    for card in cards:
        if card is not None:
            counts[card.id] += 1
    return counts


def known_side_count(deck_state, card_id: int) -> int:
    return deck_state.known_side_cards.get(card_id, 0)


def deck_card_adjustment(deck_state, card_id: int) -> int:
    adjustment = 0
    side_count = known_side_count(deck_state, card_id)
    if side_count > 0:
        adjustment -= DECK_SIDE_PENALTY * side_count

    if deck_state.known_deck_counts is not None:
        remaining = deck_state.known_deck_counts.get(card_id, 0)
        if remaining > 0:
            adjustment += DECK_IN_DECK_BONUS * min(remaining, 2)
        else:
            adjustment -= DECK_SIDE_PENALTY
    elif deck_state.required_deck_cards.get(card_id, 0) > 0:
        adjustment += DECK_REQUIRED_BONUS

    if card_id in deck_state.top_ordered[:5]:
        adjustment += DECK_TOP_BONUS - deck_state.top_ordered.index(card_id) * 1000
    adjustment += deck_state.top_unordered.get(card_id, 0) * (DECK_TOP_BONUS // 2)
    if deck_state.bottom_ordered and card_id in deck_state.bottom_ordered[:5]:
        adjustment -= 4000
    adjustment -= min(deck_state.bottom_unordered.get(card_id, 0), 2) * 2500
    return adjustment


def search_targets_adjustment(deck_state, target_card_ids: set[int]) -> int:
    adjustment = 0
    for card_id in target_card_ids:
        adjustment += deck_card_adjustment(deck_state, card_id)
    return adjustment


def all_known_side(deck_state, card_ids: set[int]) -> bool:
    return all(known_side_count(deck_state, card_id) > 0 for card_id in card_ids)


def likely_unavailable(deck_state, card_id: int, field_counts, hand_counts) -> bool:
    known_outside_side = field_counts[card_id] + hand_counts[card_id]
    return known_side_count(deck_state, card_id) >= my_deck.count(card_id) - known_outside_side


def is_ex_card(card_id: int) -> bool:
    data = card_table.get(card_id)
    return data is not None and (data.ex or data.megaEx)


def card_name(card_id: int) -> str:
    data = card_table.get(card_id)
    return "" if data is None else getattr(data, "name", "")


def is_wellspring_ogerpon(card_id: int) -> bool:
    name = card_name(card_id)
    return card_id == Wellspring_Ogerpon_ex or (
        ("Ogerpon" in name or "オーガポン" in name)
        and ("Wellspring" in name or "いど" in name or "井戸" in name)
    )


def prize_value(card_id: int) -> int:
    data = card_table.get(card_id)
    if data is None:
        return 1
    if data.megaEx:
        return 3
    if data.ex:
        return 2
    return 1


def has_tool(pokemon: Pokemon, tool_id: int) -> bool:
    return any(tool.id == tool_id for tool in getattr(pokemon, "tools", []))


def opponent_has_bench_damage_threat(op_state) -> bool:
    for pokemon in op_state.active + op_state.bench:
        if isinstance(pokemon, Pokemon) and (pokemon.id in BENCH_DAMAGE_THREAT_SIGNALS or is_wellspring_ogerpon(pokemon.id)):
            return True
    return False


def opponent_has_big_hp_threat(op_state) -> bool:
    for pokemon in op_state.active + op_state.bench:
        if isinstance(pokemon, Pokemon) and pokemon.id in BIG_HP_THREATS and pokemon.hp >= 300:
            return True
    return False


def has_festival_dance_active(my_state) -> bool:
    active = my_state.active[0] if my_state.active else None
    return isinstance(active, Pokemon) and active.id in FESTIVAL_DANCE_POKEMON


def ready_to_attack(pokemon: Pokemon | Card | None) -> bool:
    return isinstance(pokemon, Pokemon) and pokemon.id in ATTACKERS and pokemon_energy(pokemon) >= 1


def supporter_damage_bonus(supporter_id: int | None) -> int:
    if supporter_id == Karate_Kings_Training:
        return 40
    if supporter_id == Suguri:
        return 30
    return 0


def best_damage_supporter_for_ko(my_state, target: Pokemon | Card | None, hand_counts, *, with_festival: bool) -> int | None:
    if not isinstance(target, Pokemon):
        return None
    for supporter_id in (Suguri, Karate_Kings_Training):
        if hand_counts[supporter_id] <= 0:
            continue
        if dipplin_damage(my_state, target, with_festival=with_festival, supporter_id=supporter_id) >= target.hp:
            return supporter_id
    return None


def dipplin_per_hit_damage(
    my_state,
    target: Pokemon | Card | None,
    *,
    bench_count: int | None = None,
    supporter_id: int | None = None,
) -> int:
    active = my_state.active[0] if my_state.active else None
    if not isinstance(active, Pokemon) or active.id != Dipplin:
        return 0
    count = len(my_state.bench) if bench_count is None else bench_count
    per_hit = count * 20
    if isinstance(target, Pokemon) and is_ex_card(target.id) and has_tool(active, Brave_Bangle):
        per_hit += 30
    per_hit += supporter_damage_bonus(supporter_id)
    return per_hit


def dipplin_damage(
    my_state,
    target: Pokemon | Card | None,
    *,
    with_festival: bool,
    supporter_id: int | None = None,
) -> int:
    per_hit = dipplin_per_hit_damage(my_state, target, supporter_id=supporter_id)
    return per_hit * (2 if with_festival else 1)


def dipplin_damage_with_bench_count(
    my_state,
    target: Pokemon | Card | None,
    *,
    bench_count: int,
    with_festival: bool,
    supporter_id: int | None = None,
) -> int:
    per_hit = dipplin_per_hit_damage(my_state, target, bench_count=bench_count, supporter_id=supporter_id)
    return per_hit * (2 if with_festival else 1)


def playable_bench_filler_count(field_counts, hand_counts, bench_count: int) -> int:
    slots = MAX_BENCH - bench_count
    if slots <= 0:
        return 0
    available = 0
    if field_counts[Grookey] < 3:
        available += min(hand_counts[Grookey], 3 - field_counts[Grookey])
    if field_counts[Goldeen] < 2:
        available += min(hand_counts[Goldeen], 2 - field_counts[Goldeen])
    if field_counts[Applin] + field_counts[Dipplin] < 4:
        available += hand_counts[Applin]
    if field_counts[Rellor] < 1:
        available += hand_counts[Rellor]
    return min(slots, available)


def should_fill_bench_before_dipplin_attack(
    my_state,
    op_state,
    field_counts,
    hand_counts,
    *,
    current_stadium: int,
    can_play_festival: bool,
) -> bool:
    active = my_state.active[0] if my_state.active else None
    if not isinstance(active, Pokemon) or active.id != Dipplin or not ready_to_attack(active):
        return False
    bench_count = len(my_state.bench)
    if playable_bench_filler_count(field_counts, hand_counts, bench_count) <= 0:
        return False
    with_festival = current_stadium == Festival_Grounds or can_play_festival
    if not with_festival:
        return False
    op_active = op_state.active[0] if op_state.active else None
    if not isinstance(op_active, Pokemon):
        return False
    supporter_id = best_damage_supporter_for_ko(my_state, op_active, hand_counts, with_festival=with_festival)
    current_per_hit = dipplin_per_hit_damage(my_state, op_active, supporter_id=supporter_id)
    fillable = playable_bench_filler_count(field_counts, hand_counts, bench_count)
    filled_per_hit = dipplin_per_hit_damage(
        my_state,
        op_active,
        bench_count=min(MAX_BENCH, bench_count + fillable),
        supporter_id=supporter_id,
    )
    return current_per_hit < op_active.hp <= filled_per_hit


def active_attack_damage_with_energy(my_state, target: Pokemon | Card | None, *, with_festival: bool) -> int:
    active = my_state.active[0] if my_state.active else None
    if not isinstance(active, Pokemon):
        return 0
    if active.id == Dipplin:
        return dipplin_damage(my_state, target, with_festival=with_festival)
    if active.id == Seaking:
        return 60 * (2 if with_festival else 1)
    return 0


def bench_fill_can_enable_ko(my_state, op_state, hand_counts, *, current_stadium: int, can_play_festival: bool) -> bool:
    if len(my_state.bench) >= MAX_BENCH:
        return False
    active = my_state.active[0] if my_state.active else None
    if not ready_to_attack(active):
        return False

    targets = [pokemon for pokemon in op_state.active + op_state.bench if isinstance(pokemon, Pokemon)]
    with_festival = current_stadium == Festival_Grounds or can_play_festival
    filled_bench_count = MAX_BENCH
    for target in targets:
        supporter_id = best_damage_supporter_for_ko(my_state, target, hand_counts, with_festival=with_festival)
        current_damage = dipplin_damage(my_state, target, with_festival=with_festival, supporter_id=supporter_id)
        filled_damage = dipplin_damage_with_bench_count(
            my_state,
            target,
            bench_count=filled_bench_count,
            with_festival=with_festival,
            supporter_id=supporter_id,
        )
        if current_damage < target.hp <= filled_damage:
            return True
    return False


def best_boss_target_score(op_state, my_state, hand_counts, *, current_stadium: int, can_play_festival: bool) -> int:
    with_festival = current_stadium == Festival_Grounds or can_play_festival
    best = -1
    for pokemon in op_state.bench:
        if not isinstance(pokemon, Pokemon):
            continue
        supporter_id = best_damage_supporter_for_ko(my_state, pokemon, hand_counts, with_festival=with_festival)
        damage = dipplin_damage(my_state, pokemon, with_festival=with_festival, supporter_id=supporter_id)
        if damage <= 0:
            continue
        score = prize_value(pokemon.id) * 20000 + max(0, 400 - pokemon.hp)
        if damage >= pokemon.hp:
            score += 120000
        elif is_ex_card(pokemon.id):
            score += 15000
        best = max(best, score)
    return best


def attack_score(my_state, op_state, *, current_stadium: int) -> int:
    active = my_state.active[0] if my_state.active else None
    if not ready_to_attack(active):
        return 1000
    op_active = op_state.active[0] if op_state.active else None
    score = 85000
    if isinstance(op_active, Pokemon):
        with_festival = current_stadium == Festival_Grounds
        damage = dipplin_damage(my_state, op_active, with_festival=with_festival)
        if active.id == Dipplin:
            score += damage * 200
            if damage >= op_active.hp:
                score += prize_value(op_active.id) * 70000
            elif op_active.id in BIG_HP_THREATS:
                score -= 10000
        elif active.id == Seaking:
            score += 35000
            if current_stadium == Festival_Grounds:
                score += 12000
        elif is_ex_card(op_active.id):
            score += 10000
    return score


def is_grass_pokemon(pokemon_id: int) -> bool:
    data = card_table.get(pokemon_id)
    return data is not None and int(getattr(data, "energyType", -1)) == 1


def needs_lillie_setup(my_state, field_counts, hand_counts, bench_threat: bool) -> bool:
    return (
        my_state.handCount <= 5
        or field_counts[Dipplin] == 0
        or len(my_state.bench) < 4
        or sum(hand_counts[e] for e in ENERGY_CARDS) == 0
        or (bench_threat and field_counts[Rabsca] == 0 and field_counts[Rellor] + field_counts[Rabsca] > 0)
    )


def critical_recovery_needed(field_counts, discard_counts) -> bool:
    dipplin_line_low = field_counts[Dipplin] + field_counts[Applin] == 0 and (
        discard_counts[Dipplin] > 0 or discard_counts[Applin] > 0
    )
    no_attacker = field_counts[Dipplin] + field_counts[Seaking] == 0
    return dipplin_line_low or (no_attacker and any(discard_counts[p] > 0 for p in ATTACKERS | {Applin, Goldeen}))


def valuable_active_at_risk(active: Pokemon | Card | None, op_state) -> bool:
    if not isinstance(active, Pokemon):
        return False
    if active.id not in {Dipplin, Thwackey, Rabsca, Seaking}:
        return False
    op_active = op_state.active[0] if op_state.active else None
    if not isinstance(op_active, Pokemon):
        return False
    return active.hp <= 140 or is_ex_card(op_active.id) or op_active.id in BIG_HP_THREATS


def clear_festival_switch_target(my_state) -> bool:
    for pokemon in my_state.bench:
        if not isinstance(pokemon, Pokemon):
            continue
        if pokemon.id in FESTIVAL_DANCE_POKEMON:
            return True
    return False


def festival_dance_in_play(field_counts) -> bool:
    return any(field_counts[p] > 0 for p in FESTIVAL_DANCE_POKEMON)


def festival_dance_in_hand(hand_counts) -> bool:
    return any(hand_counts[p] > 0 for p in FESTIVAL_DANCE_POKEMON)


def festival_dance_in_play_or_hand(field_counts, hand_counts) -> bool:
    return festival_dance_in_play(field_counts) or festival_dance_in_hand(hand_counts)


def grookey_applin_line_established(field_counts) -> bool:
    has_grookey_line = field_counts[Grookey] + field_counts[Thwackey] >= 1
    has_applin_line = field_counts[Applin] + field_counts[Dipplin] >= 1
    return has_grookey_line and has_applin_line


def need_goldeen_from_poffin(field_counts, hand_counts) -> bool:
    if field_counts[Goldeen] > 0:
        return False
    if hand_counts[Seaking] > 0 and grookey_applin_line_established(field_counts):
        return True
    return not festival_dance_in_play_or_hand(field_counts, hand_counts)


def sole_goldeen_festival_dance_in_play(field_counts) -> bool:
    festival_count = sum(field_counts[p] for p in FESTIVAL_DANCE_POKEMON)
    if festival_count == 0:
        return False
    return field_counts[Dipplin] == 0 and field_counts[Seaking] == 0 and field_counts[Goldeen] > 0


def should_play_festival_grounds(current_stadium: int, hand_counts) -> bool:
    return hand_counts[Festival_Grounds] > 0 and current_stadium != Festival_Grounds


def wants_festival_before_lillie(hand_counts, current_stadium: int) -> bool:
    return hand_counts[Lillie_Determination] > 0 and should_play_festival_grounds(current_stadium, hand_counts)


def play_festival_grounds_score(
    my_state,
    *,
    current_stadium: int,
    hand_counts,
    ready_attacker: bool,
    before_lillie: bool = False,
) -> int:
    if not should_play_festival_grounds(current_stadium, hand_counts):
        return -1
    if before_lillie:
        return 325000
    if not ready_attacker:
        return -1
    score = 360000
    if has_festival_dance_active(my_state):
        score += 20000
    if any(isinstance(p, Pokemon) and p.id == Thwackey for p in my_state.active + my_state.bench):
        score += 15000
    return score


def setup_score(card_id: int, field_counts, hand_counts, my_state, op_state, deck_state) -> int:
    threat = opponent_has_bench_damage_threat(op_state)
    big_hp_threat = opponent_has_big_hp_threat(op_state)
    has_dance_active = has_festival_dance_active(my_state)
    bench_count = len(my_state.bench)
    deck_adj = deck_card_adjustment(deck_state, card_id)

    if threat:
        if card_id == Rellor and likely_unavailable(deck_state, Rabsca, field_counts, hand_counts):
            return -20000
        if card_id == Rellor and field_counts[Rellor] + field_counts[Rabsca] == 0:
            return 78000 + deck_adj
        if card_id == Rabsca and field_counts[Rellor] > 0 and field_counts[Rabsca] == 0:
            return 82000 + deck_adj
        if card_id == Goldeen and not has_dance_active:
            return 72000 + deck_adj

    if card_id == Dipplin:
        score = 76000 if field_counts[Applin] > 0 else 16000
        if field_counts[Dipplin] == 0:
            score += 18000
        return score + deck_adj
    if card_id == Applin:
        if field_counts[Applin] + field_counts[Dipplin] == 0:
            return 62000 + deck_adj
        if field_counts[Applin] == 0 and bench_count < MAX_BENCH:
            return 58000 + deck_adj
        return (16000 if bench_count < MAX_BENCH else 1000) + deck_adj
    if card_id == Thwackey:
        score = 95000 if has_dance_active and field_counts[Grookey] > 0 else 30000
        if hand_counts[Thwackey] > 0:
            score -= 12000
        return score + deck_adj
    if card_id == Grookey:
        if field_counts[Grookey] < 3 and bench_count < MAX_BENCH:
            return 56000 - field_counts[Grookey] * 6000 + deck_adj
        return 5000 + deck_adj
    if card_id == Goldeen:
        if need_goldeen_from_poffin(field_counts, hand_counts):
            return 88000 + deck_adj
        if field_counts[Goldeen] + field_counts[Seaking] == 0:
            return (42000 if threat else 22000) + deck_adj
        return 4000 + deck_adj
    if card_id == Seaking:
        return (36000 if field_counts[Goldeen] > 0 else 4000) + deck_adj
    if card_id == Rellor:
        if likely_unavailable(deck_state, Rabsca, field_counts, hand_counts):
            return -20000
        if not threat:
            return -1
        return (25000 if field_counts[Rellor] + field_counts[Rabsca] == 0 and big_hp_threat else 12000) + deck_adj
    if card_id == Rabsca:
        if not threat:
            return -1
        return (30000 if field_counts[Rellor] > 0 and field_counts[Rabsca] == 0 else 3000) + deck_adj
    if card_id == Brave_Bangle:
        return (68000 if field_counts[Dipplin] > 0 else 15000) + deck_adj
    if card_id == Balloon:
        return (52000 if has_dance_active else 25000) + deck_adj
    if card_id == Crow_Grass_Energy:
        if sum(hand_counts[e] for e in ENERGY_CARDS) > 0:
            return 70000 + deck_adj
        return 52000 + deck_adj
    if card_id == Basic_Grass_Energy:
        if known_side_count(deck_state, Crow_Grass_Energy) > 0 or deck_card_adjustment(deck_state, Crow_Grass_Energy) < -20000:
            return 64000 + deck_adj
        return (48000 if sum(hand_counts[e] for e in ENERGY_CARDS) == 0 else 9000) + deck_adj
    if card_id == Festival_Grounds:
        return 95000 + deck_adj
    if card_id in SEARCH_ITEMS:
        return 52000 + deck_adj
    if card_id in DRAW_SUPPORTERS:
        return 45000 + deck_adj
    if card_id in DAMAGE_SUPPORTERS:
        return 18000 + deck_adj
    if card_id in RECOVERY_SUPPORTERS:
        return 12000 + deck_adj
    if card_id == Boss_Orders:
        return 12000 + deck_adj
    return 0


def primary_energy_line_available(deck_state, field_counts, hand_counts) -> bool:
    primary_ids = {Applin, Dipplin, Goldeen, Seaking}
    for card_id in primary_ids:
        if field_counts[card_id] > 0 or hand_counts[card_id] > 0:
            return True
    deck_counts = deck_state.possible_deck_counts()
    return any(deck_counts[card_id] > 0 for card_id in primary_ids)


def attach_score(
    pokemon: Pokemon,
    hand_card_id: int | None,
    hand_counts=None,
    deck_state=None,
    field_counts=None,
    *,
    is_active: bool = False,
) -> int:
    energy_count = pokemon_energy(pokemon)
    if hand_card_id in ENERGY_CARDS or hand_card_id is None:
        max_energy = MAX_ENERGY_BY_POKEMON.get(pokemon.id, 0)
        if energy_count >= max_energy:
            return -1
        if (
            deck_state is not None
            and field_counts is not None
            and hand_counts is not None
            and pokemon.id not in {Applin, Dipplin, Goldeen, Seaking}
            and primary_energy_line_available(deck_state, field_counts, hand_counts)
        ):
            if is_active and pokemon.id == Grookey:
                return 35000 - energy_count * 12000
            return -80000
    if hand_card_id == Brave_Bangle:
        if pokemon.id == Dipplin:
            return 86000 - len(pokemon.tools) * 20000
        if pokemon.id in ATTACKERS:
            return 30000
        return 2000
    if hand_card_id == Balloon:
        if not is_active:
            return -1
        if pokemon.id in (Grookey, Thwackey):
            return 120000
        if pokemon.id in FESTIVAL_DANCE_POKEMON:
            return 25000
        return -1

    if hand_card_id in ENERGY_CARDS or hand_card_id is None:
        if hand_card_id == Crow_Grass_Energy:
            if pokemon.id == Seaking:
                return -20000
            if is_grass_pokemon(pokemon.id):
                base = 12000 if hand_counts is not None and hand_counts[Basic_Grass_Energy] > 0 else 0
                return base + (94000 if pokemon.id == Dipplin else 56000 if pokemon.id == Applin else 44000)
        if hand_card_id == Basic_Grass_Energy and pokemon.id == Seaking:
            return 72000 - energy_count * 18000
        if pokemon.id == Dipplin:
            return 90000 - energy_count * 25000
        if pokemon.id == Applin:
            return 52000 - energy_count * 18000
        if pokemon.id in (Goldeen, Seaking):
            return 42000 - energy_count * 12000
        if pokemon.id == Thwackey:
            return 22000 - energy_count * 8000
        if pokemon.id == Grookey:
            return 16000 - energy_count * 6000
        return 5000 - energy_count * 1000

    return 0


def active_score(pokemon: Pokemon, my_state, op_state, *, setup: bool = False) -> int:
    score = pokemon_energy(pokemon) * 1000 - pokemon.hp
    threat = opponent_has_bench_damage_threat(op_state)
    if setup:
        setup_candidates = [
            card.id for card in my_state.hand
            if isinstance(card, (Pokemon, Card)) and card.id in BASIC_POKEMON
        ]
        has_non_grookey_non_rellor = any(card_id not in (Grookey, Rellor) for card_id in setup_candidates)
        if pokemon.id == Grookey and has_non_grookey_non_rellor:
            return -1000000
        if pokemon.id == Rellor and not threat:
            return -900000
        if pokemon.id in FESTIVAL_DANCE_POKEMON:
            return 200000 - pokemon.hp
        if pokemon.id == Applin:
            return 160000 - pokemon.hp
        if pokemon.id == Grookey:
            return 20000 - pokemon.hp
    thwackey_available = any(
        isinstance(p, Pokemon) and p.id == Thwackey
        for p in my_state.active + my_state.bench
    )
    if threat and pokemon.id in (Goldeen, Seaking):
        score += 95000
    elif pokemon.id == Dipplin:
        score += 90000
        score += len(my_state.bench) * 2000
    elif pokemon.id in FESTIVAL_DANCE_POKEMON:
        score += 85000
    elif pokemon.id == Applin:
        score += 70000 if setup and not threat else 12000
    elif pokemon.id == Thwackey:
        score -= 500000
    elif pokemon.id == Grookey:
        score += -10000 if setup else -500000
    elif pokemon.id in BASIC_POKEMON:
        score += 5000
    if pokemon.id in FESTIVAL_DANCE_POKEMON and thwackey_available:
        score += 90000
    return score


def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck

    deck_tracker.update(obs_dict)
    deck_state = deck_tracker.state

    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    op_index = 1 - my_index
    my_state = state.players[my_index]
    op_state = state.players[op_index]

    field_counts = count_cards(my_state.active + my_state.bench)
    hand_counts = count_cards(my_state.hand)
    discard_counts = count_cards(my_state.discard)
    current_stadium = stadium_id(state)
    active = my_state.active[0] if my_state.active else None
    can_play_festival = hand_counts[Festival_Grounds] > 0 and current_stadium != Festival_Grounds
    bench_threat = opponent_has_bench_damage_threat(op_state)
    boss_target_score = best_boss_target_score(
        op_state,
        my_state,
        hand_counts,
        current_stadium=current_stadium,
        can_play_festival=can_play_festival,
    )
    setup_needs_lillie = needs_lillie_setup(my_state, field_counts, hand_counts, bench_threat)
    op_active = op_state.active[0] if op_state.active else None
    with_festival_this_turn = current_stadium == Festival_Grounds or can_play_festival
    active_can_ko_with_energy = (
        isinstance(op_active, Pokemon)
        and not ready_to_attack(active)
        and active_attack_damage_with_energy(my_state, op_active, with_festival=with_festival_this_turn) >= op_active.hp
    )
    best_damage_supporter = best_damage_supporter_for_ko(
        my_state,
        op_active,
        hand_counts,
        with_festival=with_festival_this_turn,
    )
    bench_has_ready_attacker = any(
        isinstance(pokemon, Pokemon)
        and pokemon.id in ATTACKERS
        and pokemon_energy(pokemon) >= 1
        for pokemon in my_state.bench
    )
    bench_has_festival_dance = any(
        isinstance(pokemon, Pokemon) and pokemon.id in FESTIVAL_DANCE_POKEMON
        for pokemon in my_state.bench
    )
    clear_switch_target = clear_festival_switch_target(my_state)
    thwackey_in_play = field_counts[Thwackey] > 0
    active_grookey_stuck = isinstance(active, Pokemon) and active.id == Grookey
    should_play_festival_before_lillie = wants_festival_before_lillie(hand_counts, current_stadium)
    should_attach_before_lillie = hand_counts[Lillie_Determination] > 0 and setup_needs_lillie and not state.energyAttached
    active_at_risk = valuable_active_at_risk(active, op_state)
    bench_fill_for_ko = bench_fill_can_enable_ko(
        my_state,
        op_state,
        hand_counts,
        current_stadium=current_stadium,
        can_play_festival=can_play_festival,
    )
    prioritize_bench_fill_for_dipplin = should_fill_bench_before_dipplin_attack(
        my_state,
        op_state,
        field_counts,
        hand_counts,
        current_stadium=current_stadium,
        can_play_festival=can_play_festival,
    )

    scores: list[tuple[int, int]] = []
    for i, option in enumerate(select.option):
        score = 0

        if option.type == OptionType.NUMBER:
            score = option.number
        elif option.type == OptionType.YES:
            score = 1
        elif option.type == OptionType.CARD:
            card = get_card(obs, option.area, option.index, option.playerIndex)
            if card is not None:
                if context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
                    if isinstance(card, Pokemon):
                        if option.playerIndex == my_index:
                            score = active_score(card, my_state, op_state)
                            if card.id in (Grookey, Thwackey):
                                score -= 1000000
                        elif option.playerIndex == op_index:
                            target_damage = dipplin_damage(
                                my_state,
                                card,
                                with_festival=current_stadium == Festival_Grounds or can_play_festival,
                            )
                            score = prize_value(card.id) * 20000 + card.hp
                            if target_damage >= card.hp:
                                score += 100000
                elif context == SelectContext.SETUP_ACTIVE_POKEMON:
                    if isinstance(card, Pokemon):
                        score = active_score(card, my_state, op_state, setup=True)
                elif context in (SelectContext.TO_HAND, SelectContext.TO_BENCH):
                    score = setup_score(card.id, field_counts, hand_counts, my_state, op_state, deck_state)
                    if bench_fill_for_ko and context == SelectContext.TO_BENCH and card.id in BASIC_POKEMON:
                        score += 90000
                    if context == SelectContext.TO_BENCH and card.id in EVOLUTION_POKEMON:
                        score -= 20000
                    if context == SelectContext.TO_BENCH and card.id == Thwackey:
                        score += 50000
                    if context == SelectContext.TO_BENCH and len(my_state.bench) >= MAX_BENCH:
                        score = -1
                    if context == SelectContext.TO_BENCH and card.id == Grookey and field_counts[Grookey] >= 3:
                        score = -1
                    elif context == SelectContext.TO_BENCH and card.id == Grookey:
                        grookey_line_count = field_counts[Grookey] + field_counts[Thwackey]
                        if hand_counts[Dipplin] > 0 and field_counts[Applin] == 0 and grookey_line_count >= 1:
                            score -= 30000
                        elif hand_counts[Dipplin] > 0 and grookey_line_count <= 1:
                            score += 55000
                        else:
                            score += 25000
                    if context == SelectContext.TO_BENCH and card.id == Applin and hand_counts[Dipplin] > 0:
                        score += 90000
                    if context == SelectContext.TO_BENCH and card.id == Goldeen and need_goldeen_from_poffin(field_counts, hand_counts):
                        score += 90000
                    if context == SelectContext.TO_BENCH and card.id == Applin and bench_threat:
                        score -= 35000
                    if context == SelectContext.TO_HAND and card.id == Boss_Orders and boss_target_score > 0:
                        score += boss_target_score // 2
                    if context == SelectContext.TO_HAND and card.id == Festival_Grounds and should_play_festival_grounds(current_stadium, hand_counts):
                        score += 250000
                elif context == SelectContext.ATTACH_FROM:
                    if isinstance(card, Pokemon):
                        score = attach_score(
                            card,
                            None,
                            hand_counts,
                            deck_state,
                            field_counts,
                            is_active=option.area == AreaType.ACTIVE,
                        )
                elif context == SelectContext.DISCARD:
                    if option.area == AreaType.HAND and option.playerIndex == my_index:
                        if card.id == Festival_Grounds:
                            if hand_counts[Festival_Grounds] <= 1 and should_play_festival_grounds(current_stadium, hand_counts):
                                score = -100000
                            elif hand_counts[Festival_Grounds] > 1:
                                score = 25000
                            else:
                                score = -50000
                        elif card.id in ENERGY_CARDS and hand_counts[card.id] > 1:
                            score = 20000
                        elif hand_counts[card.id] > 1:
                            score = 15000
                        elif card.id == Applin and bench_threat:
                            score = 25000
                        elif card.id in (Lillie_Determination, Buddy_Buddy_Poffin, Dipplin, Thwackey):
                            score = -10000
                        else:
                            score = 0
                    elif option.area == AreaType.DISCARD:
                        score = setup_score(card.id, field_counts, hand_counts, my_state, op_state, deck_state)

        elif option.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, option.index, my_index)
            if card is not None:
                data = card_table.get(card.id)
                if data is not None and data.cardType == CardType.POKEMON:
                    score = setup_score(card.id, field_counts, hand_counts, my_state, op_state, deck_state) + 50000
                    if prioritize_bench_fill_for_dipplin and card.id in BASIC_POKEMON and len(my_state.bench) < MAX_BENCH:
                        can_place = (
                            (card.id == Grookey and field_counts[Grookey] < 3)
                            or (card.id == Goldeen and field_counts[Goldeen] < 2)
                            or (card.id == Applin and field_counts[Applin] + field_counts[Dipplin] < 4)
                            or (card.id == Rellor and field_counts[Rellor] < 1)
                        )
                        if can_place:
                            score += 280000 if current_stadium == Festival_Grounds else 180000
                    if card.id == Applin and bench_threat and field_counts[Dipplin] == 0:
                        score -= 35000
                    if card.id == Grookey and field_counts[Grookey] >= 3:
                        score = -1
                    elif card.id in BASIC_POKEMON and card.id != Grookey and field_counts[card.id] >= 2:
                        score = -1
                    elif card.id == Rellor and field_counts[Rellor] >= 1:
                        score = -1
                elif card.id in SEARCH_ITEMS:
                    if card.id == Buddy_Buddy_Poffin:
                        need_basics = len(my_state.bench) < MAX_BENCH and (
                            field_counts[Grookey] < 3
                            or field_counts[Applin] == 0
                            or field_counts[Applin] + field_counts[Dipplin] <= 1
                            or need_goldeen_from_poffin(field_counts, hand_counts)
                            or bench_fill_for_ko
                            or (
                                bench_threat
                                and field_counts[Rellor] + field_counts[Rabsca] == 0
                                and not likely_unavailable(deck_state, Rabsca, field_counts, hand_counts)
                            )
                        )
                        score = 125000 if need_basics else 45000
                        if bench_fill_for_ko:
                            score += 120000
                        if hand_counts[Dipplin] > 0 and field_counts[Applin] == 0:
                            score += 90000
                        if need_goldeen_from_poffin(field_counts, hand_counts):
                            score += 90000
                        if active_grookey_stuck:
                            score += 70000
                        score += search_targets_adjustment(deck_state, POFFIN_TARGETS) // 3
                        if all_known_side(deck_state, POFFIN_TARGETS):
                            score = -1
                    elif card.id == Poke_Pad:
                        need_thwackey = has_festival_dance_active(my_state) and field_counts[Grookey] > field_counts[Thwackey]
                        score = 105000 if need_thwackey else 40000
                        if bench_fill_for_ko:
                            score += 50000
                        if active_grookey_stuck:
                            score += 70000
                        score += search_targets_adjustment(deck_state, POKE_PAD_TARGETS) // 4
                        if need_thwackey and known_side_count(deck_state, Thwackey) >= my_deck.count(Thwackey) - field_counts[Thwackey] - hand_counts[Thwackey]:
                            score -= 70000
                    elif card.id == Bug_Catching_Set:
                        need_grass = (
                            field_counts[Dipplin] == 0
                            or sum(hand_counts[e] for e in ENERGY_CARDS) == 0
                            or len(my_state.bench) < MAX_BENCH
                        )
                        score = 170000 if need_grass else 150000
                        if bench_fill_for_ko:
                            score += 80000
                        if active_grookey_stuck:
                            score += 60000
                        score += search_targets_adjustment(deck_state, BUG_CATCHING_TARGETS) // 4
                    elif card.id == Secret_Box:
                        wants_box = (
                            field_counts[Dipplin] == 0
                            or not ready_to_attack(active)
                            or current_stadium != Festival_Grounds
                            or hand_counts[Brave_Bangle] == 0
                            or setup_needs_lillie
                        )
                        score = 88000 if wants_box else 30000
                        score += search_targets_adjustment(deck_state, SECRET_BOX_TARGETS) // 5
                elif card.id == Night_Stretcher:
                    if any(discard_counts[p] > 0 for p in BASIC_POKEMON | EVOLUTION_POKEMON):
                        score = 55000 if not critical_recovery_needed(field_counts, discard_counts) else 75000
                    else:
                        score = -1
                elif card.id == Switch:
                    if active_grookey_stuck and clear_switch_target:
                        score = 180000
                    elif thwackey_in_play and not has_festival_dance_active(my_state) and clear_switch_target:
                        score = 100000
                    elif bench_has_ready_attacker and not ready_to_attack(active) and clear_switch_target:
                        score = 65000
                    elif active_at_risk and clear_switch_target:
                        score = 64000
                    elif not has_festival_dance_active(my_state) and clear_switch_target:
                        score = 62000
                    elif isinstance(active, Pokemon) and active.id in FESTIVAL_DANCE_POKEMON:
                        score = 12000
                    else:
                        score = -1
                elif data is not None and data.cardType == CardType.STADIUM:
                    if card.id == Festival_Grounds:
                        score = play_festival_grounds_score(
                            my_state,
                            current_stadium=current_stadium,
                            hand_counts=hand_counts,
                            ready_attacker=ready_to_attack(active),
                            before_lillie=should_play_festival_before_lillie,
                        )
                    else:
                        score = -1
                elif data is not None and (
                    data.cardType == CardType.SUPPORTER
                    or card.id in DRAW_SUPPORTERS
                    or card.id in DAMAGE_SUPPORTERS
                    or card.id in RECOVERY_SUPPORTERS
                    or card.id == Boss_Orders
                ):
                    if card.id == Boss_Orders:
                        score = 85000 + boss_target_score if boss_target_score > 0 and ready_to_attack(active) and not setup_needs_lillie else -1
                    elif card.id in DRAW_SUPPORTERS:
                        score = 98000 if setup_needs_lillie else 30000
                        if should_play_festival_before_lillie:
                            score = min(score, 80000)
                    elif card.id in DAMAGE_SUPPORTERS:
                        if setup_needs_lillie:
                            score = -1
                        elif card.id == best_damage_supporter:
                            score = 93000 if card.id == Suguri else 94000
                        elif isinstance(op_active, Pokemon) and dipplin_damage(my_state, op_active, with_festival=with_festival_this_turn, supporter_id=card.id) >= op_active.hp:
                            score = 90000
                        else:
                            score = -1
                    elif card.id in RECOVERY_SUPPORTERS:
                        score = 82000 if critical_recovery_needed(field_counts, discard_counts) else -1
                    else:
                        score = 25000

        elif option.type == OptionType.ATTACH:
            pokemon = get_card(obs, option.inPlayArea, option.inPlayIndex, my_index)
            hand_card = get_card(obs, AreaType.HAND, option.index, my_index)
            hand_card_id = hand_card.id if hand_card is not None else None
            if isinstance(pokemon, Pokemon):
                score = attach_score(
                    pokemon,
                    hand_card_id,
                    hand_counts,
                    deck_state,
                    field_counts,
                    is_active=option.inPlayArea == AreaType.ACTIVE,
                )
                if (
                    active_can_ko_with_energy
                    and option.inPlayArea == AreaType.ACTIVE
                    and pokemon.id in ATTACKERS
                    and hand_card_id in ENERGY_CARDS
                ):
                    score += 250000
                if should_attach_before_lillie and hand_card_id in ENERGY_CARDS:
                    score += 45000

        elif option.type == OptionType.EVOLVE:
            pokemon = get_card(obs, option.inPlayArea, option.inPlayIndex, my_index)
            if isinstance(pokemon, Pokemon):
                if pokemon.id == Applin:
                    score = 330000
                elif pokemon.id == Grookey:
                    score = 320000 if has_festival_dance_active(my_state) else 280000
                    if option.inPlayArea == AreaType.BENCH:
                        score += 50000
                    else:
                        score = -1
                elif pokemon.id == Rellor:
                    score = 310000 if bench_threat else 260000
                elif pokemon.id == Goldeen:
                    score = 290000
                    if sole_goldeen_festival_dance_in_play(field_counts):
                        score = -1
                else:
                    score = 260000
                score += pokemon_energy(pokemon)
            else:
                score = 260000

        elif option.type == OptionType.ABILITY:
            card = get_card(obs, option.area, option.index, my_index)
            if isinstance(card, Pokemon) and card.id == Thwackey and has_festival_dance_active(my_state):
                score = 200000
            else:
                score = 30000

        elif option.type == OptionType.RETREAT:
            if active_grookey_stuck and clear_switch_target:
                score = 160000
            elif thwackey_in_play and not has_festival_dance_active(my_state) and clear_switch_target:
                score = 98000
            elif bench_has_ready_attacker and not ready_to_attack(active) and clear_switch_target:
                score = 62000
            elif active_at_risk and clear_switch_target:
                score = 52000
            elif not has_festival_dance_active(my_state) and clear_switch_target:
                score = 40000
            elif (
                isinstance(active, Pokemon)
                and active.id == Applin
                and field_counts[Dipplin] > 0
                and bench_has_festival_dance
                and pokemon_energy(active) == 0
            ):
                score = 18000
            else:
                score = -1

        elif option.type == OptionType.ATTACK:
            score = attack_score(my_state, op_state, current_stadium=current_stadium)
            if prioritize_bench_fill_for_dipplin and len(my_state.bench) < MAX_BENCH:
                score = -1
            elif (
                play_festival_grounds_score(
                    my_state,
                    current_stadium=current_stadium,
                    hand_counts=hand_counts,
                    ready_attacker=ready_to_attack(active),
                    before_lillie=False,
                )
                > 0
            ):
                score = -1

        elif option.type == OptionType.END:
            score = -1

        scores.append((score, i))

    scores.sort(key=lambda x: x[0], reverse=True)
    result = [idx for _, idx in scores[: select.maxCount]]
    if len(result) < select.minCount:
        result = [idx for _, idx in scores[: select.minCount]]
    return result
