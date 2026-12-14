import os
from collections import defaultdict

from cg.api import AreaType, CardType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class

try:
    from deck_state_tools import DeckTracker
except ImportError:
    from src.deck_state_tools import DeckTracker

"""
Starmie ex / Mega Lopunny ex Deck with Mashimashira.
Rule-based agent with deck/side tracking via deck_state_tools.
"""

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
Staryu = 1030  # ×4
Starmie_ex = 1031  # ×4
Buneary = 848  # ×2
Lopunny_ex = 849  # ×2
Mashimashira = 112  # ×2
# Items
Pokegear_3_0 = 1122  # ×4
Buddy_Buddy_Poffin = 1086  # ×4
Poke_Pad = 1152  # ×4
Mega_Signal = 1145  # ×3
Night_Stretcher = 1097  # ×2
Switch = 1123  # ×2
# Supporters
Hilda = 1225  # ×4
Wallys_Compassion = 1229  # ×2
Lillie_Determination = 1227  # ×4
Boss_Orders = 1182  # ×4
# Stadium
Dangerous_Ruins = 1260  # ×3
# Energy
Basic_Water_Energy = 3  # ×4
Ignition_Energy = 17  # ×3
Basic_Darkness_Energy = 7  # ×2
Legacy_Energy = 12  # ×1 (ACE SPEC)

STARMIE_ATTACK_DAMAGE = 90
LOPUNNY_MIN_DAMAGE = 90
LOPUNNY_MAX_DAMAGE = 180
ATTACK_ENERGY_NEED = 2

ATTACKERS = {Starmie_ex, Lopunny_ex}
BASIC_SETUP = {Staryu, Buneary}
POFFIN_TARGETS = BASIC_SETUP
POKE_PAD_TARGETS = {Staryu, Buneary, Starmie_ex, Lopunny_ex, Mashimashira}
HILDA_TARGETS = {
    Starmie_ex,
    Lopunny_ex,
    Basic_Water_Energy,
    Ignition_Energy,
    Basic_Darkness_Energy,
    Legacy_Energy,
}
POKEGEAR_TARGETS = {Hilda, Lillie_Determination, Wallys_Compassion, Boss_Orders}
HAND_ENERGY_CARDS = {Basic_Water_Energy, Ignition_Energy}

DECK_SIDE_PENALTY = 30000
DECK_IN_DECK_BONUS = 10000
DECK_TOP_BONUS = 15000
DECK_REQUIRED_BONUS = 8000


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
    if pokemon is None or not isinstance(pokemon, Pokemon):
        return 0
    return len(pokemon.energies)


def card_data(card_id: int):
    return card_table.get(card_id)


def is_basic_pokemon_card(card_id: int) -> bool:
    data = card_data(card_id)
    return data is not None and data.cardType == CardType.POKEMON and bool(data.basic)


def prize_value(card_id: int) -> int:
    data = card_data(card_id)
    if data is None:
        return 1
    if data.megaEx:
        return 3
    if data.ex:
        return 2
    return 1


def can_ko_with_starmie(hp: int) -> bool:
    return hp <= STARMIE_ATTACK_DAMAGE


def can_ko_with_lopunny(hp: int, *, optimistic: bool = False) -> bool:
    if optimistic:
        return hp <= LOPUNNY_MAX_DAMAGE
    return hp <= LOPUNNY_MIN_DAMAGE


def deck_card_adjustment(deck_state, card_id: int) -> int:
    adjustment = 0
    inferred_side = deck_state.inferred_side_cards.get(card_id, 0)
    if inferred_side > 0:
        adjustment -= DECK_SIDE_PENALTY * inferred_side

    if deck_state.known_deck_counts is not None:
        remaining = deck_state.known_deck_counts.get(card_id, 0)
        if remaining > 0:
            adjustment += DECK_IN_DECK_BONUS * min(remaining, 2)
        else:
            adjustment -= DECK_SIDE_PENALTY
    elif deck_state.required_deck_cards.get(card_id, 0) > 0:
        adjustment += DECK_REQUIRED_BONUS

    top = deck_state.top_ordered
    if top and card_id in top[:5]:
        adjustment += DECK_TOP_BONUS - top.index(card_id) * 1000
    adjustment += deck_state.top_unordered.get(card_id, 0) * 5000
    return adjustment


def search_targets_adjustment(deck_state, target_card_ids: set[int]) -> int:
    adjustment = 0
    for card_id in target_card_ids:
        inferred_side = deck_state.inferred_side_cards.get(card_id, 0)
        if inferred_side > 0:
            adjustment -= 12000 * inferred_side
        if deck_state.known_deck_counts is not None:
            remaining = deck_state.known_deck_counts.get(card_id, 0)
            if remaining > 0:
                adjustment += 10000 * min(remaining, 2)
    return adjustment


def energy_draw_soon_bonus(deck_state) -> int:
    bonus = 0
    for card_id in HAND_ENERGY_CARDS:
        if deck_state.top_ordered[:2].count(card_id) > 0:
            bonus += 8000
        bonus += min(deck_state.top_unordered.get(card_id, 0), 2) * 4000
    return bonus


def mashimashira_has_dark_energy(pokemon: Pokemon) -> bool:
    return any(
        getattr(energy_card, "id", None) == Basic_Darkness_Energy
        for energy_card in getattr(pokemon, "energyCards", [])
    )


def pokemon_needs_attack_energy(pokemon: Pokemon) -> bool:
    return pokemon.id in ATTACKERS and pokemon_energy(pokemon) < ATTACK_ENERGY_NEED


def attackers_still_need_energy(my_state) -> bool:
    for pokemon in my_state.active + my_state.bench:
        if isinstance(pokemon, Pokemon) and pokemon_needs_attack_energy(pokemon):
            return True
    return False


def mashimashira_needing_dark(my_state) -> list[Pokemon]:
    needing: list[Pokemon] = []
    for pokemon in my_state.active + my_state.bench:
        if isinstance(pokemon, Pokemon) and pokemon.id == Mashimashira and not mashimashira_has_dark_energy(pokemon):
            needing.append(pokemon)
    return needing


def attach_target_score(
    pokemon: Pokemon,
    *,
    energy_card_id: int | None,
    to_active: bool,
    bench_attacker: bool,
    attackers_need: bool,
) -> int:
    if energy_card_id == Legacy_Energy:
        if pokemon.id == Lopunny_ex:
            return 75000 - pokemon_energy(pokemon) * 500
        return -40000

    if energy_card_id == Basic_Darkness_Energy:
        if pokemon.id == Mashimashira and not mashimashira_has_dark_energy(pokemon):
            return 85000 if not attackers_need else 25000
        return -35000

    if attackers_need:
        score = 50000
        if pokemon.id == Starmie_ex:
            score += 5000 - pokemon_energy(pokemon) * 500
        elif pokemon.id == Lopunny_ex:
            score += 4000 - pokemon_energy(pokemon) * 400
        elif pokemon.id in BASIC_SETUP:
            score += 1000 - pokemon_energy(pokemon) * 100
        if to_active and not bench_attacker:
            score += 2000
        return score

    if pokemon.id == Mashimashira and not mashimashira_has_dark_energy(pokemon):
        return 70000
    if pokemon.id in ATTACKERS:
        return 15000 - pokemon_energy(pokemon) * 1000
    if pokemon.id in BASIC_SETUP:
        return 5000
    return 1000


def opponent_bench_ko_targets(op_state, *, can_starmie_attack: bool, can_lopunny_attack: bool) -> list[Pokemon]:
    targets: list[Pokemon] = []
    for pokemon in op_state.bench:
        if not isinstance(pokemon, Pokemon):
            continue
        data = card_data(pokemon.id)
        if data is None or not (data.ex or data.megaEx):
            continue
        hp = pokemon.hp
        if can_starmie_attack and can_ko_with_starmie(hp):
            targets.append(pokemon)
        elif can_lopunny_attack and can_ko_with_lopunny(hp):
            targets.append(pokemon)
    return targets


def opponent_gust_target_score(
    pokemon: Pokemon,
    *,
    can_starmie_attack: bool,
    can_lopunny_attack: bool,
) -> int:
    data = card_data(pokemon.id)
    if data is None:
        return -10000
    hp = pokemon.hp
    koable = False
    score = prize_value(pokemon.id) * 8000
    if data.ex or data.megaEx:
        score += 15000

    if can_starmie_attack and can_ko_with_starmie(hp):
        score += 120000
        koable = True
    elif can_lopunny_attack and can_ko_with_lopunny(hp):
        score += 100000
        koable = True
    elif can_lopunny_attack and can_ko_with_lopunny(hp, optimistic=True):
        score += 40000

    if not koable:
        return -10000
    score -= hp
    return score


def boss_orders_play_score(
    op_state,
    *,
    can_starmie_attack: bool,
    can_lopunny_attack: bool,
    op_active_hp: int,
) -> int:
    if can_starmie_attack and can_ko_with_starmie(op_active_hp):
        return -1
    if can_lopunny_attack and can_ko_with_lopunny(op_active_hp):
        return -1
    if opponent_bench_ko_targets(
        op_state,
        can_starmie_attack=can_starmie_attack,
        can_lopunny_attack=can_lopunny_attack,
    ):
        return 62000
    return -1


def dangerous_ruins_play_score(
    *,
    turn: int,
    stadium_id: int,
    op_bench_count: int,
    op_basic_bench_count: int,
    need_setup: bool,
) -> int:
    if stadium_id == Dangerous_Ruins:
        return -1
    score = 45000
    if turn <= 3:
        score += 25000
    if op_bench_count < 4:
        score += 15000
    if op_basic_bench_count <= 1:
        score += 10000
    if stadium_id != 0 and stadium_id != Dangerous_Ruins:
        score += 12000
    if need_setup and turn <= 2:
        score -= 20000
    return score


def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck

    deck_tracker.update(obs_dict)
    deck_state = deck_tracker.state
    draw_soon = energy_draw_soon_bonus(deck_state)

    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    op_index = 1 - my_index
    my_state = state.players[my_index]
    op_state = state.players[op_index]
    op_active = op_state.active[0] if op_state.active else None
    op_active_hp = op_active.hp if op_active else 999

    stadium_id = 0
    if state.stadium:
        stadium_card = state.stadium[0]
        stadium_id = stadium_card.id if stadium_card is not None else 0

    field_counts: defaultdict[int, int] = defaultdict(int)
    hand_counts: defaultdict[int, int] = defaultdict(int)
    for p in my_state.active + my_state.bench:
        if p is None:
            continue
        field_counts[p.id] += 1
    for c in my_state.hand:
        if c is None:
            continue
        hand_counts[c.id] += 1

    active = my_state.active[0] if my_state.active and isinstance(my_state.active[0], Pokemon) else None
    active_id = active.id if active else 0
    active_energy = pokemon_energy(active)
    can_starmie_attack = active_id == Starmie_ex and active_energy >= 2
    can_lopunny_attack = active_id == Lopunny_ex and active_energy >= 2
    bench_attacker = any(
        isinstance(p, Pokemon) and p.id in ATTACKERS and pokemon_energy(p) >= 2
        for p in my_state.bench
    )
    need_setup = (
        field_counts[Starmie_ex] + hand_counts[Starmie_ex] == 0
        or field_counts[Lopunny_ex] + hand_counts[Lopunny_ex] == 0
        or field_counts[Staryu] + field_counts[Buneary] < 2
    )
    op_basic_bench_count = sum(
        1 for p in op_state.bench if isinstance(p, Pokemon) and is_basic_pokemon_card(p.id)
    )
    attackers_need = attackers_still_need_energy(my_state)
    mashi_need_dark = mashimashira_needing_dark(my_state)

    scores: list[tuple[int, int]] = []
    for i, o in enumerate(select.option):
        score = 0
        if o.type == OptionType.NUMBER:
            score = o.number
        elif o.type == OptionType.YES:
            score = 1
        elif o.type == OptionType.ATTACH:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            legacy_in_hand = hand_counts[Legacy_Energy] > 0
            other_attack_energy = any(hand_counts[energy_id] > 0 for energy_id in HAND_ENERGY_CARDS)
            energy_card_id = Legacy_Energy if legacy_in_hand and not other_attack_energy else None
            if isinstance(pokemon, Pokemon):
                score = attach_target_score(
                    pokemon,
                    energy_card_id=energy_card_id,
                    to_active=o.inPlayArea == AreaType.ACTIVE,
                    bench_attacker=bench_attacker,
                    attackers_need=attackers_need,
                ) - draw_soon // 2
                if legacy_in_hand and pokemon.id == Lopunny_ex:
                    score += 15000
        elif o.type == OptionType.CARD:
            c = get_card(obs, o.area, o.index, o.playerIndex)
            if c is not None:
                deck_adj = deck_card_adjustment(deck_state, c.id)
                if context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE, SelectContext.SETUP_ACTIVE_POKEMON):
                    if isinstance(c, Pokemon):
                        if o.playerIndex == op_index:
                            score = opponent_gust_target_score(
                                c,
                                can_starmie_attack=can_starmie_attack,
                                can_lopunny_attack=can_lopunny_attack,
                            )
                        else:
                            score -= c.hp
                            score += deck_adj
                            if c.id == Starmie_ex and pokemon_energy(c) >= 2:
                                score += 100000
                            elif c.id == Lopunny_ex and pokemon_energy(c) >= 2:
                                score += 90000
                            elif c.id in BASIC_SETUP:
                                score += 5000
                elif context == SelectContext.ATTACH_FROM:
                    has_lopunny = field_counts[Lopunny_ex] > 0 or hand_counts[Lopunny_ex] > 0
                    if c.id == Legacy_Energy:
                        score = 80000 if has_lopunny else -40000
                    elif c.id == Basic_Darkness_Energy:
                        score = 85000 if mashi_need_dark and not attackers_need else 20000 if mashi_need_dark else -20000
                    elif c.id in HAND_ENERGY_CARDS:
                        score = 40000 if attackers_need else 5000
                    else:
                        score = -10000
                elif context in (SelectContext.TO_HAND, SelectContext.TO_BENCH):
                    score += deck_adj
                    if c.id in ATTACKERS and field_counts[c.id] + hand_counts[c.id] == 0:
                        score += 50000
                    elif c.id == Mashimashira and field_counts[Mashimashira] == 0:
                        score += 35000
                    elif c.id in BASIC_SETUP and field_counts[c.id] == 0:
                        score += 30000
                    elif c.id in HAND_ENERGY_CARDS:
                        score += 5000
                    elif c.id == Basic_Darkness_Energy and mashi_need_dark:
                        score += 15000
                    elif c.id == Legacy_Energy:
                        score -= 30000
                    elif hand_counts[c.id] >= 2:
                        score -= 20000
                elif context == SelectContext.DISCARD:
                    if o.area == AreaType.HAND and o.playerIndex == my_index:
                        if c.id in HAND_ENERGY_CARDS:
                            score += 100
                            if draw_soon > 0:
                                score += 500
                        elif c.id == Basic_Darkness_Energy and mashi_need_dark:
                            score -= 200
                        elif c.id == Legacy_Energy:
                            score -= 500
                        elif c.id in (Hilda, Lillie_Determination, Pokegear_3_0):
                            score -= 50
                        else:
                            score += 10
        elif o.type == OptionType.PLAY:
            c = get_card(obs, AreaType.HAND, o.index, my_index)
            if c is not None:
                data = card_table[c.id]
                if data.cardType == CardType.STADIUM:
                    if c.id == Dangerous_Ruins:
                        score = dangerous_ruins_play_score(
                            turn=state.turn,
                            stadium_id=stadium_id,
                            op_bench_count=sum(1 for p in op_state.bench if isinstance(p, Pokemon)),
                            op_basic_bench_count=op_basic_bench_count,
                            need_setup=need_setup,
                        )
                    else:
                        score = 80000
                elif data.cardType == CardType.SUPPORTER:
                    score = 25000
                    if c.id == Lillie_Determination:
                        score += 2000 + draw_soon // 3
                    elif c.id == Hilda:
                        score += 1500 + search_targets_adjustment(deck_state, HILDA_TARGETS) // 4
                    elif c.id == Boss_Orders:
                        boss_score = boss_orders_play_score(
                            op_state,
                            can_starmie_attack=can_starmie_attack,
                            can_lopunny_attack=can_lopunny_attack,
                            op_active_hp=op_active_hp,
                        )
                        score = boss_score if boss_score > 0 else -1
                    elif c.id == Wallys_Compassion:
                        score += 500
                elif data.cardType == CardType.POKEMON:
                    score = 100000 + deck_card_adjustment(deck_state, c.id) // 5
                    if c.id == Mashimashira:
                        score = 92000 + deck_card_adjustment(deck_state, c.id) // 5
                        if field_counts[Mashimashira] >= 2:
                            score = -1
                    elif c.id == Staryu and field_counts[Staryu] >= 4:
                        score = -1
                    elif c.id == Buneary and field_counts[Buneary] >= 2:
                        score = -1
                elif c.id == Buddy_Buddy_Poffin:
                    score = 80000 + search_targets_adjustment(deck_state, POFFIN_TARGETS)
                elif c.id == Poke_Pad:
                    score = 79000 + search_targets_adjustment(deck_state, POKE_PAD_TARGETS)
                elif c.id == Pokegear_3_0:
                    score = 78000 + search_targets_adjustment(deck_state, POKEGEAR_TARGETS)
                elif c.id == Mega_Signal:
                    base = 77000 if field_counts[Lopunny_ex] + hand_counts[Lopunny_ex] == 0 else 40000
                    score = base + search_targets_adjustment(deck_state, {Lopunny_ex})
                elif c.id == Night_Stretcher:
                    recover_targets = {Starmie_ex, Lopunny_ex, Staryu, Buneary}
                    recover_bonus = sum(
                        deck_state.inferred_side_cards.get(card_id, 0) * 8000
                        for card_id in recover_targets
                    )
                    if field_counts[Starmie_ex] + field_counts[Lopunny_ex] > 0 or recover_bonus > 0:
                        score = 75000 + recover_bonus
                    else:
                        score = -1
                elif c.id == Switch:
                    score = 70000 if active_id in ATTACKERS and active_energy >= 2 else 30000
        elif o.type == OptionType.ABILITY:
            pokemon = get_card(obs, o.area, o.index, my_index)
            if isinstance(pokemon, Pokemon) and pokemon.id == Mashimashira and mashimashira_has_dark_energy(pokemon):
                score = 82000
            else:
                score = -1
        elif o.type == OptionType.EVOLVE:
            score = 110000
        elif o.type == OptionType.RETREAT:
            score = 60000 if active_id in ATTACKERS and active_energy >= 2 else -1
        elif o.type == OptionType.ATTACK:
            score = 90000 if active_id in ATTACKERS and active_energy >= 2 else 1000
            if active_id == Starmie_ex and can_ko_with_starmie(op_active_hp):
                score += 5000
            if active_id == Lopunny_ex and can_ko_with_lopunny(op_active_hp):
                score += 5000
            if draw_soon > 0 and active_energy >= 2:
                score += 2000
        elif o.type == OptionType.END:
            score = -1

        scores.append((score, i))

    scores.sort(key=lambda x: x[0], reverse=True)
    result = [idx for _, idx in scores[: select.maxCount]]
    if len(result) < select.minCount:
        result = [idx for _, idx in scores[: select.minCount]]
    return result
