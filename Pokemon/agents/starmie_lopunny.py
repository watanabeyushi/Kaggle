import os
from collections import defaultdict

from cg.api import AreaType, CardType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class

"""
Starmie ex / Mega Lopunny ex Deck
Custom list (pnote). Starter rule-based agent — extend scoring as needed.
"""

file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path
with open(file_path, "r") as file:
    csv = file.read().split("\n")
my_deck = [int(csv[i]) for i in range(60)]

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}

# Pokemon
Staryu = 1030  # ×4
Starmie_ex = 1031  # ×3
Buneary = 848  # ×2
Lopunny_ex = 849  # ×2
Dunsparce = 305  # ×3
Dudunsparce = 66  # ×2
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
Boss_Orders = 1182  # ×3
# Stadium
Dangerous_Ruins = 1260  # ×3
# Energy
Basic_Water_Energy = 3  # ×4
Ignition_Energy = 17  # ×4
Legacy_Energy = 12  # ×1 (ACE SPEC)

ATTACKERS = {Starmie_ex, Lopunny_ex}
BASIC_SETUP = {Staryu, Buneary, Dunsparce}
EVOLUTIONS = {Starmie_ex, Lopunny_ex, Dudunsparce}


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


def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck

    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]
    op_active_hp = op_state.active[0].hp if op_state.active else 999

    field_counts: defaultdict[int, int] = defaultdict(int)
    hand_counts: defaultdict[int, int] = defaultdict(int)
    for p in my_state.active + my_state.bench:
        field_counts[p.id] += 1
    for c in my_state.hand:
        hand_counts[c.id] += 1

    bench_attacker = any(
        isinstance(p, Pokemon) and p.id in ATTACKERS and pokemon_energy(p) >= 2
        for p in my_state.bench
    )
    active = my_state.active[0] if my_state.active else None
    active_id = active.id if active else 0
    active_energy = pokemon_energy(active)

    scores: list[tuple[int, int]] = []
    for i, o in enumerate(select.option):
        score = 0
        if o.type == OptionType.NUMBER:
            score = o.number
        elif o.type == OptionType.YES:
            score = 1
        elif o.type == OptionType.ATTACH or context == SelectContext.ATTACH_FROM:
            if o.type == OptionType.ATTACH:
                p = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            else:
                p = get_card(obs, o.area, o.index, o.playerIndex)
            score = 50000
            if p is not None and isinstance(p, Pokemon):
                if p.id == Starmie_ex:
                    score += 5000 - pokemon_energy(p) * 500
                elif p.id == Lopunny_ex:
                    score += 4000 - pokemon_energy(p) * 400
                elif p.id in BASIC_SETUP:
                    score += 1000 - pokemon_energy(p) * 100
                if o.inPlayArea == AreaType.ACTIVE and not bench_attacker:
                    score += 2000
        elif o.type == OptionType.CARD:
            c = get_card(obs, o.area, o.index, o.playerIndex)
            if c is not None:
                if context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE, SelectContext.SETUP_ACTIVE_POKEMON):
                    if isinstance(c, Pokemon):
                        score -= c.hp
                        if c.id == Starmie_ex and pokemon_energy(c) >= 2:
                            score += 100000
                        elif c.id == Lopunny_ex and pokemon_energy(c) >= 2:
                            score += 90000
                        elif c.id in BASIC_SETUP:
                            score += 5000
                elif context in (SelectContext.TO_HAND, SelectContext.TO_BENCH):
                    if c.id in ATTACKERS and field_counts[c.id] + hand_counts[c.id] == 0:
                        score += 50000
                    elif c.id in BASIC_SETUP and field_counts[c.id] == 0:
                        score += 30000
                    elif c.id in (Basic_Water_Energy, Ignition_Energy, Legacy_Energy):
                        score += 5000
                    elif hand_counts[c.id] >= 2:
                        score -= 20000
                elif context == SelectContext.DISCARD:
                    if o.area == AreaType.HAND and o.playerIndex == my_index:
                        if c.id in (Basic_Water_Energy, Ignition_Energy):
                            score += 100
                        elif c.id in (Hilda, Lillie_Determination, Pokegear_3_0):
                            score -= 50
                        else:
                            score += 10
        elif o.type == OptionType.PLAY:
            c = get_card(obs, AreaType.HAND, o.index, my_index)
            if c is not None:
                data = card_table[c.id]
                if data.cardType == CardType.STADIUM:
                    score = 85000 if c.id == Dangerous_Ruins else 80000
                elif data.cardType == CardType.SUPPORTER:
                    score = 25000
                    if c.id == Lillie_Determination:
                        score += 2000
                    elif c.id == Hilda:
                        score += 1500
                    elif c.id == Boss_Orders:
                        score += 1000
                    elif c.id == Wallys_Compassion:
                        score += 500
                elif data.cardType == CardType.POKEMON:
                    score = 100000
                    if c.id == Dunsparce and field_counts[Dunsparce] >= 3:
                        score = -1
                    elif c.id == Staryu and field_counts[Staryu] >= 4:
                        score = -1
                    elif c.id == Buneary and field_counts[Buneary] >= 2:
                        score = -1
                elif c.id == Buddy_Buddy_Poffin:
                    score = 80000
                elif c.id == Poke_Pad:
                    score = 79000
                elif c.id == Pokegear_3_0:
                    score = 78000
                elif c.id == Mega_Signal:
                    score = 77000 if field_counts[Lopunny_ex] + hand_counts[Lopunny_ex] == 0 else 40000
                elif c.id == Night_Stretcher:
                    score = 75000 if field_counts[Starmie_ex] + field_counts[Lopunny_ex] > 0 else -1
                elif c.id == Switch:
                    score = 70000 if active_id in ATTACKERS and active_energy >= 2 else 30000
        elif o.type == OptionType.EVOLVE:
            score = 110000
        elif o.type == OptionType.RETREAT:
            score = 60000 if active_id in ATTACKERS and active_energy >= 2 else -1
        elif o.type == OptionType.ATTACK:
            score = 90000 if active_id in ATTACKERS and active_energy >= 2 else 1000
            if active_id == Starmie_ex and op_active_hp <= 90:
                score += 5000
        elif o.type == OptionType.END:
            score = -1

        scores.append((score, i))

    scores.sort(key=lambda x: x[0], reverse=True)
    result = [idx for _, idx in scores[: select.maxCount]]
    if len(result) < select.minCount:
        result = [idx for _, idx in scores[: select.minCount]]
    return result
