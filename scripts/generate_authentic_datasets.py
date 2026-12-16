"""
generate_authentic_datasets.py — Генератор массивных аутентичных компендиумов ARES.

Программно формирует, валидирует через Pydantic-модель RulesPreset и сохраняет
в каталог presets/ три крупных сбалансированных набора правил (по 8 архетипов,
20+ предметов экипировки, 10+ боевых расходников, 35+ способностей и max_turns=40):
  1. presets/dnd_archetypes.json     — D&D 5e (5-й уровень, экономика действий и ячеек).
  2. presets/pf2e_3action_rules.json — Pathfinder 2e Remaster (3 ОД, штраф MAP, алхимия).
  3. presets/d100_pool_rules.json    — Мрачное фэнтези (4 d100_under + 4 dice_pool).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ares.models import (
    Actor,
    CombatConfig,
    ConsumableItem,
    EquipmentItem,
    Skill,
    SkillType,
    StatusEffect,
    EffectType,
)
from ares.rules_manager import PRESETS_DIR, RulesPreset, save_rules


# =========================================================================
# Вспомогательные фабрики объектов
# =========================================================================

def _eff(name: str, eff_type: EffectType, value: int, duration: int) -> StatusEffect:
    return StatusEffect(name=name, effect_type=eff_type, value=value, duration=duration)


def _skill(
    name: str,
    *,
    damage: int = 0,
    damage_formula: str | None = None,
    heal_formula: str | None = None,
    cooldown: int = 0,
    skill_type: SkillType = SkillType.PHYSICAL,
    tags: list[str] | None = None,
    applied_effect: StatusEffect | None = None,
    target_self: bool = False,
    resolution_type: str = "d20_over",
    resolution_params: dict[str, Any] | None = None,
    resource_costs: dict[str, int] | None = None,
    dc: int = 14,
    half_on_save: bool = True,
    crit_chance: float = 0.05,
) -> Skill:
    delivery = (
        "saving_throw"
        if resolution_type == "saving_throw"
        else ("auto" if resolution_type == "auto" else "attack_roll")
    )
    costs = dict(resource_costs or {})
    legacy_mp = costs.get("mp", 0)
    return Skill(
        name=name,
        cost=legacy_mp,
        damage=damage,
        damage_formula=damage_formula,
        heal_formula=heal_formula,
        cooldown=cooldown,
        skill_type=skill_type,
        tags=list(tags or []),
        crit_chance=crit_chance,
        damage_variance=0.0,
        applied_effect=applied_effect,
        target_self=target_self,
        delivery_type=delivery,
        resolution_type=resolution_type,
        resolution_params=dict(resolution_params or {}),
        resource_costs=costs,
        dc=dc,
        half_on_save=half_on_save,
    )


def _equip(
    name: str,
    slot: str,
    *,
    stat_modifiers: dict[str, int] | None = None,
    weapon_damage_formula: str | None = None,
    granted_skill: Skill | None = None,
) -> EquipmentItem:
    return EquipmentItem(
        name=name,
        slot=slot,  # type: ignore[arg-type]
        stat_modifiers=dict(stat_modifiers or {}),
        weapon_damage_formula=weapon_damage_formula,
        granted_skill=granted_skill,
    )


def _consumable(
    name: str,
    quantity: int,
    resource_costs: dict[str, int],
    effect_skill: Skill,
) -> ConsumableItem:
    return ConsumableItem(
        name=name,
        quantity=quantity,
        max_quantity=quantity,
        resource_costs=dict(resource_costs),
        effect_skill=effect_skill,
    )


# =========================================================================
# 1. D&D 5e — Компендиум 8 архетипов 5-го уровня
# =========================================================================

def build_dnd_compendium() -> RulesPreset:
    """Формирует компендиум D&D 5e (8 архетипов, экономика action/bonus_action и ячеек)."""
    cfg = CombatConfig(
        max_turns=40,
        mp_regen=0,
        is_stochastic=True,
        max_actions_per_turn=2,
        enable_map=False,
    )

    # Общие фабрики аутентичных расходников D&D 5e
    def healing_potion(qty: int = 2) -> ConsumableItem:
        return _consumable(
            "Зелье лечения",
            qty,
            {"bonus_action": 1},
            _skill(
                "Зелье лечения",
                heal_formula="2d4 + 2",
                skill_type=SkillType.MAGICAL,
                tags=["heal", "consumable"],
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1},
            ),
        )

    def greater_healing_potion(qty: int = 1) -> ConsumableItem:
        return _consumable(
            "Зелье высшего лечения",
            qty,
            {"bonus_action": 1},
            _skill(
                "Зелье высшего лечения",
                heal_formula="4d4 + 4",
                skill_type=SkillType.MAGICAL,
                tags=["heal", "consumable"],
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1},
            ),
        )

    def heroism_potion(qty: int = 1) -> ConsumableItem:
        return _consumable(
            "Зелье героизма",
            qty,
            {"bonus_action": 1},
            _skill(
                "Зелье героизма",
                skill_type=SkillType.MAGICAL,
                tags=["buff", "consumable"],
                applied_effect=_eff("Героизм (врем. HP)", EffectType.SHIELD, 12, 3),
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1},
            ),
        )

    # --- 1. Воин — Мастер боя ---
    fighter = Actor(
        name="Воин — Мастер боя",
        hp=49,
        max_hp=49,
        ac=10,
        save_bonus=5,
        attack_bonus=7,
        armor_soak=0,
        resources={"action": 1, "bonus_action": 1, "superiority_dice": 4, "second_wind": 1},
        max_resources={"action": 1, "bonus_action": 1, "superiority_dice": 4, "second_wind": 1},
        resource_regen={"action": 1, "bonus_action": 1},
        equipment=[
            _equip("Латы", "armor", stat_modifiers={"ac": 8}),
            _equip("Стальной щит", "accessory", stat_modifiers={"ac": 2}),
            _equip(
                "Длинный меч +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d8 + 10",
            ),
            _equip(
                "Кольцо тактика",
                "accessory",
                stat_modifiers={"save_bonus": 1},
                granted_skill=_skill(
                    "Всплеск действий: Выпад",
                    damage=14,
                    damage_formula="1d8 + 5",
                    cooldown=3,
                    tags=["attack", "artifact"],
                    resolution_type="d20_over",
                    resource_costs={"bonus_action": 1},
                ),
            ),
        ],
        inventory=[healing_potion(2), heroism_potion(1)],
        skills=[
            _skill(
                "Серия ударов длинным мечом",
                damage=19,
                damage_formula="2d8 + 8",
                tags=["attack", "weapon"],
                resolution_type="d20_over",
                resource_costs={"action": 1},
            ),
            _skill(
                "Опрокидывающая атака",
                damage=23,
                damage_formula="3d8 + 10",
                cooldown=1,
                tags=["attack"],
                applied_effect=_eff("Сбит с ног", EffectType.STUN, 0, 1),
                resolution_type="d20_over",
                resource_costs={"action": 1, "superiority_dice": 1},
            ),
            _skill(
                "Точный пробивающий выпад",
                damage=20,
                damage_formula="2d8 + 1d8 + 8",
                cooldown=1,
                tags=["attack"],
                applied_effect=_eff("Пробитая стойка", EffectType.DEBUFF_DEFENSE, 3, 2),
                resolution_type="d20_over",
                resource_costs={"action": 1, "superiority_dice": 1},
            ),
            _skill(
                "Второе дыхание",
                heal_formula="1d10 + 5",
                tags=["heal"],
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1, "second_wind": 1},
            ),
        ],
    )

    # --- 2. Варвар — Берсерк ---
    barbarian = Actor(
        name="Варвар — Берсерк",
        hp=58,
        max_hp=58,
        ac=14,
        save_bonus=4,
        attack_bonus=7,
        armor_soak=1,
        resources={"action": 1, "bonus_action": 1, "rage": 3},
        max_resources={"action": 1, "bonus_action": 1, "rage": 3},
        resource_regen={"action": 1, "bonus_action": 1},
        equipment=[
            _equip(
                "Двуручная секира +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d12 + 10",
            ),
            _equip("Пояс холмового великана", "armor", stat_modifiers={"ac": 2, "max_hp": 8, "armor_soak": 2}),
            _equip("Амулет первобытной ярости", "accessory", stat_modifiers={"save_bonus": 1}),
        ],
        inventory=[
            greater_healing_potion(1),
            _consumable(
                "Эликсир каменной кожи",
                1,
                {"bonus_action": 1},
                _skill(
                    "Эликсир каменной кожи",
                    skill_type=SkillType.MAGICAL,
                    tags=["defense", "consumable"],
                    applied_effect=_eff("Каменная кожа", EffectType.SHIELD, 15, 2),
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"bonus_action": 1},
                ),
            ),
        ],
        skills=[
            _skill(
                "Безрассудная атака секирой",
                damage=23,
                damage_formula="2d12 + 8",
                tags=["attack", "weapon"],
                resolution_type="d20_over",
                resource_costs={"action": 1},
            ),
            _skill(
                "Ярость берсерка",
                cooldown=3,
                tags=["buff"],
                applied_effect=_eff("Ярость (+4 урон)", EffectType.BUFF_ATTACK, 4, 3),
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1, "rage": 1},
            ),
            _skill(
                "Сокрушительный удар ярости",
                damage=26,
                damage_formula="2d12 + 12",
                cooldown=2,
                tags=["attack"],
                applied_effect=_eff("Расколотый доспех", EffectType.DEBUFF_DEFENSE, 3, 2),
                resolution_type="d20_over",
                resource_costs={"action": 1, "rage": 1},
            ),
            _skill(
                "Устрашающий рёв",
                cooldown=2,
                tags=["defense"],
                applied_effect=_eff("Прилив адреналина", EffectType.SHIELD, 10, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1},
            ),
        ],
    )

    # --- 3. Паладин — Клятва Мести ---
    paladin = Actor(
        name="Паладин — Клятва Мести",
        hp=46,
        max_hp=46,
        ac=10,
        save_bonus=6,
        attack_bonus=7,
        armor_soak=0,
        resources={
            "action": 1,
            "bonus_action": 1,
            "slot_1": 4,
            "slot_2": 2,
            "channel_divinity": 1,
        },
        max_resources={
            "action": 1,
            "bonus_action": 1,
            "slot_1": 4,
            "slot_2": 2,
            "channel_divinity": 1,
        },
        resource_regen={"action": 1, "bonus_action": 1},
        equipment=[
            _equip("Священные латы", "armor", stat_modifiers={"ac": 8}),
            _equip("Щит Клятвы", "accessory", stat_modifiers={"ac": 2, "save_bonus": 1}),
            _equip(
                "Боевой молот +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d8 + 9",
            ),
        ],
        inventory=[
            healing_potion(2),
            _consumable(
                "Фляга святой воды",
                2,
                {"bonus_action": 1},
                _skill(
                    "Фляга святой воды",
                    damage=7,
                    damage_formula="2d6",
                    skill_type=SkillType.MAGICAL,
                    tags=["consumable"],
                    resolution_type="saving_throw",
                    dc=14,
                    half_on_save=True,
                    resource_costs={"bonus_action": 1},
                ),
            ),
        ],
        skills=[
            _skill(
                "Удар священным молотом",
                damage=18,
                damage_formula="2d8 + 8",
                tags=["attack", "weapon"],
                resolution_type="d20_over",
                resource_costs={"action": 1},
            ),
            _skill(
                "Божественная кара (1-й круг)",
                damage=26,
                damage_formula="4d8 + 8",
                skill_type=SkillType.MAGICAL,
                tags=["attack", "spell"],
                resolution_type="d20_over",
                resource_costs={"action": 1, "slot_1": 1},
            ),
            _skill(
                "Кара возмездия (2-й круг)",
                damage=31,
                damage_formula="5d8 + 8",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["attack", "spell"],
                applied_effect=_eff("Ошеломлён карой", EffectType.STUN, 0, 1),
                resolution_type="d20_over",
                resource_costs={"action": 1, "slot_2": 1},
            ),
            _skill(
                "Обет вражды",
                cooldown=3,
                skill_type=SkillType.MAGICAL,
                tags=["buff"],
                applied_effect=_eff("Клятва Мести", EffectType.BUFF_ATTACK, 5, 3),
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1, "channel_divinity": 1},
            ),
            _skill(
                "Наложение рук",
                heal_formula="3d8 + 5",
                cooldown=3,
                skill_type=SkillType.MAGICAL,
                tags=["heal"],
                target_self=True,
                resolution_type="auto",
                resource_costs={"action": 1, "slot_1": 1},
            ),
        ],
    )

    # --- 4. Плут — Ассасин ---
    rogue = Actor(
        name="Плут — Ассасин",
        hp=38,
        max_hp=38,
        ac=14,
        save_bonus=5,
        attack_bonus=7,
        armor_soak=0,
        resources={"action": 1, "bonus_action": 1},
        max_resources={"action": 1, "bonus_action": 1},
        resource_regen={"action": 1, "bonus_action": 1},
        equipment=[
            _equip("Клепаная кожа +1", "armor", stat_modifiers={"ac": 3}),
            _equip(
                "Искусная рапира +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="1d8 + 3d6 + 4",
            ),
            _equip(
                "Плащ теней",
                "accessory",
                stat_modifiers={"save_bonus": 2},
                granted_skill=_skill(
                    "Теневой укол",
                    damage=11,
                    damage_formula="1d6 + 2d4 + 3",
                    cooldown=2,
                    tags=["attack", "agile", "artifact"],
                    resolution_type="d20_over",
                    resource_costs={"bonus_action": 1},
                ),
            ),
        ],
        inventory=[
            _consumable(
                "Яд виверны",
                1,
                {"bonus_action": 1},
                _skill(
                    "Яд виверны",
                    damage=10,
                    damage_formula="3d6",
                    skill_type=SkillType.PHYSICAL,
                    tags=["consumable"],
                    applied_effect=_eff("Нейротоксин виверны", EffectType.DOT, 7, 3),
                    resolution_type="saving_throw",
                    dc=15,
                    half_on_save=True,
                    resource_costs={"bonus_action": 1},
                ),
            ),
            _consumable(
                "Флакон яда",
                2,
                {"bonus_action": 1},
                _skill(
                    "Флакон яда",
                    damage=2,
                    damage_formula="1d4",
                    skill_type=SkillType.PHYSICAL,
                    tags=["consumable"],
                    applied_effect=_eff("Токсин ассасина", EffectType.DOT, 5, 3),
                    resolution_type="saving_throw",
                    dc=13,
                    half_on_save=True,
                    resource_costs={"bonus_action": 1},
                ),
            ),
            healing_potion(1),
        ],
        skills=[
            _skill(
                "Рапира и Скрытая атака",
                damage=19,
                damage_formula="1d8 + 3d6 + 4",
                tags=["attack", "weapon", "agile"],
                resolution_type="d20_over",
                resource_costs={"action": 1},
            ),
            _skill(
                "Коварный выпад по сухожилиям",
                damage=15,
                damage_formula="1d8 + 2d6 + 4",
                cooldown=2,
                tags=["attack"],
                applied_effect=_eff("Раскрытая защита", EffectType.DEBUFF_DEFENSE, 3, 2),
                resolution_type="d20_over",
                resource_costs={"action": 1},
            ),
            _skill(
                "Хитрое действие (Уход)",
                cooldown=1,
                tags=["defense"],
                applied_effect=_eff("Невероятное уклонение", EffectType.SHIELD, 10, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1},
            ),
            _skill(
                "Меткий бросок кинжала",
                damage=17,
                damage_formula="1d4 + 3d6 + 4",
                cooldown=1,
                tags=["attack", "agile"],
                resolution_type="d20_over",
                resource_costs={"action": 1},
            ),
        ],
    )

    # --- 5. Монах — Открытая Ладонь ---
    monk = Actor(
        name="Монах — Открытая Ладонь",
        hp=40,
        max_hp=40,
        ac=16,
        save_bonus=5,
        attack_bonus=7,
        armor_soak=0,
        resources={"action": 1, "bonus_action": 1, "ki": 5},
        max_resources={"action": 1, "bonus_action": 1, "ki": 5},
        resource_regen={"action": 1, "bonus_action": 1},
        equipment=[
            _equip("Наручи защиты", "armor", stat_modifiers={"ac": 2}),
            _equip(
                "Боевой посох +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d8 + 8",
            ),
            _equip("Чётки фокусировки ци", "accessory", stat_modifiers={"ki": 1, "save_bonus": 1}),
        ],
        inventory=[
            _consumable(
                "Эликсир ци",
                2,
                {"bonus_action": 1},
                _skill(
                    "Эликсир ци",
                    heal_formula="1d8 + 4",
                    skill_type=SkillType.MAGICAL,
                    tags=["heal", "buff", "consumable"],
                    applied_effect=_eff("Поток ци", EffectType.BUFF_ATTACK, 4, 2),
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"bonus_action": 1},
                ),
            ),
            healing_potion(2),
        ],
        skills=[
            _skill(
                "Серия ударов посохом",
                damage=17,
                damage_formula="2d8 + 7",
                tags=["attack", "weapon", "agile"],
                resolution_type="d20_over",
                resource_costs={"action": 1},
            ),
            _skill(
                "Шквал ударов (Открытая ладонь)",
                damage=15,
                damage_formula="2d6 + 8",
                tags=["attack", "agile"],
                resolution_type="d20_over",
                resource_costs={"bonus_action": 1, "ki": 1},
            ),
            _skill(
                "Ошеломляющий удар",
                damage=17,
                damage_formula="2d8 + 8",
                cooldown=1,
                tags=["attack"],
                applied_effect=_eff("Ошеломление ци", EffectType.STUN, 0, 1),
                resolution_type="d20_over",
                resource_costs={"action": 1, "ki": 1},
            ),
            _skill(
                "Терпеливая оборона",
                cooldown=1,
                tags=["defense"],
                applied_effect=_eff("Стойка уклонения", EffectType.SHIELD, 12, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1, "ki": 1},
            ),
            _skill(
                "Целостность тела",
                heal_formula="2d8 + 6",
                cooldown=3,
                tags=["heal"],
                target_self=True,
                resolution_type="auto",
                resource_costs={"action": 1, "ki": 2},
            ),
        ],
    )

    # --- 6. Волшебник — Воплощение ---
    wizard = Actor(
        name="Волшебник — Воплощение",
        hp=34,
        max_hp=34,
        ac=12,
        save_bonus=4,
        attack_bonus=7,
        armor_soak=0,
        resources={"action": 1, "bonus_action": 1, "slot_1": 4, "slot_2": 3, "slot_3": 2},
        max_resources={"action": 1, "bonus_action": 1, "slot_1": 4, "slot_2": 3, "slot_3": 2},
        resource_regen={"action": 1, "bonus_action": 1},
        equipment=[
            _equip("Мантия Доспеха мага", "armor", stat_modifiers={"ac": 3}),
            _equip("Магический фокус +1", "weapon", stat_modifiers={"attack_bonus": 1}),
            _equip(
                "Жезл волшебных стрел",
                "accessory",
                stat_modifiers={"save_bonus": 1},
                granted_skill=_skill(
                    "Залп жезла стрел",
                    damage=10,
                    damage_formula="3d4 + 3",
                    cooldown=2,
                    skill_type=SkillType.MAGICAL,
                    tags=["spell", "artifact"],
                    resolution_type="auto",
                    resource_costs={"action": 1},
                ),
            ),
        ],
        inventory=[
            _consumable(
                "Свиток спешки",
                1,
                {"action": 1},
                _skill(
                    "Свиток спешки",
                    skill_type=SkillType.MAGICAL,
                    tags=["spell", "buff", "consumable"],
                    applied_effect=_eff("Спешка", EffectType.BUFF_ATTACK, 6, 3),
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"action": 1},
                ),
            ),
            _consumable(
                "Свиток конуса холода",
                1,
                {"action": 1},
                _skill(
                    "Свиток конуса холода",
                    damage=27,
                    damage_formula="6d8",
                    skill_type=SkillType.MAGICAL,
                    tags=["spell", "consumable"],
                    resolution_type="saving_throw",
                    dc=15,
                    half_on_save=True,
                    resource_costs={"action": 1},
                ),
            ),
            healing_potion(1),
        ],
        skills=[
            _skill(
                "Огненный снаряд",
                damage=11,
                damage_formula="2d10",
                skill_type=SkillType.MAGICAL,
                tags=["cantrip", "spell", "attack"],
                resolution_type="d20_over",
                resource_costs={"action": 1},
            ),
            _skill(
                "Волшебная стрела",
                damage=10,
                damage_formula="3d4 + 3",
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                resolution_type="auto",
                resource_costs={"action": 1, "slot_1": 1},
            ),
            _skill(
                "Опаляющий луч",
                damage=21,
                damage_formula="6d6",
                skill_type=SkillType.MAGICAL,
                tags=["spell", "attack"],
                resolution_type="d20_over",
                resource_costs={"action": 1, "slot_2": 1},
            ),
            _skill(
                "Огненный шар",
                damage=28,
                damage_formula="8d6",
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                resolution_type="saving_throw",
                dc=15,
                half_on_save=True,
                resource_costs={"action": 1, "slot_3": 1},
            ),
            _skill(
                "Щит",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["spell", "defense"],
                applied_effect=_eff("Магический Щит", EffectType.SHIELD, 14, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1, "slot_1": 1},
            ),
        ],
    )

    # --- 7. Жрец — Домен Света ---
    cleric = Actor(
        name="Жрец — Домен Света",
        hp=40,
        max_hp=40,
        ac=12,
        save_bonus=5,
        attack_bonus=7,
        armor_soak=0,
        resources={
            "action": 1,
            "bonus_action": 1,
            "slot_1": 4,
            "slot_2": 3,
            "slot_3": 2,
            "channel_divinity": 1,
        },
        max_resources={
            "action": 1,
            "bonus_action": 1,
            "slot_1": 4,
            "slot_2": 3,
            "slot_3": 2,
            "channel_divinity": 1,
        },
        resource_regen={"action": 1, "bonus_action": 1},
        equipment=[
            _equip("Кираса рассвета", "armor", stat_modifiers={"ac": 6}),
            _equip("Щит солнца", "accessory", stat_modifiers={"ac": 2}),
            _equip("Священный символ сияния", "weapon", stat_modifiers={"attack_bonus": 1, "save_bonus": 1}),
        ],
        inventory=[
            _consumable(
                "Свиток массового лечения",
                1,
                {"action": 1},
                _skill(
                    "Свиток массового лечения",
                    heal_formula="3d8 + 5",
                    skill_type=SkillType.MAGICAL,
                    tags=["heal", "spell", "consumable"],
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"action": 1},
                ),
            ),
            heroism_potion(1),
            healing_potion(1),
        ],
        skills=[
            _skill(
                "Священное пламя",
                damage=9,
                damage_formula="2d8",
                skill_type=SkillType.MAGICAL,
                tags=["cantrip", "spell"],
                resolution_type="saving_throw",
                dc=15,
                half_on_save=False,
                resource_costs={"action": 1},
            ),
            _skill(
                "Направляющий снаряд",
                damage=14,
                damage_formula="4d6",
                skill_type=SkillType.MAGICAL,
                tags=["spell", "attack"],
                applied_effect=_eff("Сияющая метка", EffectType.DEBUFF_DEFENSE, 3, 2),
                resolution_type="d20_over",
                resource_costs={"action": 1, "slot_1": 1},
            ),
            _skill(
                "Духовное оружие",
                damage=13,
                damage_formula="2d8 + 4",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["spell", "attack"],
                resolution_type="d20_over",
                resource_costs={"bonus_action": 1, "slot_2": 1},
            ),
            _skill(
                "Огненный шар Света",
                damage=28,
                damage_formula="8d6",
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                resolution_type="saving_throw",
                dc=15,
                half_on_save=True,
                resource_costs={"action": 1, "slot_3": 1},
            ),
            _skill(
                "Лечащее слово",
                heal_formula="2d4 + 4",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["heal", "spell"],
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1, "slot_1": 1},
            ),
            _skill(
                "Сияние рассвета",
                damage=16,
                damage_formula="2d10 + 5",
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                resolution_type="saving_throw",
                dc=15,
                half_on_save=True,
                resource_costs={"action": 1, "channel_divinity": 1},
            ),
        ],
    )

    # --- 8. Чернокнижник — Договор Клинка ---
    warlock = Actor(
        name="Чернокнижник — Договор Клинка",
        hp=40,
        max_hp=40,
        ac=13,
        save_bonus=5,
        attack_bonus=7,
        armor_soak=0,
        resources={"action": 1, "bonus_action": 1, "slot_3": 2, "hex_curse": 1},
        max_resources={"action": 1, "bonus_action": 1, "slot_3": 2, "hex_curse": 1},
        resource_regen={"action": 1, "bonus_action": 1},
        equipment=[
            _equip("Доспех Агатиса", "armor", stat_modifiers={"ac": 3, "max_hp": 6}),
            _equip(
                "Пактовый клинок +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d8 + 10",
            ),
            _equip(
                "Талисман Безликого",
                "accessory",
                stat_modifiers={"save_bonus": 1},
                granted_skill=_skill(
                    "Импульс Бездны",
                    damage=11,
                    damage_formula="2d6 + 4",
                    cooldown=2,
                    skill_type=SkillType.MAGICAL,
                    tags=["spell", "artifact"],
                    resolution_type="saving_throw",
                    dc=15,
                    half_on_save=True,
                    resource_costs={"bonus_action": 1},
                ),
            ),
        ],
        inventory=[
            _consumable(
                "Зелье теневого покрова",
                1,
                {"bonus_action": 1},
                _skill(
                    "Зелье теневого покрова",
                    skill_type=SkillType.MAGICAL,
                    tags=["defense", "consumable"],
                    applied_effect=_eff("Теневой покров", EffectType.SHIELD, 15, 2),
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"bonus_action": 1},
                ),
            ),
            healing_potion(2),
        ],
        skills=[
            _skill(
                "Удар пактовым клинком",
                damage=19,
                damage_formula="2d8 + 8",
                tags=["attack", "weapon"],
                resolution_type="d20_over",
                resource_costs={"action": 1},
            ),
            _skill(
                "Мистический заряд",
                damage=19,
                damage_formula="2d10 + 8",
                skill_type=SkillType.MAGICAL,
                tags=["cantrip", "spell", "attack"],
                resolution_type="d20_over",
                resource_costs={"action": 1},
            ),
            _skill(
                "Проклятие Ведьмовского клинка",
                cooldown=3,
                skill_type=SkillType.MAGICAL,
                tags=["buff"],
                applied_effect=_eff("Проклятие Договора", EffectType.BUFF_ATTACK, 5, 3),
                target_self=True,
                resolution_type="auto",
                resource_costs={"bonus_action": 1, "hex_curse": 1},
            ),
            _skill(
                "Голод Хадара",
                damage=14,
                damage_formula="4d6",
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                applied_effect=_eff("Холод Бездны", EffectType.DOT, 6, 3),
                resolution_type="saving_throw",
                dc=15,
                half_on_save=True,
                resource_costs={"action": 1, "slot_3": 1},
            ),
            _skill(
                "Адское возмездие",
                damage=22,
                damage_formula="4d10",
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                resolution_type="saving_throw",
                dc=15,
                half_on_save=True,
                resource_costs={"action": 1, "slot_3": 1},
            ),
        ],
    )

    archetypes = [fighter, barbarian, paladin, rogue, monk, wizard, cleric, warlock]
    return RulesPreset(
        name="D&D 5e — Компендиум 8 архетипов (5-й уровень)",
        combat_config=cfg,
        player=archetypes[0].model_copy(deep=True),
        enemy=archetypes[5].model_copy(deep=True),
        skills=[],
        enemies_pool=[a.model_copy(deep=True) for a in archetypes],
        archetypes=archetypes,
    )


# =========================================================================
# 2. Pathfinder 2e Remaster — Компендиум 8 архетипов (3 ОД + MAP)
# =========================================================================

def build_pf2e_compendium() -> RulesPreset:
    """Формирует компендиум Pathfinder 2e Remaster (8 архетипов, enable_map=True, 3 AP)."""
    cfg = CombatConfig(
        max_turns=40,
        mp_regen=0,
        is_stochastic=True,
        max_actions_per_turn=3,
        enable_map=True,
    )

    def elixir_of_life(qty: int = 2) -> ConsumableItem:
        return _consumable(
            "Малый эликсир жизни",
            qty,
            {"action_points": 1},
            _skill(
                "Малый эликсир жизни",
                heal_formula="3d6 + 6",
                skill_type=SkillType.MAGICAL,
                tags=["heal", "consumable"],
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 1},
            ),
        )

    def demoralize_skill() -> Skill:
        return _skill(
            "Деморализация (1 AP)",
            cooldown=2,
            skill_type=SkillType.MAGICAL,
            tags=["debuff"],
            applied_effect=_eff("Испуг (Frightened)", EffectType.DEBUFF_DEFENSE, 3, 2),
            resolution_type="saving_throw",
            dc=18,
            half_on_save=False,
            resource_costs={"action_points": 1},
        )

    # --- 1. Воин — Двуручный меч ---
    pf_fighter = Actor(
        name="Воин — Двуручный меч",
        hp=82,
        max_hp=82,
        ac=14,
        save_bonus=10,
        attack_bonus=13,
        armor_soak=0,
        resources={"action_points": 3},
        max_resources={"action_points": 3},
        resource_regen={"action_points": 3},
        equipment=[
            _equip("Полулаты +1", "armor", stat_modifiers={"ac": 5, "armor_soak": 2}),
            _equip(
                "Рунический двуручный меч +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d12 + 5",
            ),
            _equip("Пояс богатыря", "accessory", stat_modifiers={"max_hp": 6}),
        ],
        inventory=[
            elixir_of_life(2),
            _consumable(
                "Мутаген Джаггернаута",
                1,
                {"action_points": 1},
                _skill(
                    "Мутаген Джаггернаута",
                    skill_type=SkillType.MAGICAL,
                    tags=["defense", "consumable"],
                    applied_effect=_eff("Броня Джаггернаута", EffectType.SHIELD, 16, 2),
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"action_points": 1},
                ),
            ),
        ],
        skills=[
            _skill(
                "Удар двуручником (1 AP)",
                damage=18,
                damage_formula="2d12 + 4",
                tags=["attack", "weapon"],
                resolution_type="d20_over",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Мощный замах (2 AP)",
                damage=25,
                damage_formula="3d12 + 5",
                cooldown=1,
                tags=["attack"],
                resolution_type="d20_over",
                resource_costs={"action_points": 2},
            ),
            _skill(
                "Сбивающий удар (2 AP)",
                damage=16,
                damage_formula="2d10 + 5",
                cooldown=2,
                tags=["attack"],
                applied_effect=_eff("Сбит с ног", EffectType.STUN, 0, 1),
                resolution_type="d20_over",
                resource_costs={"action_points": 2},
            ),
            demoralize_skill(),
            _skill(
                "Боевая стойка парирования (1 AP)",
                cooldown=1,
                tags=["defense"],
                applied_effect=_eff("Парирование мечом", EffectType.SHIELD, 10, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 1},
            ),
        ],
    )

    # --- 2. Сорвиголова (Agile) ---
    swashbuckler = Actor(
        name="Сорвиголова (Agile)",
        hp=70,
        max_hp=70,
        ac=15,
        save_bonus=11,
        attack_bonus=12,
        armor_soak=0,
        resources={"action_points": 3},
        max_resources={"action_points": 3},
        resource_regen={"action_points": 3},
        equipment=[
            _equip("Доспех дуэлянта +1", "armor", stat_modifiers={"ac": 4, "armor_soak": 1}),
            _equip(
                "Рунная рапира +1 (Agile)",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d6 + 4",
            ),
            _equip(
                "Плащ бравады",
                "accessory",
                stat_modifiers={"save_bonus": 1},
                granted_skill=_skill(
                    "Финт бравады (1 AP)",
                    damage=10,
                    damage_formula="2d6 + 3",
                    cooldown=2,
                    tags=["attack", "agile", "artifact"],
                    applied_effect=_eff("Потеря равновесия", EffectType.DEBUFF_DEFENSE, 3, 2),
                    resolution_type="d20_over",
                    resource_costs={"action_points": 1},
                ),
            ),
        ],
        inventory=[
            elixir_of_life(2),
            _consumable(
                "Мутаген Ртути",
                1,
                {"action_points": 1},
                _skill(
                    "Мутаген Ртути",
                    skill_type=SkillType.MAGICAL,
                    tags=["buff", "consumable"],
                    applied_effect=_eff("Скорость ртути", EffectType.BUFF_ATTACK, 4, 3),
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"action_points": 1},
                ),
            ),
        ],
        skills=[
            _skill(
                "Удар рапирой (1 AP, Agile)",
                damage=11,
                damage_formula="2d6 + 4",
                tags=["attack", "weapon", "agile"],
                resolution_type="d20_over",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Уверенный финишер (1 AP, Agile)",
                damage=16,
                damage_formula="3d6 + 5",
                cooldown=1,
                tags=["attack", "agile"],
                resolution_type="d20_over",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Кровопускающий выпад (2 AP)",
                damage=15,
                damage_formula="2d8 + 5",
                cooldown=2,
                tags=["attack"],
                applied_effect=_eff("Глубокое кровотечение", EffectType.DOT, 5, 3),
                resolution_type="d20_over",
                resource_costs={"action_points": 2},
            ),
            _skill(
                "Поднять бакллер (1 AP)",
                cooldown=1,
                tags=["defense"],
                applied_effect=_eff("Дуэльный блок", EffectType.SHIELD, 11, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 1},
            ),
            demoralize_skill(),
        ],
    )

    # --- 3. Чемпион — Защитник со щитом ---
    champion = Actor(
        name="Чемпион — Защитник со щитом",
        hp=86,
        max_hp=86,
        ac=14,
        save_bonus=11,
        attack_bonus=11,
        armor_soak=0,
        resources={"action_points": 3, "mp": 20},
        max_resources={"action_points": 3, "mp": 20},
        resource_regen={"action_points": 3, "mp": 4},
        equipment=[
            _equip("Рунические латы +1", "armor", stat_modifiers={"ac": 6, "armor_soak": 3}),
            _equip("Прочный стальной щит", "accessory", stat_modifiers={"ac": 1, "armor_soak": 1}),
            _equip(
                "Освящённый меч +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d8 + 4",
            ),
            _equip(
                "Реликвия Милосердия",
                "accessory",
                stat_modifiers={"save_bonus": 1},
                granted_skill=_skill(
                    "Возложение рук (1 AP)",
                    heal_formula="2d6 + 8",
                    cooldown=2,
                    skill_type=SkillType.MAGICAL,
                    tags=["heal", "spell", "artifact"],
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"action_points": 1, "mp": 6},
                ),
            ),
        ],
        inventory=[
            elixir_of_life(2),
            _consumable(
                "Масло освящения щита",
                1,
                {"action_points": 1},
                _skill(
                    "Масло освящения щита",
                    skill_type=SkillType.MAGICAL,
                    tags=["defense", "consumable"],
                    applied_effect=_eff("Освящённый бастион", EffectType.SHIELD, 18, 2),
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"action_points": 1},
                ),
            ),
        ],
        skills=[
            _skill(
                "Удар (1 AP)",
                damage=13,
                damage_formula="2d8 + 4",
                tags=["attack", "weapon"],
                resolution_type="d20_over",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Мощный замах (2 AP)",
                damage=18,
                damage_formula="3d8 + 4",
                cooldown=1,
                tags=["attack"],
                resolution_type="d20_over",
                resource_costs={"action_points": 2},
            ),
            _skill(
                "Поднять щит (1 AP)",
                cooldown=1,
                tags=["defense"],
                applied_effect=_eff("Блок башенным щитом", EffectType.SHIELD, 14, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 1},
            ),
            demoralize_skill(),
            _skill(
                "Исцеление (2 AP)",
                heal_formula="2d8 + 10",
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["heal", "spell"],
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 2, "mp": 8},
            ),
        ],
    )

    # --- 4. Алхимик — Бомбардир ---
    alchemist = Actor(
        name="Алхимик — Бомбардир",
        hp=68,
        max_hp=68,
        ac=13,
        save_bonus=10,
        attack_bonus=11,
        armor_soak=0,
        resources={"action_points": 3, "reagents": 6},
        max_resources={"action_points": 3, "reagents": 6},
        resource_regen={"action_points": 3},
        equipment=[
            _equip("Защитный фартук алхимика +1", "armor", stat_modifiers={"ac": 4, "armor_soak": 1}),
            _equip(
                "Ручной арбалет +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d6 + 3",
            ),
            _equip("Перевязь реагентов", "accessory", stat_modifiers={"reagents": 2}),
        ],
        inventory=[
            _consumable(
                "Алхимический огонь",
                2,
                {"action_points": 1},
                _skill(
                    "Алхимический огонь",
                    damage=12,
                    damage_formula="2d8 + 3",
                    skill_type=SkillType.MAGICAL,
                    tags=["attack", "agile", "consumable"],
                    applied_effect=_eff("Алхимическое пламя", EffectType.DOT, 5, 2),
                    resolution_type="d20_over",
                    resource_costs={"action_points": 1},
                ),
            ),
            _consumable(
                "Кислотная колба",
                2,
                {"action_points": 1},
                _skill(
                    "Кислотная колба",
                    damage=10,
                    damage_formula="2d6 + 3",
                    skill_type=SkillType.MAGICAL,
                    tags=["attack", "agile", "consumable"],
                    applied_effect=_eff("Разъедание брони", EffectType.DEBUFF_DEFENSE, 3, 2),
                    resolution_type="d20_over",
                    resource_costs={"action_points": 1},
                ),
            ),
            elixir_of_life(2),
        ],
        skills=[
            _skill(
                "Выстрел арбалетом (1 AP)",
                damage=10,
                damage_formula="2d6 + 3",
                tags=["attack", "weapon", "agile"],
                resolution_type="d20_over",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Быстрая бомба (1 AP, Agile)",
                damage=11,
                damage_formula="2d6 + 4",
                skill_type=SkillType.MAGICAL,
                tags=["attack", "agile"],
                applied_effect=_eff("Кислотный брызг", EffectType.DOT, 4, 2),
                resolution_type="d20_over",
                resource_costs={"action_points": 1, "reagents": 1},
            ),
            _skill(
                "Усиленная напалмовая бомба (2 AP)",
                damage=18,
                damage_formula="4d6 + 4",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                applied_effect=_eff("Напалмовый ожог", EffectType.DOT, 5, 2),
                resolution_type="saving_throw",
                dc=19,
                half_on_save=True,
                resource_costs={"action_points": 2, "reagents": 1},
            ),
            _skill(
                "Дымовая завеса (1 AP)",
                cooldown=2,
                tags=["defense"],
                applied_effect=_eff("Алхимический дым", EffectType.SHIELD, 11, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Синтез эликсира (2 AP)",
                heal_formula="2d8 + 8",
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["heal"],
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 2, "reagents": 1},
            ),
        ],
    )

    # --- 5. Волшебник — Разрушение ---
    pf_wizard = Actor(
        name="Волшебник — Разрушение",
        hp=58,
        max_hp=58,
        ac=13,
        save_bonus=10,
        attack_bonus=11,
        armor_soak=0,
        resources={"action_points": 3, "mp": 50},
        max_resources={"action_points": 3, "mp": 50},
        resource_regen={"action_points": 3, "mp": 6},
        equipment=[
            _equip("Мантия чародея +1", "armor", stat_modifiers={"ac": 3}),
            _equip(
                "Посох разрушения +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="1d8 + 3",
            ),
            _equip(
                "Кольцо чародейского фокуса",
                "accessory",
                stat_modifiers={"mp": 10},
                granted_skill=_skill(
                    "Силовой болт (1 AP)",
                    damage=9,
                    damage_formula="2d4 + 4",
                    cooldown=1,
                    skill_type=SkillType.MAGICAL,
                    tags=["spell", "artifact"],
                    resolution_type="auto",
                    resource_costs={"action_points": 1, "mp": 4},
                ),
            ),
        ],
        inventory=[
            _consumable(
                "Свиток огненного шара",
                1,
                {"action_points": 2},
                _skill(
                    "Свиток огненного шара",
                    damage=21,
                    damage_formula="6d6",
                    skill_type=SkillType.MAGICAL,
                    tags=["spell", "consumable"],
                    resolution_type="saving_throw",
                    dc=19,
                    half_on_save=True,
                    resource_costs={"action_points": 2},
                ),
            ),
            _consumable(
                "Свиток ускорения",
                1,
                {"action_points": 2},
                _skill(
                    "Свиток ускорения",
                    skill_type=SkillType.MAGICAL,
                    tags=["spell", "buff", "consumable"],
                    applied_effect=_eff("Ускорение чар", EffectType.BUFF_ATTACK, 5, 3),
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"action_points": 2},
                ),
            ),
            elixir_of_life(1),
        ],
        skills=[
            _skill(
                "Электрическая дуга (2 AP)",
                damage=12,
                damage_formula="3d4 + 4",
                skill_type=SkillType.MAGICAL,
                tags=["cantrip", "spell"],
                resolution_type="saving_throw",
                dc=19,
                half_on_save=True,
                resource_costs={"action_points": 2},
            ),
            _skill(
                "Огненный шар (2 AP)",
                damage=21,
                damage_formula="6d6",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                resolution_type="saving_throw",
                dc=20,
                half_on_save=True,
                resource_costs={"action_points": 2, "mp": 12},
            ),
            _skill(
                "Разряд молнии (2 AP)",
                damage=24,
                damage_formula="4d10 + 2",
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                resolution_type="saving_throw",
                dc=20,
                half_on_save=True,
                resource_costs={"action_points": 2, "mp": 14},
            ),
            _skill(
                "Щит заговора (1 AP)",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["cantrip", "defense"],
                applied_effect=_eff("Силовой щит", EffectType.SHIELD, 11, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Катаклизм разлома (3 AP)",
                damage=28,
                damage_formula="5d8 + 6",
                cooldown=3,
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                applied_effect=_eff("Оглушение ударной волной", EffectType.STUN, 0, 1),
                resolution_type="saving_throw",
                dc=20,
                half_on_save=True,
                resource_costs={"action_points": 3, "mp": 18},
            ),
        ],
    )

    # --- 6. Военный жрец ---
    warpriest = Actor(
        name="Военный жрец",
        hp=74,
        max_hp=74,
        ac=14,
        save_bonus=11,
        attack_bonus=11,
        armor_soak=0,
        resources={"action_points": 3, "mp": 42},
        max_resources={"action_points": 3, "mp": 42},
        resource_regen={"action_points": 3, "mp": 5},
        equipment=[
            _equip("Руническая кольчуга +1", "armor", stat_modifiers={"ac": 5, "armor_soak": 2}),
            _equip(
                "Боевая булава +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d8 + 4",
            ),
            _equip("Священный щит веры", "accessory", stat_modifiers={"save_bonus": 1}),
        ],
        inventory=[
            _consumable(
                "Свиток исцеления",
                2,
                {"action_points": 2},
                _skill(
                    "Свиток исцеления",
                    heal_formula="3d8 + 10",
                    skill_type=SkillType.MAGICAL,
                    tags=["heal", "spell", "consumable"],
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"action_points": 2},
                ),
            ),
            elixir_of_life(1),
        ],
        skills=[
            _skill(
                "Удар булавой (1 AP)",
                damage=13,
                damage_formula="2d8 + 4",
                tags=["attack", "weapon"],
                resolution_type="d20_over",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Божественное копьё (2 AP)",
                damage=13,
                damage_formula="3d4 + 5",
                skill_type=SkillType.MAGICAL,
                tags=["cantrip", "spell"],
                resolution_type="saving_throw",
                dc=19,
                half_on_save=True,
                resource_costs={"action_points": 2},
            ),
            _skill(
                "Карающее пламя (2 AP)",
                damage=18,
                damage_formula="4d6 + 4",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                applied_effect=_eff("Священный ожог", EffectType.DOT, 4, 2),
                resolution_type="saving_throw",
                dc=19,
                half_on_save=True,
                resource_costs={"action_points": 2, "mp": 10},
            ),
            _skill(
                "Поднять щит (1 AP)",
                cooldown=1,
                tags=["defense"],
                applied_effect=_eff("Щит веры", EffectType.SHIELD, 12, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Исцеление (2 AP)",
                heal_formula="3d8 + 12",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["heal", "spell"],
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 2, "mp": 8},
            ),
        ],
    )

    # --- 7. Следопыт — Шквал клинков ---
    ranger = Actor(
        name="Следопыт — Шквал клинков",
        hp=74,
        max_hp=74,
        ac=14,
        save_bonus=11,
        attack_bonus=12,
        armor_soak=0,
        resources={"action_points": 3, "mp": 20},
        max_resources={"action_points": 3, "mp": 20},
        resource_regen={"action_points": 3, "mp": 4},
        equipment=[
            _equip("Доспех разведчика +1", "armor", stat_modifiers={"ac": 4, "armor_soak": 1}),
            _equip(
                "Парные короткие мечи +1 (Agile)",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d6 + 4",
            ),
            _equip("Амулет следопыта", "accessory", stat_modifiers={"save_bonus": 1}),
        ],
        inventory=[
            elixir_of_life(2),
            _consumable(
                "Ядовитая смазка клинков",
                2,
                {"action_points": 1},
                _skill(
                    "Ядовитая смазка клинков",
                    damage=4,
                    damage_formula="1d6",
                    skill_type=SkillType.PHYSICAL,
                    tags=["consumable"],
                    applied_effect=_eff("Лесной токсин", EffectType.DOT, 5, 3),
                    resolution_type="saving_throw",
                    dc=18,
                    half_on_save=True,
                    resource_costs={"action_points": 1},
                ),
            ),
        ],
        skills=[
            _skill(
                "Шквальный удар (1 AP, Agile)",
                damage=11,
                damage_formula="2d6 + 4",
                tags=["attack", "weapon", "agile"],
                resolution_type="d20_over",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Двойной выпад (2 AP, Agile)",
                damage=17,
                damage_formula="3d6 + 6",
                cooldown=1,
                tags=["attack", "agile"],
                resolution_type="d20_over",
                resource_costs={"action_points": 2},
            ),
            _skill(
                "Метка добычи (1 AP)",
                cooldown=3,
                tags=["buff"],
                applied_effect=_eff("Добыча выслежена", EffectType.BUFF_ATTACK, 4, 3),
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Капкан лозы (2 AP)",
                damage=10,
                damage_formula="2d6 + 3",
                cooldown=2,
                tags=["control"],
                applied_effect=_eff("Опутанный", EffectType.STUN, 0, 1),
                resolution_type="saving_throw",
                dc=18,
                half_on_save=False,
                resource_costs={"action_points": 2, "mp": 6},
            ),
            _skill(
                "Уклонение тенью (1 AP)",
                cooldown=1,
                tags=["defense"],
                applied_effect=_eff("Лесной манёвр", EffectType.SHIELD, 10, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 1},
            ),
        ],
    )

    # --- 8. Магус — Spellstrike ---
    magus = Actor(
        name="Магус — Spellstrike",
        hp=72,
        max_hp=72,
        ac=14,
        save_bonus=10,
        attack_bonus=12,
        armor_soak=0,
        resources={"action_points": 3, "mp": 36},
        max_resources={"action_points": 3, "mp": 36},
        resource_regen={"action_points": 3, "mp": 5},
        equipment=[
            _equip("Полулаты чародейского клинка", "armor", stat_modifiers={"ac": 4, "armor_soak": 1}),
            _equip(
                "Рунный палаш +1",
                "weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d8 + 4",
            ),
            _equip(
                "Перстень чародейского каскада",
                "accessory",
                stat_modifiers={"mp": 8},
                granted_skill=_skill(
                    "Чародейский каскад (1 AP)",
                    cooldown=3,
                    skill_type=SkillType.MAGICAL,
                    tags=["buff", "artifact"],
                    applied_effect=_eff("Чародейский каскад", EffectType.BUFF_ATTACK, 4, 3),
                    target_self=True,
                    resolution_type="auto",
                    resource_costs={"action_points": 1},
                ),
            ),
        ],
        inventory=[
            _consumable(
                "Свиток шокирующей хватки",
                2,
                {"action_points": 2},
                _skill(
                    "Свиток шокирующей хватки",
                    damage=22,
                    damage_formula="4d8 + 4",
                    skill_type=SkillType.MAGICAL,
                    tags=["attack", "spell", "consumable"],
                    resolution_type="d20_over",
                    resource_costs={"action_points": 2},
                ),
            ),
            elixir_of_life(2),
        ],
        skills=[
            _skill(
                "Удар палашом (1 AP)",
                damage=13,
                damage_formula="2d8 + 4",
                tags=["attack", "weapon"],
                resolution_type="d20_over",
                resource_costs={"action_points": 1},
            ),
            _skill(
                "Spellstrike: Ледяной клинок (2 AP)",
                damage=24,
                damage_formula="2d8 + 3d6 + 5",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["attack", "spell"],
                resolution_type="d20_over",
                resource_costs={"action_points": 2, "mp": 10},
            ),
            _skill(
                "Spellstrike: Громовой разряд (3 AP)",
                damage=31,
                damage_formula="2d8 + 5d6 + 5",
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["attack", "spell"],
                resolution_type="d20_over",
                resource_costs={"action_points": 3, "mp": 14},
            ),
            _skill(
                "Поднять щит чар (1 AP)",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["defense"],
                applied_effect=_eff("Барьер магуса", EffectType.SHIELD, 12, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"action_points": 1},
            ),
            demoralize_skill(),
        ],
    )

    archetypes = [
        pf_fighter,
        swashbuckler,
        champion,
        alchemist,
        pf_wizard,
        warpriest,
        ranger,
        magus,
    ]
    return RulesPreset(
        name="Pathfinder 2e Remaster — Компендиум 8 архетипов (3 ОД + MAP)",
        combat_config=cfg,
        player=archetypes[0].model_copy(deep=True),
        enemy=archetypes[2].model_copy(deep=True),
        skills=[],
        enemies_pool=[a.model_copy(deep=True) for a in archetypes],
        archetypes=archetypes,
    )


# =========================================================================
# 3. Мрачное фэнтези — 4 архетипа d100_under + 4 архетипа dice_pool (Nd10>=7)
# =========================================================================

def build_d100_pool_compendium() -> RulesPreset:
    """Формирует компендиум тёмного фэнтези: 4 класса d100_under + 4 класса dice_pool."""
    cfg = CombatConfig(
        max_turns=40,
        mp_regen=0,
        is_stochastic=True,
        max_actions_per_turn=1,
        enable_map=False,
    )

    def poultice(qty: int = 2) -> ConsumableItem:
        return _consumable(
            "Целебная припарка",
            qty,
            {},
            _skill(
                "Целебная припарка",
                heal_formula="2d6 + 4",
                skill_type=SkillType.PHYSICAL,
                tags=["heal", "consumable"],
                target_self=True,
                resolution_type="auto",
            ),
        )

    def ancient_blood(qty: int = 1) -> ConsumableItem:
        return _consumable(
            "Кровь древнего",
            qty,
            {},
            _skill(
                "Кровь древнего",
                heal_formula="3d6 + 5",
                skill_type=SkillType.MAGICAL,
                tags=["heal", "consumable"],
                target_self=True,
                resolution_type="auto",
            ),
        )

    def stimpak(qty: int = 2) -> ConsumableItem:
        return _consumable(
            "Стимпак-регенератор",
            qty,
            {},
            _skill(
                "Стимпак-регенератор",
                heal_formula="2d6 + 5",
                skill_type=SkillType.PHYSICAL,
                tags=["heal", "consumable"],
                target_self=True,
                resolution_type="auto",
            ),
        )

    # --- 1. Охотник на ведьм (d100) ---
    witch_hunter = Actor(
        name="Охотник на ведьм (d100)",
        hp=48,
        max_hp=48,
        ac=12,
        save_bonus=4,
        attack_bonus=4,
        armor_soak=1,
        resources={"stamina": 30, "fate_points": 3},
        max_resources={"stamina": 30, "fate_points": 3},
        resource_regen={"stamina": 5, "fate_points": 0},
        equipment=[
            _equip("Кожаная кираса инквизитора", "armor", stat_modifiers={"armor_soak": 3, "ac": 2}),
            _equip("Серебряная рапира", "weapon", weapon_damage_formula="1d10 + 4"),
            _equip("Талисман Судьбы", "accessory", stat_modifiers={"fate_points": 1}),
        ],
        inventory=[
            poultice(2),
            _consumable(
                "Освящённая граната",
                1,
                {},
                _skill(
                    "Освящённая граната",
                    damage=15,
                    damage_formula="3d6 + 4",
                    skill_type=SkillType.MAGICAL,
                    tags=["consumable"],
                    applied_effect=_eff("Освящённое пламя", EffectType.DOT, 4, 2),
                    resolution_type="d100_under",
                    resolution_params={"target_roll": 62},
                ),
            ),
        ],
        skills=[
            _skill(
                "Фехтование рапирой (d100 <= 65%)",
                damage=10,
                damage_formula="1d10 + 4",
                tags=["attack", "weapon"],
                resolution_type="d100_under",
                resolution_params={"target_roll": 65},
                resource_costs={"stamina": 0},
            ),
            _skill(
                "Выстрел из кремнёвого пистоля (d100 <= 58%)",
                damage=14,
                damage_formula="2d8 + 5",
                cooldown=1,
                tags=["attack"],
                applied_effect=_eff("Пробитая кираса", EffectType.DEBUFF_DEFENSE, 2, 2),
                resolution_type="d100_under",
                resolution_params={"target_roll": 58},
                resource_costs={"stamina": 8},
            ),
            _skill(
                "Очко Судьбы: Переброс и усиление",
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["buff"],
                applied_effect=_eff("Дар Судьбы", EffectType.BUFF_ATTACK, 6, 2),
                target_self=True,
                resolution_type="auto",
                resource_costs={"fate_points": 1},
            ),
            _skill(
                "Стойка парирования (d100 <= 70%)",
                cooldown=2,
                tags=["defense"],
                applied_effect=_eff("Стальной отвод", EffectType.SHIELD, 11, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"stamina": 6},
            ),
        ],
    )

    # --- 2. Рыцарь Рейксгвардии (d100) ---
    reiksguard = Actor(
        name="Рыцарь Рейксгвардии (d100)",
        hp=56,
        max_hp=56,
        ac=12,
        save_bonus=4,
        attack_bonus=4,
        armor_soak=2,
        resources={"stamina": 34, "fate_points": 3},
        max_resources={"stamina": 34, "fate_points": 3},
        resource_regen={"stamina": 5, "fate_points": 0},
        equipment=[
            _equip("Полные латы Рейксгвардии", "armor", stat_modifiers={"armor_soak": 4, "ac": 4}),
            _equip("Рунный бастард", "weapon", weapon_damage_formula="2d8 + 5"),
            _equip("Щит Империи", "accessory", stat_modifiers={"save_bonus": 2}),
            _equip(
                "Медальон Грифона",
                "accessory",
                stat_modifiers={"fate_points": 1},
                granted_skill=_skill(
                    "Имперский натиск (d100 <= 62%)",
                    damage=16,
                    damage_formula="2d8 + 7",
                    cooldown=2,
                    tags=["attack", "artifact"],
                    resolution_type="d100_under",
                    resolution_params={"target_roll": 62},
                    resource_costs={"stamina": 8},
                ),
            ),
        ],
        inventory=[
            poultice(2),
            _consumable(
                "Фляга боевого эликсира",
                1,
                {},
                _skill(
                    "Фляга боевого эликсира",
                    skill_type=SkillType.PHYSICAL,
                    tags=["defense", "consumable"],
                    applied_effect=_eff("Железная выдержка", EffectType.SHIELD, 15, 2),
                    target_self=True,
                    resolution_type="auto",
                ),
            ),
        ],
        skills=[
            _skill(
                "Рубящий удар бастардом (d100 <= 68%)",
                damage=14,
                damage_formula="2d8 + 5",
                tags=["attack", "weapon"],
                resolution_type="d100_under",
                resolution_params={"target_roll": 68},
                resource_costs={"stamina": 0},
            ),
            _skill(
                "Таран щитом (d100 <= 60%)",
                damage=10,
                damage_formula="1d10 + 4",
                cooldown=2,
                tags=["attack"],
                applied_effect=_eff("Сбит с ног", EffectType.STUN, 0, 1),
                resolution_type="d100_under",
                resolution_params={"target_roll": 60},
                resource_costs={"stamina": 9},
            ),
            _skill(
                "Стена щитов Империи",
                cooldown=2,
                tags=["defense"],
                applied_effect=_eff("Глухая оборона", EffectType.SHIELD, 14, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"stamina": 7},
            ),
            _skill(
                "Очко Судьбы: Клятва Империи",
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["buff"],
                applied_effect=_eff("Благословение Зигмара", EffectType.BUFF_ATTACK, 6, 2),
                target_self=True,
                resolution_type="auto",
                resource_costs={"fate_points": 1},
            ),
        ],
    )

    # --- 3. Инженер Нульна (d100) ---
    nuln_engineer = Actor(
        name="Инженер Нульна (d100)",
        hp=44,
        max_hp=44,
        ac=12,
        save_bonus=3,
        attack_bonus=4,
        armor_soak=1,
        resources={"stamina": 32, "fate_points": 3},
        max_resources={"stamina": 32, "fate_points": 3},
        resource_regen={"stamina": 6, "fate_points": 0},
        equipment=[
            _equip("Кольчужный фартук мастера", "armor", stat_modifiers={"armor_soak": 2, "ac": 2}),
            _equip("Многоствольный мушкетон", "weapon", weapon_damage_formula="2d10 + 5"),
            _equip(
                "Механический монокль",
                "accessory",
                stat_modifiers={"save_bonus": 1},
                granted_skill=_skill(
                    "Картечный залп (d100 <= 64%)",
                    damage=16,
                    damage_formula="3d6 + 5",
                    cooldown=2,
                    tags=["attack", "artifact"],
                    resolution_type="d100_under",
                    resolution_params={"target_roll": 64},
                    resource_costs={"stamina": 8},
                ),
            ),
        ],
        inventory=[
            _consumable(
                "Чёрнопороховая граната",
                2,
                {},
                _skill(
                    "Чёрнопороховая граната",
                    damage=17,
                    damage_formula="3d8 + 4",
                    skill_type=SkillType.PHYSICAL,
                    tags=["consumable"],
                    resolution_type="d100_under",
                    resolution_params={"target_roll": 62},
                ),
            ),
            _consumable(
                "Зажигательная бомба",
                1,
                {},
                _skill(
                    "Зажигательная бомба",
                    damage=12,
                    damage_formula="2d8 + 3",
                    skill_type=SkillType.MAGICAL,
                    tags=["consumable"],
                    applied_effect=_eff("Чёрное пламя", EffectType.DOT, 5, 2),
                    resolution_type="d100_under",
                    resolution_params={"target_roll": 60},
                ),
            ),
            poultice(1),
        ],
        skills=[
            _skill(
                "Залп из мушкетона (d100 <= 60%)",
                damage=16,
                damage_formula="2d10 + 5",
                tags=["attack", "weapon"],
                resolution_type="d100_under",
                resolution_params={"target_roll": 60},
                resource_costs={"stamina": 0},
            ),
            _skill(
                "Бронебойный выстрел (d100 <= 54%)",
                damage=18,
                damage_formula="3d8 + 5",
                cooldown=1,
                tags=["attack"],
                applied_effect=_eff("Смятые латы", EffectType.DEBUFF_DEFENSE, 3, 2),
                resolution_type="d100_under",
                resolution_params={"target_roll": 54},
                resource_costs={"stamina": 9},
            ),
            _skill(
                "Паровая дымовая завеса",
                cooldown=2,
                tags=["defense"],
                applied_effect=_eff("Завеса пара", EffectType.SHIELD, 12, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"stamina": 6},
            ),
            _skill(
                "Очко Судьбы: Точный расчёт",
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["buff"],
                applied_effect=_eff("Баллистическая поправка", EffectType.BUFF_ATTACK, 6, 2),
                target_self=True,
                resolution_type="auto",
                resource_costs={"fate_points": 1},
            ),
        ],
    )

    # --- 4. Ассасин клана Эшин (d100) ---
    eshin_assassin = Actor(
        name="Ассасин клана Эшин (d100)",
        hp=42,
        max_hp=42,
        ac=14,
        save_bonus=5,
        attack_bonus=5,
        armor_soak=0,
        resources={"stamina": 36, "fate_points": 3},
        max_resources={"stamina": 36, "fate_points": 3},
        resource_regen={"stamina": 6, "fate_points": 0},
        equipment=[
            _equip("Плащ ночного бегуна", "armor", stat_modifiers={"armor_soak": 2, "ac": 2}),
            _equip("Плачущие клинки варп-камня", "weapon", weapon_damage_formula="2d6 + 6"),
            _equip("Амулет Трёх Лун", "accessory", stat_modifiers={"fate_points": 1}),
        ],
        inventory=[
            _consumable(
                "Яд чёрного лотоса",
                2,
                {},
                _skill(
                    "Яд чёрного лотоса",
                    damage=9,
                    damage_formula="2d6 + 2",
                    skill_type=SkillType.PHYSICAL,
                    tags=["consumable"],
                    applied_effect=_eff("Чёрный лотос", EffectType.DOT, 7, 3),
                    resolution_type="d100_under",
                    resolution_params={"target_roll": 68},
                ),
            ),
            _consumable(
                "Бомба варп-дыма",
                1,
                {},
                _skill(
                    "Бомба варп-дыма",
                    damage=4,
                    damage_formula="1d6",
                    skill_type=SkillType.MAGICAL,
                    tags=["consumable"],
                    applied_effect=_eff("Дезориентация", EffectType.STUN, 0, 1),
                    resolution_type="saving_throw",
                    dc=14,
                    half_on_save=False,
                ),
            ),
            poultice(1),
        ],
        skills=[
            _skill(
                "Смертельный выпад (d100 <= 70%)",
                damage=13,
                damage_formula="2d6 + 6",
                tags=["attack", "weapon", "agile"],
                resolution_type="d100_under",
                resolution_params={"target_roll": 70},
                resource_costs={"stamina": 0},
            ),
            _skill(
                "Отравленный сюрикен (d100 <= 66%)",
                damage=9,
                damage_formula="1d8 + 4",
                cooldown=1,
                tags=["attack"],
                applied_effect=_eff("Варп-токсин", EffectType.DOT, 5, 3),
                resolution_type="d100_under",
                resolution_params={"target_roll": 66},
                resource_costs={"stamina": 7},
            ),
            _skill(
                "Дымовая шашка Эшин",
                cooldown=2,
                tags=["defense"],
                applied_effect=_eff("Теневой отход", EffectType.SHIELD, 12, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"stamina": 6},
            ),
            _skill(
                "Очко Судьбы: Смертельный фокус",
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["buff"],
                applied_effect=_eff("Удар в сердце", EffectType.BUFF_ATTACK, 7, 2),
                target_self=True,
                resolution_type="auto",
                resource_costs={"fate_points": 1},
            ),
        ],
    )

    # --- 5. Оккультист Бездны (Dice Pool) ---
    occultist = Actor(
        name="Оккультист Бездны (Pool)",
        hp=44,
        max_hp=44,
        ac=12,
        save_bonus=4,
        attack_bonus=4,
        armor_soak=1,
        resources={"willpower": 10},
        max_resources={"willpower": 10},
        resource_regen={"willpower": 1},
        equipment=[
            _equip("Обсидиановый плащ ритуалиста", "armor", stat_modifiers={"armor_soak": 2, "ac": 1}),
            _equip("Ритуальный атам", "weapon", stat_modifiers={"save_bonus": 1}),
            _equip(
                "Гримуар Затмения",
                "accessory",
                stat_modifiers={"willpower": 2},
                granted_skill=_skill(
                    "Печать Затмения (7d10>=7)",
                    damage=12,
                    cooldown=2,
                    skill_type=SkillType.MAGICAL,
                    tags=["spell", "artifact"],
                    applied_effect=_eff("Тление Затмения", EffectType.DOT, 3, 2),
                    resolution_type="dice_pool",
                    resolution_params={"pool_size": 7, "die_faces": 10, "success_threshold": 7, "damage_per_success": 4},
                    resource_costs={"willpower": 2},
                ),
            ),
        ],
        inventory=[
            ancient_blood(1),
            _consumable(
                "Флакон кровавого эликсира",
                2,
                {},
                _skill(
                    "Флакон кровавого эликсира",
                    heal_formula="2d6 + 3",
                    skill_type=SkillType.MAGICAL,
                    tags=["heal", "consumable"],
                    target_self=True,
                    resolution_type="auto",
                ),
            ),
        ],
        skills=[
            _skill(
                "Прикосновение Бездны (7d10>=7)",
                damage=11,
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                resolution_type="dice_pool",
                resolution_params={"pool_size": 7, "die_faces": 10, "success_threshold": 7, "damage_per_success": 4},
                resource_costs={"willpower": 0},
            ),
            _skill(
                "Запретный ритуал крови (7d10>=7)",
                damage=14,
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                applied_effect=_eff("Порча Бездны", EffectType.DOT, 4, 2),
                resolution_type="dice_pool",
                resolution_params={"pool_size": 7, "die_faces": 10, "success_threshold": 7, "damage_per_success": 5},
                resource_costs={"willpower": 3},
            ),
            _skill(
                "Шёпот Безумия (7d10>=7)",
                damage=9,
                cooldown=3,
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                applied_effect=_eff("Ступор разума", EffectType.STUN, 0, 1),
                resolution_type="dice_pool",
                resolution_params={"pool_size": 7, "die_faces": 10, "success_threshold": 7, "damage_per_success": 3},
                resource_costs={"willpower": 3},
            ),
            _skill(
                "Барьер Силы Воли",
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["defense"],
                applied_effect=_eff("Эгида Воли", EffectType.SHIELD, 12, 2),
                target_self=True,
                resolution_type="auto",
                resource_costs={"willpower": 2},
            ),
        ],
    )

    # --- 6. Оборотень-Гару (Dice Pool) ---
    garou = Actor(
        name="Оборотень-Гару (Pool)",
        hp=54,
        max_hp=54,
        ac=13,
        save_bonus=5,
        attack_bonus=5,
        armor_soak=2,
        resources={"willpower": 10},
        max_resources={"willpower": 10},
        resource_regen={"willpower": 1},
        equipment=[
            _equip("Шкура Криноса", "armor", stat_modifiers={"armor_soak": 2, "max_hp": 6}),
            _equip("Фетиш Клыка Фенрира", "weapon", stat_modifiers={"attack_bonus": 1}),
            _equip(
                "Тотем Луны",
                "accessory",
                stat_modifiers={"willpower": 2},
                granted_skill=_skill(
                    "Вой ярости (8d10>=7)",
                    damage=13,
                    cooldown=2,
                    skill_type=SkillType.MAGICAL,
                    tags=["artifact"],
                    applied_effect=_eff("Первобытный страх", EffectType.DEBUFF_DEFENSE, 3, 2),
                    resolution_type="dice_pool",
                    resolution_params={"pool_size": 8, "die_faces": 10, "success_threshold": 7, "damage_per_success": 4},
                    resource_costs={"willpower": 2},
                ),
            ),
        ],
        inventory=[
            ancient_blood(1),
            _consumable(
                "Духовная настойка Гайи",
                2,
                {},
                _skill(
                    "Духовная настойка Гайи",
                    heal_formula="2d6 + 4",
                    skill_type=SkillType.MAGICAL,
                    tags=["heal", "consumable"],
                    target_self=True,
                    resolution_type="auto",
                ),
            ),
        ],
        skills=[
            _skill(
                "Когти Криноса (8d10>=7)",
                damage=16,
                skill_type=SkillType.PHYSICAL,
                tags=["attack"],
                resolution_type="dice_pool",
                resolution_params={"pool_size": 8, "die_faces": 10, "success_threshold": 7, "damage_per_success": 5},
                resource_costs={"willpower": 0},
            ),
            _skill(
                "Разрывающий прыжок (8d10>=7)",
                damage=16,
                cooldown=2,
                skill_type=SkillType.PHYSICAL,
                tags=["attack"],
                applied_effect=_eff("Рваная рана", EffectType.DOT, 5, 2),
                resolution_type="dice_pool",
                resolution_params={"pool_size": 8, "die_faces": 10, "success_threshold": 7, "damage_per_success": 5},
                resource_costs={"willpower": 2},
            ),
            _skill(
                "Регенерация Гару",
                heal_formula="2d8 + 4",
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["heal"],
                target_self=True,
                resolution_type="auto",
                resource_costs={"willpower": 2},
            ),
            _skill(
                "Инстинкт выживания",
                cooldown=2,
                tags=["defense"],
                applied_effect=_eff("Яростная защита", EffectType.SHIELD, 13, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"willpower": 2},
            ),
        ],
    )

    # --- 7. Кибер-самурай (Dice Pool) ---
    cyber_samurai = Actor(
        name="Кибер-самурай (Pool)",
        hp=48,
        max_hp=48,
        ac=13,
        save_bonus=5,
        attack_bonus=5,
        armor_soak=2,
        resources={"willpower": 10},
        max_resources={"willpower": 10},
        resource_regen={"willpower": 1},
        equipment=[
            _equip("Подкожная титан-кевларовая броня", "armor", stat_modifiers={"armor_soak": 3, "ac": 2}),
            _equip("Мономолекулярная катана", "weapon", stat_modifiers={"attack_bonus": 2}),
            _equip(
                "Нейроускоритель Сандевистан",
                "accessory",
                stat_modifiers={"willpower": 2},
                granted_skill=_skill(
                    "Сверхзвуковой рассек (8d10>=7)",
                    damage=16,
                    cooldown=2,
                    skill_type=SkillType.MAGICAL,
                    tags=["attack", "artifact"],
                    resolution_type="dice_pool",
                    resolution_params={"pool_size": 8, "die_faces": 10, "success_threshold": 7, "damage_per_success": 5},
                    resource_costs={"willpower": 2},
                ),
            ),
        ],
        inventory=[
            stimpak(2),
            _consumable(
                "Нейробустер рефлексов",
                1,
                {},
                _skill(
                    "Нейробустер рефлексов",
                    skill_type=SkillType.PHYSICAL,
                    tags=["buff", "consumable"],
                    applied_effect=_eff("Разгон синапсов", EffectType.BUFF_ATTACK, 6, 3),
                    target_self=True,
                    resolution_type="auto",
                ),
            ),
            _consumable(
                "ЭМИ-граната",
                1,
                {},
                _skill(
                    "ЭМИ-граната",
                    damage=10,
                    skill_type=SkillType.MAGICAL,
                    tags=["consumable"],
                    applied_effect=_eff("Сбой систем", EffectType.DEBUFF_DEFENSE, 3, 2),
                    resolution_type="dice_pool",
                    resolution_params={"pool_size": 7, "die_faces": 10, "success_threshold": 7, "damage_per_success": 3},
                ),
            ),
        ],
        skills=[
            _skill(
                "Серия монокатаной (7d10>=7)",
                damage=14,
                skill_type=SkillType.PHYSICAL,
                tags=["attack"],
                resolution_type="dice_pool",
                resolution_params={"pool_size": 7, "die_faces": 10, "success_threshold": 7, "damage_per_success": 5},
                resource_costs={"willpower": 0},
            ),
            _skill(
                "Плазменный разрез (8d10>=7)",
                damage=16,
                cooldown=1,
                skill_type=SkillType.MAGICAL,
                tags=["attack"],
                resolution_type="dice_pool",
                resolution_params={"pool_size": 8, "die_faces": 10, "success_threshold": 7, "damage_per_success": 5},
                resource_costs={"willpower": 2},
            ),
            _skill(
                "Шоковый импульс (7d10>=7)",
                damage=9,
                cooldown=3,
                skill_type=SkillType.MAGICAL,
                tags=["control"],
                applied_effect=_eff("Электрошок", EffectType.STUN, 0, 1),
                resolution_type="dice_pool",
                resolution_params={"pool_size": 7, "die_faces": 10, "success_threshold": 7, "damage_per_success": 3},
                resource_costs={"willpower": 3},
            ),
            _skill(
                "Кибер-парирование",
                cooldown=2,
                tags=["defense"],
                applied_effect=_eff("Рефлекторный блок", EffectType.SHIELD, 13, 1),
                target_self=True,
                resolution_type="auto",
                resource_costs={"willpower": 2},
            ),
        ],
    )

    # --- 8. Инквизитор-Телепат (Dice Pool) ---
    telepath = Actor(
        name="Инквизитор-Телепат (Pool)",
        hp=44,
        max_hp=44,
        ac=12,
        save_bonus=5,
        attack_bonus=4,
        armor_soak=1,
        resources={"willpower": 12},
        max_resources={"willpower": 12},
        resource_regen={"willpower": 2},
        equipment=[
            _equip("Пси-мантия Ордо", "armor", stat_modifiers={"armor_soak": 2, "save_bonus": 2}),
            _equip("Психосиловой жезл", "weapon", stat_modifiers={"willpower": 2}),
            _equip(
                "Корона телепата",
                "accessory",
                stat_modifiers={"max_hp": 4},
                granted_skill=_skill(
                    "Пси-копьё (8d10>=7)",
                    damage=16,
                    cooldown=2,
                    skill_type=SkillType.MAGICAL,
                    tags=["spell", "artifact"],
                    resolution_type="dice_pool",
                    resolution_params={"pool_size": 8, "die_faces": 10, "success_threshold": 7, "damage_per_success": 5},
                    resource_costs={"willpower": 2},
                ),
            ),
        ],
        inventory=[
            _consumable(
                "Пси-ампула фокуса",
                2,
                {},
                _skill(
                    "Пси-ампула фокуса",
                    skill_type=SkillType.MAGICAL,
                    tags=["buff", "consumable"],
                    applied_effect=_eff("Ментальный разгон", EffectType.BUFF_ATTACK, 5, 2),
                    target_self=True,
                    resolution_type="auto",
                ),
            ),
            stimpak(2),
        ],
        skills=[
            _skill(
                "Ментальный удар (7d10>=7)",
                damage=11,
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                resolution_type="dice_pool",
                resolution_params={"pool_size": 7, "die_faces": 10, "success_threshold": 7, "damage_per_success": 4},
                resource_costs={"willpower": 0},
            ),
            _skill(
                "Слом разума (8d10>=7)",
                damage=10,
                cooldown=3,
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                applied_effect=_eff("Психический шок", EffectType.STUN, 0, 1),
                resolution_type="dice_pool",
                resolution_params={"pool_size": 8, "die_faces": 10, "success_threshold": 7, "damage_per_success": 3},
                resource_costs={"willpower": 3},
            ),
            _skill(
                "Пси-выжигание (8d10>=7)",
                damage=13,
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["spell"],
                applied_effect=_eff("Нейро-ожог", EffectType.DOT, 5, 2),
                resolution_type="dice_pool",
                resolution_params={"pool_size": 8, "die_faces": 10, "success_threshold": 7, "damage_per_success": 4},
                resource_costs={"willpower": 2},
            ),
            _skill(
                "Телекинетический купол",
                cooldown=2,
                skill_type=SkillType.MAGICAL,
                tags=["defense"],
                applied_effect=_eff("Пси-купол", EffectType.SHIELD, 14, 2),
                target_self=True,
                resolution_type="auto",
                resource_costs={"willpower": 2},
            ),
        ],
    )

    archetypes = [
        witch_hunter,
        reiksguard,
        nuln_engineer,
        eshin_assassin,
        occultist,
        garou,
        cyber_samurai,
        telepath,
    ]
    return RulesPreset(
        name="Dark Fantasy — Компендиум 8 архетипов (4 d100 + 4 Dice Pool)",
        combat_config=cfg,
        player=archetypes[0].model_copy(deep=True),
        enemy=archetypes[4].model_copy(deep=True),
        skills=[],
        enemies_pool=[a.model_copy(deep=True) for a in archetypes],
        archetypes=archetypes,
    )


# =========================================================================
# Валидация количественных метрик и сохранение
# =========================================================================

def _validate_compendium(preset: RulesPreset, filename: str) -> None:
    """Проверяет количественные требования компендиума и выводит краткую статистику."""
    n_arch = len(preset.archetypes)
    n_equip = sum(len(a.equipment) for a in preset.archetypes)
    n_granted = sum(1 for a in preset.archetypes for eq in a.equipment if eq.granted_skill is not None)
    n_items = sum(len(a.inventory) for a in preset.archetypes)
    unique_items = {it.name for a in preset.archetypes for it in a.inventory}
    n_skills = sum(len(a.skills) for a in preset.archetypes) + n_granted

    assert n_arch == 8, f"{filename}: ожидалось 8 архетипов, получено {n_arch}"
    assert n_equip >= 20, f"{filename}: ожидалось >= 20 предметов экипировки, получено {n_equip}"
    assert n_items >= 10, f"{filename}: ожидалось >= 10 расходников, получено {n_items}"
    assert n_skills >= 35, f"{filename}: ожидалось >= 35 способностей, получено {n_skills}"
    assert preset.combat_config.max_turns == 40, f"{filename}: max_turns должен быть 40"

    # Проверка применения экипировки для каждого архетипа
    for arch in preset.archetypes:
        preview = arch.model_copy(deep=True)
        preview.apply_equipment()
        assert preview.max_hp > 0 and preview.ac >= 0 and len(preview.skills) >= 4

    print(
        f"[OK] {filename}: архетипов={n_arch}, экипировки={n_equip} (артефактов с навыком={n_granted}), "
        f"расходников={n_items} (уникальных={len(unique_items)}), способностей={n_skills}, "
        f"max_turns={preset.combat_config.max_turns}"
    )


def main() -> None:
    """Генерирует и сохраняет все 3 массивных аутентичных компендиума в presets/."""
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        ("dnd_archetypes.json", build_dnd_compendium),
        ("pf2e_3action_rules.json", build_pf2e_compendium),
        ("d100_pool_rules.json", build_d100_pool_compendium),
    ]
    for filename, builder in builders:
        preset = builder()
        _validate_compendium(preset, filename)
        save_rules(preset, PRESETS_DIR / filename)

    print("[DONE] Все 3 массивных компендиума успешно сгенерированы и провалидированы.")


if __name__ == "__main__":
    main()
