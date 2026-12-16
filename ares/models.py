"""
models.py — Модели данных ARES (Adversarial Roleplaying Equilibrium System).

Содержит Pydantic-схемы для описания боевых сущностей, навыков,
конфигурации боя и структуры отчётов СППР.
Используется Pydantic v2+ (model_dump / model_dump_json).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, PrivateAttr, model_validator


# ---------------------------------------------------------------------------
# Типы и константы
# ---------------------------------------------------------------------------

VALID_RESOLUTION_TYPES = frozenset({
    "d20_over",
    "saving_throw",
    "d100_under",
    "dice_pool",
    "auto",
})


class RangeZone(str, Enum):
    """Тактическая зона дистанции бойца на поле боя (0=MELEE, 1=MID, 2=RANGED)."""
    MELEE = "melee"
    MID = "mid"
    RANGED = "ranged"

    @property
    def rank(self) -> int:
        """Числовой ранг зоны для вычисления дистанции abs(z1.rank - z2.rank)."""
        return _RANGE_ZONE_RANKS[self]


_RANGE_ZONE_RANKS: dict[RangeZone, int] = {
    RangeZone.MELEE: 0,
    RangeZone.MID: 1,
    RangeZone.RANGED: 2,
}


def zone_distance(z1: RangeZone, z2: RangeZone) -> int:
    """Возвращает тактическую дистанцию между двумя зонами: abs(z1 - z2)."""
    return abs(z1.rank - z2.rank)


class SkillType(str, Enum):
    """Тип навыка (определяет логику применения или визуализацию)."""
    PHYSICAL = "Физ."
    MAGICAL = "Маг."


class EffectType(str, Enum):
    """Тип статус-эффекта."""
    STUN = "Оглушение"
    DOT = "ДоТ (периодический урон)"
    SHIELD = "Щит"
    BUFF_ATTACK = "Усиление атаки"
    DEBUFF_DEFENSE = "Срез брони"
    ADVANTAGE_NEXT = "advantage_next"
    DISADVANTAGE_NEXT = "disadvantage_next"
    TAUNT = "taunt"


class StatusEffect(BaseModel):
    """
    Описание статус-эффекта, применяемого к бойцу.

    Attributes:
        name: Название эффекта.
        effect_type: Тип эффекта.
        value: Сила эффекта (урон ДоТ, прочность щита или дельта стата).
        duration: Длительность эффекта в ходах.
    """
    name: str = Field(..., description="Название эффекта")
    effect_type: EffectType = Field(..., description="Тип эффекта")
    value: int = Field(0, description="Сила эффекта")
    duration: int = Field(..., gt=0, description="Длительность (в ходах)")


# ---------------------------------------------------------------------------
# Навык
# ---------------------------------------------------------------------------

class Skill(BaseModel):
    """
    Описание боевого навыка.

    Attributes:
        name: Название навыка (отображается в UI).
        cost: Стоимость применения в единицах маны/энергии (устаревшее поле, синхронизируется с resource_costs).
        damage: Базовый урон навыка.
        cooldown: Время перезарядки навыка в ходах (0 = нет кулдауна).
        skill_type: Тип навыка (физический / магический).
        crit_chance: Шанс критического удара (0.0-1.0).
        damage_variance: Разброс урона (например, 0.15 означает ±15%).
        applied_effect: Опциональный статус-эффект, накладываемый навыком.
        target_self: Флаг, накладывать ли эффект на себя (полезно для баффов/щитов).
        delivery_type: Устаревший тип доставки (attack_roll, saving_throw, auto).
        dc: Сложность спасброска (для saving_throw).
        half_on_save: Получает ли цель половинный урон при успешном спасброске.
        resource_costs: Словарь затрат ресурсов (например, {'action_points': 2, 'mp': 10}).
        damage_formula: Дайсовая формула урона (например, '2d8 + attack_bonus').
        resolution_type: Декларативный способ разрешения действия (d20_over, saving_throw, d100_under, dice_pool, auto).
        resolution_params: Дополнительные параметры проверки (target_roll, pool_size, die_faces и др.).
        tags: Список тегов навыка (например, ["attack"], ["agile"], ["cantrip"], ["spell"]).
        heal_formula: Опциональная дайсовая формула восстановления HP (например, "2d4 + 2").
    """
    name: str = Field(..., description="Название навыка")
    cost: int = Field(0, ge=0, description="Стоимость маны/энергии")
    damage: int = Field(0, ge=0, description="Базовый урон")
    cooldown: int = Field(0, ge=0, description="Кулдаун в ходах")
    skill_type: SkillType = Field(
        SkillType.PHYSICAL, description="Тип навыка (физ/маг)"
    )
    crit_chance: float = Field(0.10, ge=0.0, le=1.0, description="Шанс крита")
    damage_variance: float = Field(0.15, ge=0.0, le=1.0, description="Разброс урона")
    applied_effect: Optional[StatusEffect] = Field(None, description="Накладываемый статус-эффект")
    target_self: bool = Field(False, description="Накладывать ли эффект на себя")
    delivery_type: str = Field("attack_roll", description="Тип применения: attack_roll, saving_throw, auto")
    dc: int = Field(13, description="Сложность спасброска (если type = saving_throw)")
    half_on_save: bool = Field(True, description="Половинный урон при успешном спасброске")
    resource_costs: dict[str, int] = Field(
        default_factory=dict, description="Стоимость по ресурсам"
    )
    damage_formula: Optional[str] = Field(
        None, description="Дайсовая формула расчёта урона (если None — используется плоский damage)"
    )
    resolution_type: Optional[str] = Field(
        None, description="Способ разрешения: d20_over, saving_throw, d100_under, dice_pool, auto"
    )
    resolution_params: dict[str, Any] = Field(
        default_factory=dict, description="Параметры проверки попадания/эффекта"
    )
    tags: list[str] = Field(
        default_factory=list, description="Теги навыка (attack, agile, cantrip, spell, weapon и др.)"
    )
    heal_formula: Optional[str] = Field(
        None, description="Дайсовая формула лечения HP (не выше max_hp)"
    )
    target_scope: Literal["single_enemy", "all_enemies", "single_ally", "all_allies", "self"] = Field(
        "single_enemy",
        description="Область действия: одиночный враг, все враги, союзник, все союзники или на себя",
    )
    min_range: RangeZone = Field(
        RangeZone.MELEE, description="Минимальная тактическая дистанция применения"
    )
    max_range: RangeZone = Field(
        RangeZone.RANGED, description="Максимальная тактическая дистанция применения"
    )
    ranged_in_melee_penalty: bool = Field(
        False, description="Помеха (disadvantage) при применении дальнобойного навыка в зоне MELEE"
    )
    threat_modifier: float = Field(
        1.0, ge=0.0, description="Множитель генерации угрозы (агро)"
    )
    is_reaction: bool = Field(
        False, description="Флаг навыка-реакции вне хода"
    )
    reaction_trigger: Optional[Literal["on_enemy_spell", "on_enemy_retreat", "on_hit_taken"]] = Field(
        None, description="Триггер срабатывания реакции вне хода"
    )

    @model_validator(mode="after")
    def _sync_legacy_and_universal_fields(self) -> Skill:
        """Синхронизирует устаревшие поля (cost, delivery_type, target_self) с универсальными."""
        for res_name, res_cost in self.resource_costs.items():
            if res_cost < 0:
                raise ValueError(f"Стоимость ресурса '{res_name}' не может быть отрицательной: {res_cost}")

        if not self.resource_costs and self.cost > 0:
            self.resource_costs = {"mp": self.cost}
        elif "mp" in self.resource_costs and self.cost == 0:
            self.cost = self.resource_costs["mp"]

        if self.target_self and self.target_scope == "single_enemy":
            self.target_scope = "self"
        elif self.target_scope == "self":
            self.target_self = True

        if self.min_range.rank > self.max_range.rank:
            raise ValueError(
                f"min_range ({self.min_range.value}) не может превышать max_range ({self.max_range.value}) "
                f"у навыка '{self.name}'"
            )

        if self.resolution_type is None:
            legacy_map = {
                "attack_roll": "d20_over",
                "saving_throw": "saving_throw",
                "auto": "auto",
            }
            self.resolution_type = legacy_map.get(self.delivery_type, self.delivery_type)

        if self.resolution_type not in VALID_RESOLUTION_TYPES:
            raise ValueError(
                f"Неподдерживаемый resolution_type '{self.resolution_type}'. "
                f"Ожидается одно из: {sorted(VALID_RESOLUTION_TYPES)}"
            )

        if self.resolution_type == "auto":
            self.delivery_type = "auto"

        return self


# ---------------------------------------------------------------------------
# Предметы: пассивная экипировка и боевые расходники
# ---------------------------------------------------------------------------

class EquipmentItem(BaseModel):
    """
    Пассивный предмет экипировки (оружие, броня, аксессуар).

    При сборке актёра применяет модификаторы характеристик и ресурсов,
    опционально переопределяет формулу урона оружия и добавляет дарованный навык.
    """
    name: str = Field(..., description="Название предмета экипировки")
    slot: Literal["weapon", "armor", "accessory"] = Field(..., description="Слот экипировки")
    stat_modifiers: dict[str, int] = Field(
        default_factory=dict,
        description="Модификаторы статов (ac, attack_bonus, save_bonus, max_hp, armor_soak и ресурсов)",
    )
    weapon_damage_formula: Optional[str] = Field(
        None, description="Переопределение базовой формулы урона оружия"
    )
    granted_skill: Optional[Skill] = Field(
        None, description="Дополнительный навык, предоставляемый артефактом/экипировкой"
    )


class ConsumableItem(BaseModel):
    """
    Боевой расходник с ограниченным числом зарядов (зелье, свиток, флакон).
    """
    name: str = Field(..., description="Название расходника")
    quantity: int = Field(1, ge=0, description="Текущее число зарядов")
    max_quantity: int = Field(1, ge=1, description="Максимальное число зарядов")
    resource_costs: dict[str, int] = Field(
        default_factory=dict,
        description="Стоимость применения в ресурсах (например, {'bonus_action': 1} или {'action_points': 1})",
    )
    effect_skill: Skill = Field(..., description="Навык-эффект расходника (урон, heal_formula, статус)")

    @model_validator(mode="after")
    def _validate_consumable(self) -> ConsumableItem:
        """Проверяет корректность зарядов и неотрицательность затрат ресурсов."""
        if self.quantity > self.max_quantity:
            self.max_quantity = self.quantity
        for res_name, res_cost in self.resource_costs.items():
            if res_cost < 0:
                raise ValueError(
                    f"Стоимость ресурса '{res_name}' у расходника '{self.name}' "
                    f"не может быть отрицательной: {res_cost}"
                )
        return self


# ---------------------------------------------------------------------------
# Боевая единица (Актёр)
# ---------------------------------------------------------------------------

class Actor(BaseModel):
    """
    Боевая единица — игрок или противник.

    Attributes:
        name: Имя персонажа.
        hp: Текущее здоровье.
        max_hp: Максимальное здоровье.
        mp: Текущая мана/энергия.
        max_mp: Максимальная мана/энергия.
        attack: Модификатор атаки (добавляется к базовому урону навыка).
        defense: Показатель защиты (вычитается из входящего урона).
        ac: Класс доспеха (Armor Class).
        save_bonus: Бонус к спасброскам.
        attack_bonus: Бонус мастерства к атаке.
        armor_soak: Плоское снижение входящего физического урона.
        skills: Список доступных навыков.
        equipment: Пассивная экипировка, применяемая при сборке бойца.
        inventory: Инвентарь боевых расходников с зарядами.
        cooldowns: Текущие таймеры кулдаунов для каждого навыка.
        active_effects: Текущие статус-эффекты на бойце.
        shield: Текущая прочность активного щита.
        resources: Текущие значения пулов ресурсов (mp, action_points, stamina, willpower и т.д.).
        max_resources: Максимальные значения пулов ресурсов.
        resource_regen: Величина восстановления каждого ресурса в начале хода.
    """
    name: str = Field(..., description="Имя персонажа")
    hp: int = Field(..., gt=0, description="Текущее HP")
    max_hp: int = Field(..., gt=0, description="Максимальное HP")
    mp: int = Field(0, ge=0, description="Текущая мана")
    max_mp: int = Field(0, ge=0, description="Максимальная мана")
    attack: int = Field(0, ge=0, description="Модификатор атаки")
    defense: int = Field(0, ge=0, description="Показатель защиты")
    ac: int = Field(10, ge=0, description="Класс доспеха (Armor Class)")
    save_bonus: int = Field(2, description="Бонус к спасброскам")
    attack_bonus: int = Field(3, description="Бонус мастерства к атаке")
    armor_soak: int = Field(0, ge=0, description="Плоское снижение входящего физ. урона")
    role: Optional[Literal["tank", "healer", "dps"]] = Field(
        None, description="Тактическая роль бойца в отряде (tank, healer, dps)"
    )
    zone: RangeZone = Field(
        RangeZone.MELEE, description="Текущая зона тактической дистанции бойца"
    )
    threat: int = Field(
        0, ge=0, description="Накопленный уровень угрозы (агро) для целеуказания ИИ"
    )
    skills: list[Skill] = Field(default_factory=list, description="Навыки")
    equipment: list[EquipmentItem] = Field(default_factory=list, description="Пассивная экипировка")
    inventory: list[ConsumableItem] = Field(default_factory=list, description="Инвентарь расходников")
    cooldowns: list[int] = Field(
        default_factory=list, description="Таймеры кулдаунов навыков"
    )
    active_effects: list[StatusEffect] = Field(
        default_factory=list, description="Активные эффекты"
    )
    shield: int = Field(0, ge=0, description="Прочность щита")
    resources: dict[str, int] = Field(
        default_factory=dict, description="Текущие пулы ресурсов"
    )
    max_resources: dict[str, int] = Field(
        default_factory=dict, description="Максимальные пулы ресурсов"
    )
    resource_regen: dict[str, int] = Field(
        default_factory=dict, description="Восстановление ресурсов в начале хода"
    )
    _equipment_applied: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def _sync_legacy_resources(self) -> Actor:
        """Автоматически синхронизирует поля mp/max_mp и словарь resources/max_resources."""
        if not self.resources:
            self.resources = {"mp": self.mp}
            if not self.max_resources:
                self.max_resources = {"mp": self.max_mp}
        else:
            if (self.mp > 0 or self.max_mp > 0) and "mp" not in self.resources:
                self.resources["mp"] = self.mp
                self.max_resources.setdefault("mp", self.max_mp)

            for res_name, cur_val in self.resources.items():
                if cur_val < 0:
                    raise ValueError(f"Значение ресурса '{res_name}' не может быть отрицательным: {cur_val}")
                self.max_resources.setdefault(res_name, cur_val)

            if "mp" in self.resources:
                self.mp = self.resources["mp"]
                self.max_mp = self.max_resources.get("mp", self.max_mp)

        for res_name, max_val in self.max_resources.items():
            if max_val < 0:
                raise ValueError(f"Максимум ресурса '{res_name}' не может быть отрицательным: {max_val}")

        return self

    def apply_equipment(self) -> None:
        """
        Идемпотентно применяет бонусы от надетой экипировки (stat_modifiers,
        weapon_damage_formula и granted_skill) к текущему экземпляру бойца.
        """
        if self._equipment_applied or not self.equipment:
            self._equipment_applied = True
            return

        for item in self.equipment:
            for stat_name, delta in item.stat_modifiers.items():
                if stat_name == "ac":
                    self.ac = max(0, self.ac + delta)
                elif stat_name == "attack_bonus":
                    self.attack_bonus += delta
                elif stat_name == "save_bonus":
                    self.save_bonus += delta
                elif stat_name == "attack":
                    self.attack = max(0, self.attack + delta)
                elif stat_name == "defense":
                    self.defense = max(0, self.defense + delta)
                elif stat_name == "armor_soak":
                    self.armor_soak = max(0, self.armor_soak + delta)
                elif stat_name == "max_hp":
                    self.max_hp = max(1, self.max_hp + delta)
                    self.hp = max(1, min(self.max_hp, self.hp + delta))
                elif stat_name == "hp":
                    self.hp = max(1, min(self.max_hp, self.hp + delta))
                elif stat_name == "max_mp":
                    self.max_mp = max(0, self.max_mp + delta)
                    self.mp = max(0, min(self.max_mp, self.mp + delta))
                    if "mp" in self.resources or self.max_mp > 0:
                        self.max_resources["mp"] = self.max_mp
                        self.resources["mp"] = self.mp
                else:
                    new_max = max(0, self.max_resources.get(stat_name, self.resources.get(stat_name, 0)) + delta)
                    new_cur = max(0, min(new_max, self.resources.get(stat_name, 0) + delta))
                    self.max_resources[stat_name] = new_max
                    self.resources[stat_name] = new_cur
                    if stat_name == "mp":
                        self.mp = new_cur
                        self.max_mp = new_max

            if item.weapon_damage_formula:
                weapon_tagged = [s for s in self.skills if "weapon" in s.tags]
                if weapon_tagged:
                    for skill in weapon_tagged:
                        skill.damage_formula = item.weapon_damage_formula
                else:
                    first_phys = next(
                        (
                            s
                            for s in self.skills
                            if s.skill_type == SkillType.PHYSICAL
                            and ("attack" in s.tags or s.resolution_type in ("d20_over", "d100_under"))
                        ),
                        None,
                    )
                    if first_phys is not None:
                        first_phys.damage_formula = item.weapon_damage_formula

            if item.granted_skill is not None:
                if not any(s.name == item.granted_skill.name for s in self.skills):
                    self.skills.append(item.granted_skill.model_copy(deep=True))

        self._equipment_applied = True
        self.init_cooldowns()

    def init_cooldowns(self) -> None:
        """Инициализирует массив кулдаунов нулями по числу навыков."""
        self.cooldowns = [0] * len(self.skills)
        self.active_effects = []
        self.shield = 0


# ---------------------------------------------------------------------------
# Конфигурация боя
# ---------------------------------------------------------------------------

class CombatConfig(BaseModel):
    """
    Глобальные правила боевого столкновения.

    Attributes:
        max_turns: Максимальное количество ходов (раундов) в бою.
        mp_regen: Количество маны, восстанавливаемой каждый ход.
        is_stochastic: Флаг стохастических механик (инициатива, криты, разброс урона).
        max_actions_per_turn: Максимальное количество микро-действий бойца за один ход.
        enable_map: Включить Multiple Attack Penalty (PF2e: -5/-10 или -4/-8 для agile).
    """
    max_turns: int = Field(50, gt=0, description="Лимит ходов на бой")
    mp_regen: int = Field(5, ge=0, description="Реген маны за ход")
    is_stochastic: bool = Field(True, description="Включен ли фактор случайности")
    max_actions_per_turn: int = Field(
        default=1, ge=1, le=10, description="Максимум действий за один ход"
    )
    enable_map: bool = Field(
        default=False,
        description="Включить Multiple Attack Penalty (-5/-10 или -4/-8 для agile)",
    )


# ---------------------------------------------------------------------------
# Рекомендация по ребалансу
# ---------------------------------------------------------------------------

class BalanceRecommendation(BaseModel):
    """
    Одна рекомендация по корректировке параметров навыка.

    Attributes:
        skill_name: Название навыка, к которому относится рекомендация.
        reason: Обоснование рекомендации на русском языке.
        damage_delta: Предлагаемое изменение урона (может быть отрицательным).
        cooldown_delta: Предлагаемое изменение кулдауна (может быть отрицательным).
        cost_delta: Предлагаемое изменение стоимости маны.
    """
    skill_name: str = Field(..., description="Название навыка")
    reason: str = Field("", description="Обоснование")
    damage_delta: int = Field(0, description="Дельта урона")
    cooldown_delta: int = Field(0, description="Дельта кулдауна")
    cost_delta: int = Field(0, description="Дельта стоимости маны")
    effect_duration_delta: int = Field(0, description="Дельта длительности эффекта")


class SynergyLiftItem(BaseModel):
    """
    Оценка реального прироста винрейта (Synergy Lift, ΔWR) от применения связки навыков.
    """
    source_skill: str = Field(..., description="Ведущий навык связки (A)")
    target_skill: str = Field(..., description="Ведомый навык связки (B)")
    lift_wr: float = Field(..., description="Прирост Win Rate в процентных пунктах (WR_with - WR_without)")
    wr_with: float = Field(..., description="Win Rate (%) в боях с применением связки")
    wr_without: float = Field(..., description="Win Rate (%) в боях без применения связки")
    sample_with: int = Field(..., ge=0, description="Число боёв с применением связки")
    sample_without: int = Field(..., ge=0, description="Число боёв без применения связки")


class StatRecommendation(BaseModel):
    """
    Рекомендация СППР по корректировке базовой характеристики бойца (шасси класса).
    """
    actor_name: str = Field(..., description="Имя бойца / архетипа")
    stat_name: Literal["max_hp", "ac", "armor_soak", "defense", "resource_regen"] = Field(
        ..., description="Корректируемая базовая характеристика"
    )
    current_value: float = Field(..., description="Текущее значение характеристики")
    delta: float = Field(..., description="Предлагаемое изменение (дельта)")
    new_value: float = Field(..., description="Рекомендуемое новое значение")
    reason: str = Field("", description="Диагностическое обоснование СППР")


class BattleReplay(BaseModel):
    """
    Показательный пошаговый реплей одного боевого эпизода с детализацией бросков костей.
    """
    replay_id: str = Field(..., description="Уникальный идентификатор реплея")
    opponent_type: str = Field(..., description="Тип оппонента (random, greedy, mirror)")
    outcome: Literal["win", "loss", "draw"] = Field(..., description="Исход боя для агента")
    turns: int = Field(..., ge=0, description="Длительность боя в ходах")
    anomaly_tag: str = Field(
        "STANDARD_WIN",
        description="Классификатор эпизода (FASTEST_WIN, LONGEST_STALL, DEFEAT_SAMPLE, STANDARD_WIN)",
    )
    steps: list[str] = Field(
        default_factory=list, description="Пошаговый протокол боя со строками бросков костей"
    )


# ---------------------------------------------------------------------------
# Отчёт СППР (DSS)
# ---------------------------------------------------------------------------

class BalanceReport(BaseModel):
    """
    Итоговый отчёт системы поддержки принятия решений (СППР).

    Attributes:
        win_rate_vs_random: Процент побед обученного агента против случайного.
        win_rate_vs_greedy: Процент побед обученного агента против жадного.
        win_rate_vs_mirror: Процент побед обученного агента в зеркальном матче.
        avg_ttk_vs_random: Среднее количество ходов до победы (vs random).
        avg_ttk_vs_greedy: Среднее количество ходов до победы (vs greedy).
        avg_ttk_vs_mirror: Среднее количество ходов до победы (vs mirror).
        skill_usage: Словарь «навык → доля использований» (0.0–1.0).
        dominant_skills: Список навыков, признанных доминантными.
        underused_skills: Список навыков, признанных недоиспользуемыми.
        recommendations: Список рекомендаций по ребалансу.
    """
    win_rate_vs_random: float = Field(0.0, description="Win Rate vs Random (%)")
    win_rate_vs_greedy: float = Field(0.0, description="Win Rate vs Greedy (%)")
    win_rate_vs_mirror: float = Field(0.0, description="Win Rate vs Mirror (%)")
    avg_ttk_vs_random: float = Field(0.0, description="Средний TTK vs Random")
    avg_ttk_vs_greedy: float = Field(0.0, description="Средний TTK vs Greedy")
    avg_ttk_vs_mirror: float = Field(0.0, description="Средний TTK vs Mirror")
    skill_usage: dict[str, float] = Field(
        default_factory=dict, description="Частота использования навыков"
    )
    dominant_skills: list[str] = Field(
        default_factory=list, description="Доминантные навыки"
    )
    underused_skills: list[str] = Field(
        default_factory=list, description="Недоиспользуемые навыки"
    )
    recommendations: list[BalanceRecommendation] = Field(
        default_factory=list, description="Список рекомендаций СППР"
    )
    synergy_cycles: list[tuple[list[str], int]] = Field(
        default_factory=list, description="Замкнутые циклы синергий (цепочка, мин_вес)"
    )
    key_synergy_nodes: list[tuple[str, float]] = Field(
        default_factory=list, description="Топ узлов по Betweenness Centrality (имя, значение)"
    )
    consumable_usage: dict[str, float] = Field(
        default_factory=dict, description="Доля боёв, в которых применялся каждый расходник (0.0–1.0)"
    )
    broken_consumables: list[str] = Field(
        default_factory=list, description="Расходники, помеченные статусом [BROKEN_CONSUMABLE]"
    )
    synergy_lifts: list[SynergyLiftItem] = Field(
        default_factory=list, description="Ранжированные связки навыков по реальному вкладу ΔWR"
    )
    stat_recommendations: list[StatRecommendation] = Field(
        default_factory=list, description="Рекомендации по корректировке базовых статов бойца"
    )
    replays: list[BattleReplay] = Field(
        default_factory=list, description="Показательные пошаговые реплеи боёв с бросками костей"
    )


# ---------------------------------------------------------------------------
# Набор данных по умолчанию для быстрого старта
# ---------------------------------------------------------------------------

def default_skills() -> list[Skill]:
    """Возвращает стандартный набор навыков для MVP."""
    return [
        Skill(
            name="Удар мечом",
            cost=0,
            damage=25,
            cooldown=0,
            skill_type=SkillType.PHYSICAL,
            crit_chance=0.10,
            damage_variance=0.15,
        ),
        Skill(
            name="Огненный шар",
            cost=20,
            damage=35,
            cooldown=0,
            skill_type=SkillType.MAGICAL,
            crit_chance=0.0,
            damage_variance=0.10,
            applied_effect=StatusEffect(
                name="Горение",
                effect_type=EffectType.DOT,
                value=5,
                duration=2,
            ),
        ),
        Skill(
            name="Ледяная стрела",
            cost=15,
            damage=20,
            cooldown=3,
            skill_type=SkillType.MAGICAL,
            crit_chance=0.05,
            damage_variance=0.15,
            applied_effect=StatusEffect(
                name="Заморозка",
                effect_type=EffectType.STUN,
                value=0,
                duration=1,
            ),
        ),
        Skill(
            name="Каменная кожа",
            cost=25,
            damage=0,
            cooldown=3,
            skill_type=SkillType.MAGICAL,
            crit_chance=0.0,
            damage_variance=0.0,
            target_self=True,
            applied_effect=StatusEffect(
                name="Каменный щит",
                effect_type=EffectType.SHIELD,
                value=25,
                duration=2,
            ),
        ),
    ]


def default_player() -> Actor:
    """Создаёт актёра-игрока с параметрами по умолчанию."""
    player = Actor(
        name="Игрок",
        hp=120, max_hp=120,
        mp=50, max_mp=50,
        attack=8, defense=4,
        skills=default_skills(),
    )
    player.init_cooldowns()
    return player


def default_enemy() -> Actor:
    """Создаёт актёра-врага с параметрами по умолчанию."""
    enemy = Actor(
        name="Враг",
        hp=120, max_hp=120,
        mp=50, max_mp=50,
        attack=8, defense=4,
        skills=default_skills(),
    )
    enemy.init_cooldowns()
    return enemy


def default_config() -> CombatConfig:
    """Возвращает конфигурацию боя по умолчанию."""
    return CombatConfig(max_turns=50, mp_regen=5)
