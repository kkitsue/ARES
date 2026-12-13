"""
models.py — Модели данных ARES (Adversarial Roleplaying Equilibrium System).

Содержит Pydantic-схемы для описания боевых сущностей, навыков,
конфигурации боя и структуры отчётов СППР.
Используется Pydantic v2+ (model_dump / model_dump_json).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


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

    @model_validator(mode="after")
    def _sync_legacy_and_universal_fields(self) -> Skill:
        """Синхронизирует устаревшие поля (cost, delivery_type) с универсальными."""
        for res_name, res_cost in self.resource_costs.items():
            if res_cost < 0:
                raise ValueError(f"Стоимость ресурса '{res_name}' не может быть отрицательной: {res_cost}")

        if not self.resource_costs and self.cost > 0:
            self.resource_costs = {"mp": self.cost}
        elif "mp" in self.resource_costs and self.cost == 0:
            self.cost = self.resource_costs["mp"]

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
        skills: Список доступных навыков.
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
    skills: list[Skill] = Field(default_factory=list, description="Навыки")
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
    """
    max_turns: int = Field(50, gt=0, description="Лимит ходов на бой")
    mp_regen: int = Field(5, ge=0, description="Реген маны за ход")
    is_stochastic: bool = Field(True, description="Включен ли фактор случайности")
    max_actions_per_turn: int = Field(
        default=1, ge=1, le=10, description="Максимум действий за один ход"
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
