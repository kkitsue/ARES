"""
rules_manager.py — Модуль управления JSON-пресетами правил ARES.

Обеспечивает:
  - Модель RulesPreset (Pydantic v2): контейнер для CombatConfig,
    Actor (player/enemy) и списка Skill.
  - Функции load_rules / save_rules для сериализации пресетов.
  - Генерацию и сохранение файла default_rules.json при первом запуске.
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
import math
import random
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ares.dice_engine import estimate_formula_expected_value, roll_formula
from ares.models import (
    Actor,
    BalanceReport,
    CombatConfig,
    ConsumableItem,
    EffectType,
    EquipmentItem,
    RangeZone,
    Skill,
    SkillType,
    StatusEffect,
    default_config,
    default_enemy,
    default_player,
    default_skills,
)


# Базовые директории проекта
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRESETS_DIR = PROJECT_ROOT / "presets"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Путь к файлу правил по умолчанию внутри presets/
DEFAULT_RULES_PATH = PRESETS_DIR / "default_rules.json"


# ---------------------------------------------------------------------------
# Разрешение путей к пресетам
# ---------------------------------------------------------------------------

def resolve_preset_path(path: str | Path, for_write: bool = False) -> Path:
    """
    Разрешает путь к JSON-файлу пресета правил.

    Если передано голое имя файла (например, "dnd_archetypes.json" или "default_rules.json"),
    проверяет сначала буквальный путь, а затем директорию presets/<filename>.

    Args:
        path: Путь или имя файла пресета.
        for_write: Режим записи (при отсутствии файла в обоих местах
                   сохраняет по буквальному пути, если не указано иное).

    Returns:
        Разрешённый объект Path.
    """
    raw = Path(path)
    if raw.exists():
        return raw

    if raw.parent == Path("."):
        preset_candidate = PRESETS_DIR / raw.name
        if preset_candidate.exists():
            return preset_candidate
        if not for_write:
            return preset_candidate

    return raw


# ---------------------------------------------------------------------------
# Контейнер пресета правил
# ---------------------------------------------------------------------------

class RulesPreset(BaseModel):
    """
    Полный пресет правил боевого столкновения.

    Объединяет конфигурацию боя, параметры игрока и врага,
    а также список навыков, общих для обоих бойцов.

    Attributes:
        name: Название пресета (например, "Default RPG Settings").
        combat_config: Глобальные настройки боя (ходы, реген, стохастика).
        player: Характеристики и начальные навыки игрока.
        enemy: Характеристики и начальные навыки противника (по умолчанию).
        skills: Полный реестр умений, доступных в игре (словарь/список).
        enemies_pool: Опциональный пул противников для случайного выбора.
        archetypes: Опциональный список игровых архетипов (классов) для турнирной матрицы.
    """

    name: str = Field("Default Rules", description="Название пресета")
    combat_config: CombatConfig = Field(default_factory=default_config)
    player: Actor = Field(default_factory=default_player)
    enemy: Actor = Field(default_factory=default_enemy)
    skills: list[Skill] = Field(default_factory=default_skills)
    enemies_pool: list[Actor] = Field(default_factory=list, description="Пул возможных противников")
    archetypes: list[Actor] = Field(default_factory=list, description="Пул архетипов (классов) для турнира")
    player_party: list[Actor] = Field(
        default_factory=list, description="Отряд игрока (для командных боёв N×M)"
    )
    enemy_party: list[Actor] = Field(
        default_factory=list, description="Отряд противников (для командных боёв N×M)"
    )

    def build_player(self) -> Actor:
        """Возвращает нового актёра-игрока с актуальными навыками и применённой экипировкой."""
        p = self.player.model_copy(deep=True)
        if self.skills and (
            not p.skills
            or {s.name for s in p.skills} == {s.name for s in self.skills}
        ):
            p.skills = [s.model_copy(deep=True) for s in self.skills]
        p.apply_equipment()
        p.init_cooldowns()
        return p

    def build_enemy(self) -> Actor:
        """Возвращает нового актёра-врага с актуальными навыками и применённой экипировкой."""
        e = self.enemy.model_copy(deep=True)
        if self.skills and (
            not e.skills
            or {s.name for s in e.skills} == {s.name for s in self.skills}
        ):
            e.skills = [s.model_copy(deep=True) for s in self.skills]
        e.apply_equipment()
        e.init_cooldowns()
        return e

    def build_player_party(self) -> list[Actor]:
        """Возвращает отряд игрока (если player_party пуст — одиночный [build_player()])."""
        if not self.player_party:
            return [self.build_player()]
        party: list[Actor] = []
        for member in self.player_party:
            m = member.model_copy(deep=True)
            if self.skills and not m.skills:
                m.skills = [s.model_copy(deep=True) for s in self.skills]
            m.apply_equipment()
            m.init_cooldowns()
            party.append(m)
        return party

    def build_enemy_party(self) -> list[Actor]:
        """Возвращает отряд противников (если enemy_party пуст — одиночный [build_enemy()])."""
        if not self.enemy_party:
            return [self.build_enemy()]
        party: list[Actor] = []
        for member in self.enemy_party:
            m = member.model_copy(deep=True)
            if self.skills and not m.skills:
                m.skills = [s.model_copy(deep=True) for s in self.skills]
            m.apply_equipment()
            m.init_cooldowns()
            party.append(m)
        return party

    def is_party_preset(self) -> bool:
        """Возвращает True, если пресет задаёт отрядный бой (N > 1 или M > 1)."""
        return len(self.player_party) > 1 or len(self.enemy_party) > 1


# ---------------------------------------------------------------------------
# Сериализация
# ---------------------------------------------------------------------------

def save_rules(preset: RulesPreset, path: str | Path) -> None:
    """
    Сохраняет пресет правил в JSON-файл.

    Для голых имён файлов, уже существующих в presets/, автоматически
    обновляет соответствующий файл внутри presets/.

    Args:
        preset: Объект RulesPreset для сохранения.
        path: Путь или имя выходного файла.
    """
    resolved = resolve_preset_path(path, for_write=True)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with open(resolved, "w", encoding="utf-8") as f:
        f.write(preset.model_dump_json(indent=2))
        f.write("\n")


def load_rules(path: str | Path) -> RulesPreset:
    """
    Загружает пресет правил из JSON-файла.

    Автоматически проверяет буквальный путь и директорию presets/<filename>.
    Если файл не существует, генерирует дефолтный пресет и сохраняет его.

    Args:
        path: Путь или имя файла пресета.

    Returns:
        Загруженный или сгенерированный объект RulesPreset.
    """
    resolved = resolve_preset_path(path, for_write=False)
    if not resolved.exists():
        preset = build_default_preset()
        save_rules(preset, resolved)
        return preset

    with open(resolved, "r", encoding="utf-8") as f:
        data = json.load(f)

    return RulesPreset.model_validate(data)


def build_default_preset() -> RulesPreset:
    """
    Создаёт дефолтный пресет правил из моделей по умолчанию.

    Returns:
        Объект RulesPreset с заводскими настройками ARES.
    """
    skills = default_skills()

    player = default_player()
    player.skills = skills
    player.init_cooldowns()

    enemy = default_enemy()
    enemy.skills = skills
    enemy.init_cooldowns()

    return RulesPreset(
        name="default",
        combat_config=default_config(),
        player=player,
        enemy=enemy,
        skills=skills,
    )


def ensure_default_rules() -> RulesPreset:
    """
    Гарантирует наличие файла default_rules.json.

    Если файл уже существует - загружает его.
    Если нет - создаёт дефолтный пресет и сохраняет.

    Returns:
        Активный пресет правил.
    """
    return load_rules(DEFAULT_RULES_PATH)

# ---------------------------------------------------------------------------
# Авто-ребаланс (плоские статы, дайсовые формулы и универсальные ресурсы)
# ---------------------------------------------------------------------------

_TRAILING_MOD_RE = re.compile(r"([+-])\s*(\d+)\s*$")
_PLAIN_INT_RE = re.compile(r"^[+-]?\s*\d+$")


def _build_actor_context(actor: Actor) -> dict[str, int]:
    """Собирает словарь параметров актёра для валидации формул костей."""
    ctx: dict[str, int] = {
        "attack_bonus": int(getattr(actor, "attack_bonus", 3)),
        "ac": int(getattr(actor, "ac", 10)),
        "save_bonus": int(getattr(actor, "save_bonus", 2)),
        "hp": int(actor.hp),
        "max_hp": int(actor.max_hp),
        "mp": int(actor.mp),
        "max_mp": int(actor.max_mp),
        "attack": int(getattr(actor, "attack", 0)),
        "defense": int(getattr(actor, "defense", 0)),
    }
    for res_name, res_val in actor.resources.items():
        ctx.setdefault(res_name, int(res_val))
    return ctx


def _has_balanced_parens(text: str) -> bool:
    """Проверяет, что скобки в префиксе формулы закрыты (глубина == 0)."""
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _adjust_damage_formula(formula: str, delta: int, actor_context: dict[str, int]) -> str:
    """
    Корректирует аддитивный модификатор дайсовой формулы на величину delta.

    Примеры:
      - "2d10 + 4", delta=-2 -> "2d10 + 2"
      - "1d6", delta=-1 -> "1d6 - 1"
      - "2d8 + attack_bonus", delta=-2 -> "2d8 + attack_bonus - 2"

    Гарантирует, что матожидание итоговой формулы остаётся >= 1.0 и формула
    валидно исполняется через ares.dice_engine.roll_formula.
    """
    if delta == 0:
        return formula

    stripped = formula.strip()
    current_ev = estimate_formula_expected_value(stripped, actor_context)

    if delta < 0:
        max_reduction = max(0, int(math.floor(current_ev - 1.0)))
        effective_delta = -min(abs(delta), max_reduction)
    else:
        effective_delta = delta

    if effective_delta == 0:
        return formula

    if _PLAIN_INT_RE.match(stripped):
        cur_int = int(stripped.replace(" ", ""))
        candidate = str(max(1, cur_int + effective_delta))
    else:
        match = _TRAILING_MOD_RE.search(stripped)
        prefix_before = stripped[: match.start()].rstrip() if match else ""
        can_merge_trailing = (
            match is not None
            and bool(prefix_before)
            and _has_balanced_parens(prefix_before)
            and prefix_before[-1] not in "+-*/(,"
        )

        if can_merge_trailing and match is not None:
            sign = 1 if match.group(1) == "+" else -1
            cur_mod = sign * int(match.group(2))
            new_mod = cur_mod + effective_delta
            if new_mod == 0:
                candidate = prefix_before
            elif new_mod > 0:
                candidate = f"{prefix_before} + {new_mod}"
            else:
                candidate = f"{prefix_before} - {abs(new_mod)}"
        else:
            if effective_delta > 0:
                candidate = f"{stripped} + {effective_delta}"
            else:
                candidate = f"{stripped} - {abs(effective_delta)}"

    # Валидация синтаксиса и матожидания >= 1.0
    try:
        roll_formula(candidate, actor_context, random.Random(0))
        if estimate_formula_expected_value(candidate, actor_context) < 1.0:
            return formula
        return candidate
    except Exception:
        return formula


_TURN_ECONOMY_KEYS = frozenset({"action", "bonus_action", "reaction"})


def _adjust_resource_costs(
    skill: Skill,
    cost_delta: int,
    preset: RulesPreset,
    owner_actor: Actor | None = None,
) -> str | None:
    """
    Корректирует стоимость навыка в основном ресурсном пуле с защитой от порчи
    токенов экономики хода (action, bonus_action, reaction) и малых классовых пулов:
      1. Если 'mp' > 0 в resource_costs -> корректирует 'mp' (>= 0).
      2. Иначе, если есть кастомные не-AP/не-экономические пулы (willpower, stamina, slot_1..3, ki и др.) ->
         масштабирует шаг (+1/-1 при max <= 6) и ограничивает по max_resources владельца.
      3. Иначе, если используется 'action_points' -> сдвигает на +-1 в [1, max_actions_per_turn].
      4. Если затраты состоят только из токенов (action/bonus_action/reaction) -> не изменяет их.
      5. Иначе (legacy-навыки с MP) -> корректирует legacy 'mp'.
    """
    if cost_delta == 0:
        return None

    costs = skill.resource_costs
    res_max_map = (
        owner_actor.max_resources if owner_actor is not None else preset.player.max_resources
    ) or {}
    actor_res_map = (
        owner_actor.resources if owner_actor is not None else preset.player.resources
    ) or {}

    if "mp" in costs and costs["mp"] > 0:
        old_val = costs["mp"]
        new_val = max(0, old_val + cost_delta)
        costs["mp"] = new_val
        skill.cost = new_val
        return f"mp: {old_val} -> {new_val}" if new_val != old_val else None

    non_ap_keys = [
        k for k in costs if k not in ("action_points", "mp") and k not in _TURN_ECONOMY_KEYS
    ]
    if non_ap_keys:
        primary_key = max(non_ap_keys, key=lambda k: costs[k])
        old_val = costs[primary_key]
        pool_max = int(res_max_map.get(primary_key, 0))
        if 0 < pool_max <= 6:
            step = 1 if cost_delta > 0 else -1
            new_val = max(0, min(pool_max, old_val + step))
        elif pool_max > 6:
            new_val = max(0, min(pool_max, old_val + cost_delta))
        else:
            new_val = max(0, old_val + cost_delta)
        costs[primary_key] = new_val
        return f"{primary_key}: {old_val} -> {new_val}" if new_val != old_val else None

    if "action_points" in costs:
        old_val = costs["action_points"]
        max_ap = max(1, preset.combat_config.max_actions_per_turn)
        step = 1 if cost_delta > 0 else -1
        new_val = max(1, min(max_ap, old_val + step))
        costs["action_points"] = new_val
        return f"action_points: {old_val} -> {new_val}" if new_val != old_val else None

    if costs and set(costs.keys()).issubset(_TURN_ECONOMY_KEYS):
        return None

    # Fallback для бесплатных навыков без явных не-AP ключей
    if "mp" not in actor_res_map:
        custom_player_pools = [
            k for k in actor_res_map if k != "action_points" and k not in _TURN_ECONOMY_KEYS
        ]
        if custom_player_pools:
            primary_key = custom_player_pools[0]
            old_val = costs.get(primary_key, 0)
            pool_max = int(res_max_map.get(primary_key, 0))
            if 0 < pool_max <= 6:
                step = 1 if cost_delta > 0 else -1
                new_val = max(0, min(pool_max, old_val + step))
            elif pool_max > 6:
                new_val = max(0, min(pool_max, old_val + cost_delta))
            else:
                new_val = max(0, old_val + cost_delta)
            costs[primary_key] = new_val
            return f"{primary_key}: {old_val} -> {new_val}" if new_val != old_val else None
        if skill.cost == 0:
            return None

    old_val = skill.cost
    new_val = max(0, old_val + cost_delta)
    skill.cost = new_val
    if new_val > 0 or "mp" in costs:
        costs["mp"] = new_val
    return f"mp: {old_val} -> {new_val}" if new_val != old_val else None


def _sync_skill_copy(target_skills: list[Skill], updated_skill: Skill) -> None:
    """Синхронизирует обновлённый навык в списках навыков бойцов пресета."""
    for idx, s in enumerate(target_skills):
        if s.name == updated_skill.name:
            target_skills[idx] = updated_skill.model_copy(deep=True)


def _sync_actor_equipment_on_skill_patch(
    actor: Actor,
    updated_skill: Skill,
    old_formula: str | None,
) -> None:
    """
    Синхронизирует weapon_damage_formula и granted_skill в экипировке бойца,
    если они привязаны к изменённому навыку (предотвращает откат патча при apply_equipment).
    """
    owns_skill = any(s.name == updated_skill.name for s in actor.skills)
    new_formula = updated_skill.damage_formula
    for eq in actor.equipment:
        if eq.granted_skill is not None and eq.granted_skill.name == updated_skill.name:
            eq.granted_skill = updated_skill.model_copy(deep=True)
            owns_skill = True
        if owns_skill and new_formula and old_formula and eq.weapon_damage_formula:
            if "weapon" in updated_skill.tags or eq.weapon_damage_formula == old_formula:
                eq.weapon_damage_formula = new_formula


def _find_skill_context_owner(
    preset: RulesPreset,
    skill_name: str,
) -> tuple[Skill | None, dict[str, int], Actor | None]:
    """
    Находит навык по имени в пресете (skills, archetypes, enemies_pool, parties, player, enemy,
    а также в equipment.granted_skill) и возвращает (skill, actor_ctx, owner_actor).
    """
    for skill in preset.skills:
        if skill.name == skill_name:
            return skill, _build_actor_context(preset.player), preset.player

    actor_pools = [
        *preset.archetypes,
        *preset.enemies_pool,
        *preset.player_party,
        *preset.enemy_party,
        preset.player,
        preset.enemy,
    ]
    for actor_obj in actor_pools:
        for skill in actor_obj.skills:
            if skill.name == skill_name:
                return skill, _build_actor_context(actor_obj), actor_obj
        for eq in actor_obj.equipment:
            if eq.granted_skill is not None and eq.granted_skill.name == skill_name:
                return eq.granted_skill, _build_actor_context(actor_obj), actor_obj

    return None, _build_actor_context(preset.player), None


def _find_skill_and_context(
    preset: RulesPreset,
    skill_name: str,
) -> tuple[Skill | None, dict[str, int]]:
    """
    Находит навык по имени в пресете и возвращает его вместе с контекстом характеристик владельца.
    """
    skill, ctx, _ = _find_skill_context_owner(preset, skill_name)
    return skill, ctx


def apply_balance_recommendations(
    preset: RulesPreset,
    report: BalanceReport,
    apply_frozen_buffs: bool = False,
) -> tuple[RulesPreset, list[str]]:
    """
    Применяет рекомендации из отчёта СППР к текущему пресету.

    Поддерживает плоский урон, дайсовые формулы (damage_formula),
    универсальные ресурсы (mp, stamina, willpower, rage, action_points),
    кулдауны и многоархетипные пресеты (archetypes / enemies_pool).

    Args:
        preset: Текущий пресет правил.
        report: Отчёт с рекомендациями.
        apply_frozen_buffs: Если False, применяет только нерфы (пропускает
                            баффы со статусом заморозки).

    Returns:
        tuple(обновлённый клон RulesPreset, список строк-диффов изменений).
    """
    new_preset = preset.model_copy(deep=True)
    diff_log: list[str] = []

    for rec in report.recommendations:
        if not apply_frozen_buffs and "ЗАМОРОЖЕНО" in rec.reason:
            continue

        skill, actor_ctx, owner_actor = _find_skill_context_owner(new_preset, rec.skill_name)
        if skill is None:
            continue

        changes: list[str] = []

        old_dmg = skill.damage
        old_formula = skill.damage_formula
        old_cd = skill.cooldown

        # 1. Корректировка урона (формула, dice_pool или плоский урон)
        if skill.damage_formula:
            new_formula = _adjust_damage_formula(skill.damage_formula, rec.damage_delta, actor_ctx)
            if new_formula != old_formula:
                skill.damage_formula = new_formula
                if old_dmg > 0:
                    new_ev = estimate_formula_expected_value(new_formula, actor_ctx)
                    skill.damage = max(1, int(round(new_ev)))
                changes.append(f"формула '{old_formula}' -> '{new_formula}'")
        elif skill.resolution_type == "dice_pool" and rec.damage_delta != 0:
            params = dict(skill.resolution_params or {})
            dps = int(params.get("damage_per_success", 4))
            pool_sz = int(params.get("pool_size", 6))
            step = -1 if rec.damage_delta < 0 else 1
            new_dps = max(1, dps + step)
            if new_dps != dps:
                params["damage_per_success"] = new_dps
                skill.resolution_params = params
                skill.damage = max(1, new_dps * max(1, pool_sz // 2))
                changes.append(f"dice_pool damage_per_success: {dps} -> {new_dps}")
            elif step < 0 and pool_sz > 2:
                new_pool = max(2, pool_sz - 1)
                params["pool_size"] = new_pool
                skill.resolution_params = params
                skill.damage = max(1, dps * max(1, new_pool // 2))
                changes.append(f"dice_pool pool_size: {pool_sz} -> {new_pool}")
        else:
            is_auto = (skill.delivery_type == "auto" or skill.resolution_type == "auto")
            min_dmg = 1 if (old_dmg > 0 or not is_auto) else 0
            new_dmg = max(min_dmg, old_dmg + rec.damage_delta)
            if new_dmg != old_dmg:
                skill.damage = new_dmg
                changes.append(f"урон: {old_dmg} -> {skill.damage}")

        # 2. Корректировка кулдауна
        new_cd = max(0, old_cd + rec.cooldown_delta)
        if new_cd != old_cd:
            skill.cooldown = new_cd
            changes.append(f"кулдаун: {old_cd} -> {skill.cooldown}")

        # 3. Корректировка стоимости ресурсов (MP / кастомные пулы / AP)
        res_diff = _adjust_resource_costs(skill, rec.cost_delta, new_preset, owner_actor=owner_actor)
        if res_diff:
            changes.append(res_diff)

        if changes:
            # Синхронизируем копии навыка и экипировку по всем контейнерам пресета
            _sync_skill_copy(new_preset.skills, skill)
            for actor_obj in (
                new_preset.player,
                new_preset.enemy,
                *new_preset.archetypes,
                *new_preset.enemies_pool,
                *new_preset.player_party,
                *new_preset.enemy_party,
            ):
                _sync_skill_copy(actor_obj.skills, skill)
                _sync_actor_equipment_on_skill_patch(actor_obj, skill, old_formula)
            diff_log.append(f"[bold cyan]{skill.name}[/bold cyan]: " + ", ".join(changes))

    # --- Применение рекомендаций по базовым характеристикам бойцов (StatRecommendation) ---
    stat_recs = getattr(report, "stat_recommendations", None) or []
    for stat_rec in stat_recs:
        if not apply_frozen_buffs and "ЗАМОРОЖЕНО" in stat_rec.reason:
            continue

        all_containers: list[Actor] = [
            new_preset.player,
            new_preset.enemy,
            *new_preset.archetypes,
            *new_preset.enemies_pool,
            *new_preset.player_party,
            *new_preset.enemy_party,
        ]
        matched_actors = [a for a in all_containers if a.name == stat_rec.actor_name]
        if not matched_actors:
            matched_actors = [new_preset.player]

        stat_changed_desc = ""
        for target_actor in matched_actors:
            if stat_rec.stat_name == "max_hp":
                old_val = target_actor.max_hp
                new_val = max(10, int(round(old_val + stat_rec.delta)))
                if new_val != old_val:
                    target_actor.max_hp = new_val
                    target_actor.hp = new_val
                    stat_changed_desc = f"max_hp: {old_val} -> {new_val} (hp={new_val})"
            elif stat_rec.stat_name == "ac":
                old_val = target_actor.ac
                new_val = max(8, int(round(old_val + stat_rec.delta)))
                if new_val != old_val:
                    target_actor.ac = new_val
                    stat_changed_desc = f"ac: {old_val} -> {new_val}"
            elif stat_rec.stat_name == "armor_soak":
                old_val = target_actor.armor_soak
                new_val = max(0, int(round(old_val + stat_rec.delta)))
                if new_val != old_val:
                    target_actor.armor_soak = new_val
                    stat_changed_desc = f"armor_soak: {old_val} -> {new_val}"
            elif stat_rec.stat_name == "defense":
                old_val = target_actor.defense
                new_val = max(0, int(round(old_val + stat_rec.delta)))
                if new_val != old_val:
                    target_actor.defense = new_val
                    stat_changed_desc = f"defense: {old_val} -> {new_val}"
            elif stat_rec.stat_name == "resource_regen":
                non_ap_keys = [
                    k for k in target_actor.resource_regen.keys()
                    if k not in ("action", "bonus_action", "reaction", "action_points")
                ]
                if not non_ap_keys:
                    non_ap_keys = [
                        k for k in target_actor.max_resources.keys()
                        if k not in ("action", "bonus_action", "reaction", "action_points")
                    ]
                res_key = non_ap_keys[0] if non_ap_keys else "mp"
                old_val = int(target_actor.resource_regen.get(res_key, new_preset.combat_config.mp_regen if res_key == "mp" else 0))
                new_val = max(0, int(round(old_val + stat_rec.delta)))
                if new_val != old_val:
                    target_actor.resource_regen[res_key] = new_val
                    stat_changed_desc = f"resource_regen[{res_key}]: {old_val} -> {new_val}"

        if stat_changed_desc:
            diff_log.append(f"[bold yellow][STAT] {stat_rec.actor_name}[/bold yellow]: {stat_changed_desc}")

    return new_preset, diff_log


# ---------------------------------------------------------------------------
# Автоматический журнал патчей (reports/changelog.md)
# ---------------------------------------------------------------------------

_RICH_TAG_RE = re.compile(r"\[/?[a-zA-Z0-9_ #]+\]")


def _strip_rich_tags(text: str) -> str:
    """Удаляет форматирующие теги Rich для аккуратной записи в Markdown."""
    # Сохраняем инженерные теги в верхнем регистре ([STAT], [OK], [ITEM]), убирая только стили Rich
    def _repl(match: re.Match[str]) -> str:
        inner = match.group(0)[1:-1].strip().lstrip("/")
        if inner.isupper():
            return match.group(0)
        return ""
    return _RICH_TAG_RE.sub(_repl, text).strip()


def append_patch_changelog(
    preset_name: str,
    mode_label: str,
    skill_changes: list[str],
    stat_changes: list[str],
    metrics_summary: str = "",
    changelog_path: str | Path = "reports/changelog.md",
) -> str:
    """
    Дописывает структурированный Markdown-блок о применённом патче ребаланса
    в reports/changelog.md с временной меткой, сводкой метрик и списком правок.
    """
    path = Path(changelog_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = []
    if not path.exists() or path.stat().st_size == 0:
        lines.extend([
            "# Журнал патчей авто-ребаланса ARES (Changelog)",
            "",
        ])

    lines.append(f"## [{timestamp}] Пресет: {preset_name} — {mode_label}")
    lines.append("")
    if metrics_summary:
        lines.append(f"- **Метрики:** {metrics_summary}")
        lines.append("")

    if skill_changes:
        lines.append("### Изменения навыков")
        for entry in skill_changes:
            lines.append(f"- {_strip_rich_tags(entry)}")
        lines.append("")

    if stat_changes:
        lines.append("### Изменения базовых характеристик")
        for entry in stat_changes:
            lines.append(f"- {_strip_rich_tags(entry)}")
        lines.append("")

    if not skill_changes and not stat_changes:
        lines.append("- Изменений не внесено.")
        lines.append("")

    lines.append("---")
    lines.append("")

    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return str(path)


# ---------------------------------------------------------------------------
# Двусторонний конвертер Excel (.xlsx) / CSV-директория <-> RulesPreset
# ---------------------------------------------------------------------------

_CONFIG_HEADERS = ["key", "value"]
_ACTOR_HEADERS = [
    "group",
    "name",
    "hp",
    "max_hp",
    "mp",
    "max_mp",
    "attack",
    "defense",
    "ac",
    "armor_soak",
    "attack_bonus",
    "save_bonus",
    "role",
    "zone",
    "resources_json",
    "max_resources_json",
    "resource_regen_json",
]
_SKILL_HEADERS = [
    "actor_group",
    "actor_name",
    "name",
    "cost",
    "damage",
    "damage_formula",
    "heal_formula",
    "cooldown",
    "skill_type",
    "crit_chance",
    "damage_variance",
    "target_self",
    "target_scope",
    "delivery_type",
    "resolution_type",
    "resolution_params_json",
    "dc",
    "half_on_save",
    "min_range",
    "max_range",
    "ranged_in_melee_penalty",
    "threat_modifier",
    "is_reaction",
    "reaction_trigger",
    "resource_costs_json",
    "tags_json",
    "effect_name",
    "effect_type",
    "effect_value",
    "effect_duration",
]
_EQUIPMENT_HEADERS = [
    "actor_group",
    "actor_name",
    "name",
    "slot",
    "stat_modifiers_json",
    "weapon_damage_formula",
    "granted_skill_json",
]
_CONSUMABLE_HEADERS = [
    "actor_group",
    "actor_name",
    "name",
    "quantity",
    "max_quantity",
    "resource_costs_json",
    "heal_formula",
    "damage_formula",
    "effect_skill_json",
]


def _dump_json_cell(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _parse_bool_cell(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or str(val).strip() == "":
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "да", "y")


def _parse_int_cell(val: Any, default: int = 0) -> int:
    if val is None or str(val).strip() == "":
        return default
    return int(float(val))


def _parse_float_cell(val: Any, default: float = 0.0) -> float:
    if val is None or str(val).strip() == "":
        return default
    return float(val)


def _parse_str_opt(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _parse_json_cell(val: Any, default: Any) -> Any:
    if val is None:
        return default
    s = str(val).strip()
    if not s:
        return default
    return json.loads(s)


def _preset_to_tables(preset: RulesPreset) -> dict[str, tuple[list[str], list[list[Any]]]]:
    """Преобразует RulesPreset в 5 нормализованных таблиц (Config, Actors, Skills, Equipment, Consumables)."""
    cfg = preset.combat_config
    config_rows: list[list[Any]] = [
        ["name", preset.name],
        ["max_turns", cfg.max_turns],
        ["mp_regen", cfg.mp_regen],
        ["is_stochastic", cfg.is_stochastic],
        ["max_actions_per_turn", cfg.max_actions_per_turn],
        ["enable_map", cfg.enable_map],
    ]

    actor_rows: list[list[Any]] = []
    skill_rows: list[list[Any]] = []
    equip_rows: list[list[Any]] = []
    cons_rows: list[list[Any]] = []

    def _skill_to_row(a_group: str, a_name: str, s: Skill) -> list[Any]:
        eff = s.applied_effect
        return [
            a_group,
            a_name,
            s.name,
            s.cost,
            s.damage,
            s.damage_formula or "",
            s.heal_formula or "",
            s.cooldown,
            s.skill_type.value if isinstance(s.skill_type, SkillType) else str(s.skill_type),
            s.crit_chance,
            s.damage_variance,
            s.target_self,
            s.target_scope,
            s.delivery_type,
            s.resolution_type or "",
            _dump_json_cell(s.resolution_params),
            s.dc,
            s.half_on_save,
            s.min_range.value if isinstance(s.min_range, RangeZone) else str(s.min_range),
            s.max_range.value if isinstance(s.max_range, RangeZone) else str(s.max_range),
            s.ranged_in_melee_penalty,
            s.threat_modifier,
            s.is_reaction,
            s.reaction_trigger or "",
            _dump_json_cell(s.resource_costs),
            _dump_json_cell(s.tags),
            eff.name if eff else "",
            (eff.effect_type.value if isinstance(eff.effect_type, EffectType) else str(eff.effect_type)) if eff else "",
            eff.value if eff else "",
            eff.duration if eff else "",
        ]

    # Общие навыки пресета (preset.skills)
    for shared_skill in preset.skills:
        skill_rows.append(_skill_to_row("shared", "", shared_skill))

    grouped_actors: list[tuple[str, list[Actor]]] = [
        ("player", [preset.player]),
        ("enemy", [preset.enemy]),
        ("archetypes", list(preset.archetypes)),
        ("enemies_pool", list(preset.enemies_pool)),
        ("player_party", list(preset.player_party)),
        ("enemy_party", list(preset.enemy_party)),
    ]

    for group_name, actors in grouped_actors:
        for actor in actors:
            actor_rows.append([
                group_name,
                actor.name,
                actor.hp,
                actor.max_hp,
                actor.mp,
                actor.max_mp,
                actor.attack,
                actor.defense,
                actor.ac,
                actor.armor_soak,
                actor.attack_bonus,
                actor.save_bonus,
                actor.role or "",
                actor.zone.value if isinstance(actor.zone, RangeZone) else str(actor.zone),
                _dump_json_cell(actor.resources),
                _dump_json_cell(actor.max_resources),
                _dump_json_cell(actor.resource_regen),
            ])
            for s in actor.skills:
                skill_rows.append(_skill_to_row(group_name, actor.name, s))
            for eq in actor.equipment:
                equip_rows.append([
                    group_name,
                    actor.name,
                    eq.name,
                    eq.slot,
                    _dump_json_cell(eq.stat_modifiers),
                    eq.weapon_damage_formula or "",
                    _dump_json_cell(eq.granted_skill.model_dump(mode="json")) if eq.granted_skill else "",
                ])
            for item in actor.inventory:
                cons_rows.append([
                    group_name,
                    actor.name,
                    item.name,
                    item.quantity,
                    item.max_quantity,
                    _dump_json_cell(item.resource_costs),
                    item.effect_skill.heal_formula or "",
                    item.effect_skill.damage_formula or "",
                    _dump_json_cell(item.effect_skill.model_dump(mode="json")),
                ])

    return {
        "Config": (_CONFIG_HEADERS, config_rows),
        "Actors": (_ACTOR_HEADERS, actor_rows),
        "Skills": (_SKILL_HEADERS, skill_rows),
        "Equipment": (_EQUIPMENT_HEADERS, equip_rows),
        "Consumables": (_CONSUMABLE_HEADERS, cons_rows),
    }


def _tables_to_preset(tables: dict[str, list[dict[str, Any]]]) -> RulesPreset:
    """Восстанавливает и валидирует RulesPreset из словаря табличных строк."""
    cfg_map: dict[str, Any] = {}
    for row in tables.get("Config", []):
        k = _parse_str_opt(row.get("key"))
        if k:
            cfg_map[k] = row.get("value")

    preset_name = _parse_str_opt(cfg_map.get("name")) or "Imported Rules"
    combat_config = CombatConfig(
        max_turns=_parse_int_cell(cfg_map.get("max_turns"), 50),
        mp_regen=_parse_int_cell(cfg_map.get("mp_regen"), 5),
        is_stochastic=_parse_bool_cell(cfg_map.get("is_stochastic"), True),
        max_actions_per_turn=_parse_int_cell(cfg_map.get("max_actions_per_turn"), 1),
        enable_map=_parse_bool_cell(cfg_map.get("enable_map"), False),
    )

    # Собираем навыки по ключу (actor_group, actor_name)
    skills_by_owner: dict[tuple[str, str], list[Skill]] = {}
    for row in tables.get("Skills", []):
        s_name = _parse_str_opt(row.get("name"))
        if not s_name:
            continue
        owner = (str(row.get("actor_group") or "").strip(), str(row.get("actor_name") or "").strip())

        eff_type_str = _parse_str_opt(row.get("effect_type"))
        applied_effect = None
        if eff_type_str:
            eff_name = _parse_str_opt(row.get("effect_name")) or s_name
            applied_effect = StatusEffect(
                name=eff_name,
                effect_type=EffectType(eff_type_str),
                value=_parse_int_cell(row.get("effect_value"), 0),
                duration=max(1, _parse_int_cell(row.get("effect_duration"), 1)),
            )

        skill_obj = Skill(
            name=s_name,
            cost=_parse_int_cell(row.get("cost"), 0),
            damage=_parse_int_cell(row.get("damage"), 0),
            damage_formula=_parse_str_opt(row.get("damage_formula")),
            heal_formula=_parse_str_opt(row.get("heal_formula")),
            cooldown=_parse_int_cell(row.get("cooldown"), 0),
            skill_type=SkillType(_parse_str_opt(row.get("skill_type")) or SkillType.PHYSICAL.value),
            crit_chance=_parse_float_cell(row.get("crit_chance"), 0.10),
            damage_variance=_parse_float_cell(row.get("damage_variance"), 0.15),
            applied_effect=applied_effect,
            target_self=_parse_bool_cell(row.get("target_self"), False),
            target_scope=_parse_str_opt(row.get("target_scope")) or "single_enemy",  # type: ignore[arg-type]
            delivery_type=_parse_str_opt(row.get("delivery_type")) or "attack_roll",
            resolution_type=_parse_str_opt(row.get("resolution_type")),
            resolution_params=_parse_json_cell(row.get("resolution_params_json"), {}),
            dc=_parse_int_cell(row.get("dc"), 13),
            half_on_save=_parse_bool_cell(row.get("half_on_save"), True),
            min_range=RangeZone(_parse_str_opt(row.get("min_range")) or RangeZone.MELEE.value),
            max_range=RangeZone(_parse_str_opt(row.get("max_range")) or RangeZone.RANGED.value),
            ranged_in_melee_penalty=_parse_bool_cell(row.get("ranged_in_melee_penalty"), False),
            threat_modifier=_parse_float_cell(row.get("threat_modifier"), 1.0),
            is_reaction=_parse_bool_cell(row.get("is_reaction"), False),
            reaction_trigger=_parse_str_opt(row.get("reaction_trigger")),  # type: ignore[arg-type]
            resource_costs=_parse_json_cell(row.get("resource_costs_json"), {}),
            tags=_parse_json_cell(row.get("tags_json"), []),
        )
        skills_by_owner.setdefault(owner, []).append(skill_obj)

    # Собираем экипировку по ключу (actor_group, actor_name)
    equip_by_owner: dict[tuple[str, str], list[EquipmentItem]] = {}
    for row in tables.get("Equipment", []):
        eq_name = _parse_str_opt(row.get("name"))
        if not eq_name:
            continue
        owner = (str(row.get("actor_group") or "").strip(), str(row.get("actor_name") or "").strip())
        granted_raw = _parse_json_cell(row.get("granted_skill_json"), None)
        granted_skill = Skill.model_validate(granted_raw) if isinstance(granted_raw, dict) else None
        eq_obj = EquipmentItem(
            name=eq_name,
            slot=_parse_str_opt(row.get("slot")) or "accessory",  # type: ignore[arg-type]
            stat_modifiers=_parse_json_cell(row.get("stat_modifiers_json"), {}),
            weapon_damage_formula=_parse_str_opt(row.get("weapon_damage_formula")),
            granted_skill=granted_skill,
        )
        equip_by_owner.setdefault(owner, []).append(eq_obj)

    # Собираем расходники по ключу (actor_group, actor_name)
    cons_by_owner: dict[tuple[str, str], list[ConsumableItem]] = {}
    for row in tables.get("Consumables", []):
        c_name = _parse_str_opt(row.get("name"))
        if not c_name:
            continue
        owner = (str(row.get("actor_group") or "").strip(), str(row.get("actor_name") or "").strip())
        res_costs = _parse_json_cell(row.get("resource_costs_json"), {})
        heal_f = _parse_str_opt(row.get("heal_formula"))
        dmg_f = _parse_str_opt(row.get("damage_formula"))
        eff_raw = _parse_json_cell(row.get("effect_skill_json"), None)

        if isinstance(eff_raw, dict):
            eff_skill = Skill.model_validate(eff_raw)
            if heal_f != eff_skill.heal_formula or dmg_f != eff_skill.damage_formula:
                eff_skill = eff_skill.model_copy(update={"heal_formula": heal_f, "damage_formula": dmg_f})
        else:
            is_heal = bool(heal_f and not dmg_f)
            eff_skill = Skill(
                name=c_name,
                damage=0,
                damage_formula=dmg_f,
                heal_formula=heal_f,
                target_self=is_heal,
                target_scope="self" if is_heal else "single_enemy",
                delivery_type="auto" if is_heal else "attack_roll",
                resolution_type="auto" if is_heal else "d20_over",
                resource_costs=res_costs,
                tags=["consumable", "heal"] if is_heal else ["consumable"],
            )

        qty = _parse_int_cell(row.get("quantity"), 1)
        max_qty = max(1, _parse_int_cell(row.get("max_quantity"), max(1, qty)))
        cons_by_owner.setdefault(owner, []).append(
            ConsumableItem(
                name=c_name,
                quantity=qty,
                max_quantity=max_qty,
                resource_costs=res_costs,
                effect_skill=eff_skill,
            )
        )

    # Собираем актёров по группам
    groups: dict[str, list[Actor]] = {
        "player": [],
        "enemy": [],
        "archetypes": [],
        "enemies_pool": [],
        "player_party": [],
        "enemy_party": [],
    }
    for row in tables.get("Actors", []):
        a_name = _parse_str_opt(row.get("name"))
        group = _parse_str_opt(row.get("group")) or "archetypes"
        if not a_name:
            continue
        owner_key = (group, a_name)
        actor_obj = Actor(
            name=a_name,
            hp=max(1, _parse_int_cell(row.get("hp"), 100)),
            max_hp=max(1, _parse_int_cell(row.get("max_hp"), 100)),
            mp=max(0, _parse_int_cell(row.get("mp"), 0)),
            max_mp=max(0, _parse_int_cell(row.get("max_mp"), 0)),
            attack=max(0, _parse_int_cell(row.get("attack"), 0)),
            defense=max(0, _parse_int_cell(row.get("defense"), 0)),
            ac=max(0, _parse_int_cell(row.get("ac"), 10)),
            armor_soak=max(0, _parse_int_cell(row.get("armor_soak"), 0)),
            attack_bonus=_parse_int_cell(row.get("attack_bonus"), 3),
            save_bonus=_parse_int_cell(row.get("save_bonus"), 2),
            role=_parse_str_opt(row.get("role")),  # type: ignore[arg-type]
            zone=RangeZone(_parse_str_opt(row.get("zone")) or RangeZone.MELEE.value),
            resources=_parse_json_cell(row.get("resources_json"), {}),
            max_resources=_parse_json_cell(row.get("max_resources_json"), {}),
            resource_regen=_parse_json_cell(row.get("resource_regen_json"), {}),
            skills=list(skills_by_owner.get(owner_key, [])),
            equipment=list(equip_by_owner.get(owner_key, [])),
            inventory=list(cons_by_owner.get(owner_key, [])),
        )
        groups.setdefault(group, []).append(actor_obj)

    shared_skills = list(skills_by_owner.get(("shared", ""), []))
    player_actor = (
        groups["player"][0]
        if groups["player"]
        else (groups["archetypes"][0] if groups["archetypes"] else default_player())
    )
    enemy_actor = (
        groups["enemy"][0]
        if groups["enemy"]
        else (groups["archetypes"][-1] if groups["archetypes"] else default_enemy())
    )

    return RulesPreset(
        name=preset_name,
        combat_config=combat_config,
        player=player_actor,
        enemy=enemy_actor,
        skills=shared_skills,
        enemies_pool=groups["enemies_pool"],
        archetypes=groups["archetypes"],
        player_party=groups["player_party"],
        enemy_party=groups["enemy_party"],
    )


def export_preset_to_excel(preset: RulesPreset, xlsx_path: str | Path) -> str:
    """
    Выгружает RulesPreset в книгу Excel (.xlsx) с листами:
    Config, Actors, Skills, Equipment, Consumables.
    """
    import openpyxl

    out_path = Path(xlsx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    # Удаляем стандартный пустой лист
    default_ws = wb.active
    if default_ws is not None:
        wb.remove(default_ws)

    tables = _preset_to_tables(preset)
    for sheet_name, (headers, rows) in tables.items():
        ws = wb.create_sheet(title=sheet_name)
        ws.append(headers)
        for row in rows:
            ws.append(row)

    wb.save(out_path)
    return str(out_path)


def import_preset_from_excel(xlsx_path: str | Path) -> RulesPreset:
    """Читает книгу Excel (.xlsx) и восстанавливает валидированный RulesPreset."""
    import openpyxl

    in_path = Path(xlsx_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Файл Excel не найден: {in_path}")

    wb = openpyxl.load_workbook(in_path, data_only=True)
    tables: dict[str, list[dict[str, Any]]] = {}

    for sheet_name in ("Config", "Actors", "Skills", "Equipment", "Consumables"):
        if sheet_name not in wb.sheetnames:
            tables[sheet_name] = []
            continue
        ws = wb[sheet_name]
        rows_iter = list(ws.iter_rows(values_only=True))
        if not rows_iter:
            tables[sheet_name] = []
            continue
        headers = [str(h).strip() if h is not None else "" for h in rows_iter[0]]
        records: list[dict[str, Any]] = []
        for raw_row in rows_iter[1:]:
            if all(cell is None or str(cell).strip() == "" for cell in raw_row):
                continue
            record = {headers[i]: (raw_row[i] if i < len(raw_row) else None) for i in range(len(headers)) if headers[i]}
            records.append(record)
        tables[sheet_name] = records

    wb.close()
    return _tables_to_preset(tables)


def export_preset_to_csv_dir(preset: RulesPreset, dir_path: str | Path) -> str:
    """
    Выгружает RulesPreset в директорию с CSV-файлами:
    config.csv, actors.csv, skills.csv, equipment.csv, consumables.csv.
    """
    out_dir = Path(dir_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = _preset_to_tables(preset)
    file_map = {
        "Config": "config.csv",
        "Actors": "actors.csv",
        "Skills": "skills.csv",
        "Equipment": "equipment.csv",
        "Consumables": "consumables.csv",
    }

    for sheet_name, filename in file_map.items():
        headers, rows = tables[sheet_name]
        csv_file = out_dir / filename
        with open(csv_file, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)

    return str(out_dir)


def import_preset_from_csv_dir(dir_path: str | Path) -> RulesPreset:
    """Читает директорию с CSV-таблицами и восстанавливает валидированный RulesPreset."""
    in_dir = Path(dir_path)
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Директория CSV не найдена: {in_dir}")

    file_map = {
        "Config": "config.csv",
        "Actors": "actors.csv",
        "Skills": "skills.csv",
        "Equipment": "equipment.csv",
        "Consumables": "consumables.csv",
    }

    tables: dict[str, list[dict[str, Any]]] = {}
    for sheet_name, filename in file_map.items():
        csv_file = in_dir / filename
        if not csv_file.exists():
            tables[sheet_name] = []
            continue
        with open(csv_file, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            tables[sheet_name] = [dict(row) for row in reader]

    return _tables_to_preset(tables)
