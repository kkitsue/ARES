"""
rules_manager.py — Модуль управления JSON-пресетами правил ARES.

Обеспечивает:
  - Модель RulesPreset (Pydantic v2): контейнер для CombatConfig,
    Actor (player/enemy) и списка Skill.
  - Функции load_rules / save_rules для сериализации пресетов.
  - Генерацию и сохранение файла default_rules.json при первом запуске.
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

from pydantic import BaseModel, Field

from ares.dice_engine import estimate_formula_expected_value, roll_formula
from ares.models import (
    Actor,
    BalanceReport,
    CombatConfig,
    Skill,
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


def _adjust_resource_costs(
    skill: Skill,
    cost_delta: int,
    preset: RulesPreset,
) -> str | None:
    """
    Корректирует стоимость навыка в основном ресурсном пуле:
      1. Если 'mp' > 0 в resource_costs -> корректирует 'mp' (>= 0).
      2. Иначе, если есть кастомные не-AP пулы (willpower, stamina и др.) ->
         корректирует основной не-AP пул (>= 0).
      3. Иначе, если единственный ресурс — 'action_points' -> ограничивает
         в диапазоне [1, preset.combat_config.max_actions_per_turn].
      4. Иначе (legacy 0-MP навыки) -> корректирует legacy 'mp' (или первый
         не-AP пул игрока при отсутствии 'mp').
    """
    if cost_delta == 0:
        return None

    costs = skill.resource_costs

    if "mp" in costs and costs["mp"] > 0:
        old_val = costs["mp"]
        new_val = max(0, old_val + cost_delta)
        costs["mp"] = new_val
        skill.cost = new_val
        return f"mp: {old_val} -> {new_val}" if new_val != old_val else None

    non_ap_keys = [k for k in costs if k not in ("action_points", "mp")]
    if non_ap_keys:
        primary_key = max(non_ap_keys, key=lambda k: costs[k])
        old_val = costs[primary_key]
        new_val = max(0, old_val + cost_delta)
        costs[primary_key] = new_val
        return f"{primary_key}: {old_val} -> {new_val}" if new_val != old_val else None

    if set(costs.keys()) == {"action_points"}:
        old_val = costs["action_points"]
        max_ap = max(1, preset.combat_config.max_actions_per_turn)
        new_val = max(1, min(max_ap, old_val + cost_delta))
        costs["action_points"] = new_val
        return f"action_points: {old_val} -> {new_val}" if new_val != old_val else None

    # Fallback для бесплатных навыков без явных не-AP ключей
    player_res = preset.player.resources
    if "mp" not in player_res:
        custom_player_pools = [k for k in player_res if k != "action_points"]
        if custom_player_pools:
            primary_key = custom_player_pools[0]
            old_val = costs.get(primary_key, 0)
            new_val = max(0, old_val + cost_delta)
            costs[primary_key] = new_val
            return f"{primary_key}: {old_val} -> {new_val}" if new_val != old_val else None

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


def _find_skill_and_context(
    preset: RulesPreset,
    skill_name: str,
) -> tuple[Skill | None, dict[str, int]]:
    """
    Находит навык по имени в пресете (skills, archetypes, enemies_pool, player, enemy)
    и возвращает его вместе с контекстом характеристик владельца.
    """
    for skill in preset.skills:
        if skill.name == skill_name:
            return skill, _build_actor_context(preset.player)

    for arch in preset.archetypes:
        for skill in arch.skills:
            if skill.name == skill_name:
                return skill, _build_actor_context(arch)

    for enemy in preset.enemies_pool:
        for skill in enemy.skills:
            if skill.name == skill_name:
                return skill, _build_actor_context(enemy)

    for skill in preset.player.skills:
        if skill.name == skill_name:
            return skill, _build_actor_context(preset.player)

    for skill in preset.enemy.skills:
        if skill.name == skill_name:
            return skill, _build_actor_context(preset.enemy)

    return None, _build_actor_context(preset.player)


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

        skill, actor_ctx = _find_skill_and_context(new_preset, rec.skill_name)
        if skill is None:
            continue

        changes: list[str] = []

        old_dmg = skill.damage
        old_formula = skill.damage_formula
        old_cd = skill.cooldown

        # 1. Корректировка урона (формула или плоский урон)
        if skill.damage_formula:
            new_formula = _adjust_damage_formula(skill.damage_formula, rec.damage_delta, actor_ctx)
            if new_formula != old_formula:
                skill.damage_formula = new_formula
                if old_dmg > 0:
                    new_ev = estimate_formula_expected_value(new_formula, actor_ctx)
                    skill.damage = max(1, int(round(new_ev)))
                changes.append(f"формула '{old_formula}' -> '{new_formula}'")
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
        res_diff = _adjust_resource_costs(skill, rec.cost_delta, new_preset)
        if res_diff:
            changes.append(res_diff)

        if changes:
            # Синхронизируем копии навыка по всем контейнерам пресета
            _sync_skill_copy(new_preset.skills, skill)
            _sync_skill_copy(new_preset.player.skills, skill)
            _sync_skill_copy(new_preset.enemy.skills, skill)
            for arch in new_preset.archetypes:
                _sync_skill_copy(arch.skills, skill)
            for enemy in new_preset.enemies_pool:
                _sync_skill_copy(enemy.skills, skill)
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
