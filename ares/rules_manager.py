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
from pathlib import Path

from pydantic import BaseModel, Field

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
    """

    name: str = Field("Default Rules", description="Название пресета")
    combat_config: CombatConfig = Field(default_factory=default_config)
    player: Actor = Field(default_factory=default_player)
    enemy: Actor = Field(default_factory=default_enemy)
    skills: list[Skill] = Field(default_factory=default_skills)
    enemies_pool: list[Actor] = Field(default_factory=list, description="Пул возможных противников")

    def build_player(self) -> Actor:
        """Возвращает нового актёра-игрока с актуальными навыками."""
        p = self.player.model_copy(deep=True)
        if self.skills:
            p.skills = [s.model_copy(deep=True) for s in self.skills]
        p.init_cooldowns()
        return p

    def build_enemy(self) -> Actor:
        """Возвращает нового актёра-врага с актуальными навыками."""
        e = self.enemy.model_copy(deep=True)
        if self.skills:
            e.skills = [s.model_copy(deep=True) for s in self.skills]
        e.init_cooldowns()
        return e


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
# Авто-ребаланс
# ---------------------------------------------------------------------------

def apply_balance_recommendations(
    preset: RulesPreset,
    report: BalanceReport,
    apply_frozen_buffs: bool = False
) -> tuple[RulesPreset, list[str]]:
    """
    Применяет рекомендации из отчёта СППР к текущему пресету.

    Args:
        preset: Текущий пресет правил.
        report: Отчёт с рекомендациями.
        apply_frozen_buffs: Если False, применяет только нерфы (пропускает
                            баффы со статусом заморозки).

    Returns:
        tuple(обновлённый клон RulesPreset, список строк-диффов изменений).
    """
    new_preset = preset.model_copy(deep=True)
    diff_log = []

    for rec in report.recommendations:
        # Проверяем, нужно ли применять эту рекомендацию
        if not apply_frozen_buffs and "ЗАМОРОЖЕНО" in rec.reason:
            continue

        # Ищем навык в пресете
        skill_idx = next((i for i, s in enumerate(new_preset.skills) if s.name == rec.skill_name), None)
        if skill_idx is None:
            continue

        skill = new_preset.skills[skill_idx]

        # Сохраняем старые значения для диффа
        old_dmg = skill.damage
        old_cd = skill.cooldown
        old_cost = skill.cost

        # Применяем дельты
        new_dmg = skill.damage + rec.damage_delta
        # Если навык был атакующим (урон > 0 или не auto), clamp 1, иначе 0
        is_auto = (skill.delivery_type == "auto" or skill.resolution_type == "auto")
        min_dmg = 1 if (old_dmg > 0 or not is_auto) else 0
        skill.damage = max(min_dmg, new_dmg)

        skill.cooldown = max(0, skill.cooldown + rec.cooldown_delta)
        skill.cost = max(0, skill.cost + rec.cost_delta)
        if "mp" in skill.resource_costs or skill.cost > 0:
            skill.resource_costs["mp"] = skill.cost

        # Формируем строку диффа
        diff_str = f"[bold cyan]{skill.name}[/bold cyan]: "
        changes = []
        if old_dmg != skill.damage:
            changes.append(f"Урон ({old_dmg} -> {skill.damage})")
        if old_cd != skill.cooldown:
            changes.append(f"Кулдаун ({old_cd} -> {skill.cooldown})")
        if old_cost != skill.cost:
            changes.append(f"Стоимость ({old_cost} -> {skill.cost})")

        if changes:
            diff_str += ", ".join(changes)
            diff_log.append(diff_str)

    return new_preset, diff_log
