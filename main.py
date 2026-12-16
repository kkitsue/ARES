"""
main.py — Интерактивный терминальный интерфейс ARES на библиотеке Rich.

Точка входа приложения. Поддерживает CLI-флаги:
  --reliability    Запуск оценки надёжности ПО по ГОСТ 34.602-2020 (Миллс / Коркорэн) и выход.
  --preset <path>  Предварительная загрузка указанного JSON-пресета правил при старте.

Интерактивный рабочий процесс (5 шагов):
  1. Загрузить пресет правил (JSON).
  2. Запустить симуляцию (Стресс-тест / Турнир классов).
  3. Отчёт СППР и экспорт результатов.
  4. Сценарный анализ «Что, если?».
  5. Авто-ребаланс (Пошаговый / Closed-Loop оптимизация).
  0. Выход.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path
from typing import Any

from rich import box
from rich.align import Align
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.prompt import IntPrompt, Prompt
from rich.table import Table

from ares.models import (
    Actor,
    BalanceReport,
    Skill,
)
from ares.rules_manager import (
    DEFAULT_RULES_PATH,
    PRESETS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    RulesPreset,
    append_patch_changelog,
    apply_balance_recommendations,
    ensure_default_rules,
    export_preset_to_csv_dir,
    export_preset_to_excel,
    import_preset_from_csv_dir,
    import_preset_from_excel,
    load_rules,
    resolve_preset_path,
    save_rules,
)

# Консоль Rich
console = Console()

# Глобальное состояние текущей сессии
_current_report: BalanceReport | None = None
_current_preset: RulesPreset | None = None
_current_preset_path: Path = DEFAULT_RULES_PATH


# =========================================================================
# Вспомогательные утилиты путей и форматирования
# =========================================================================

def _get_reports_dir() -> Path:
    """Возвращает директорию reports/, если она существует, иначе корень проекта."""
    return REPORTS_DIR if REPORTS_DIR.exists() else Path(__file__).resolve().parent


def _format_resources(preset: RulesPreset) -> str:
    """Форматирует пулы ресурсов игрока (например, 'action_points=3, mp=30')."""
    res_map = preset.player.max_resources or preset.player.resources
    if not res_map:
        return "нет"
    return ", ".join(f"{name}={val}" for name, val in res_map.items())


def _format_skill_damage(skill: Skill) -> str:
    """Возвращает строку урона или лечения навыка с учётом damage_formula / heal_formula."""
    if skill.damage_formula:
        return f"{skill.damage_formula} (баз. {skill.damage})"
    if getattr(skill, "heal_formula", None):
        return f"[HEAL] {skill.heal_formula}"
    return str(skill.damage)


def _format_skill_costs(skill: Skill) -> str:
    """Возвращает строку затрат ресурсов навыка."""
    if skill.resource_costs:
        return ", ".join(f"{k}:{v}" for k, v in skill.resource_costs.items())
    return str(skill.cost)


def _format_equipment_summary(actor: Actor) -> str:
    """Форматирует экипированные предметы по слотам (weapon, armor, accessory)."""
    equipment = getattr(actor, "equipment", None) or []
    if not equipment:
        return "—"
    slot_order = ("weapon", "armor", "accessory")
    parts: list[str] = []
    for slot in slot_order:
        items = [it.name for it in equipment if it.slot == slot]
        if items:
            parts.append(f"{slot}: {', '.join(items)}")
    return " | ".join(parts) if parts else "—"


def _format_inventory_summary(actor: Actor) -> str:
    """Форматирует список боевых расходников с количеством зарядов (например, 'Зелье x2')."""
    inventory = getattr(actor, "inventory", None) or []
    if not inventory:
        return "—"
    return ", ".join(f"{it.name} x{it.quantity}" for it in inventory)


def _build_archetypes_summary_table(
    preset: RulesPreset,
    title: str = "Сводка архетипов, экипировки и расходников",
) -> Table | None:
    """Строит сводную таблицу Rich по архетипам пресета с итоговыми HP/AC/Soak и снаряжением."""
    actors: list[Actor] = list(getattr(preset, "archetypes", None) or [])
    if not actors:
        has_gear = bool(getattr(preset.player, "equipment", None) or getattr(preset.player, "inventory", None))
        if not has_gear and not preset.enemies_pool:
            return None
        actors = [preset.player]

    tbl = Table(
        title=f"[bold]{title}[/bold]",
        box=box.ROUNDED,
        border_style="cyan",
        show_lines=False,
    )
    tbl.add_column("#", style="bold cyan", justify="right")
    tbl.add_column("Архетип", style="bold")
    tbl.add_column("HP / AC / Soak", justify="center")
    tbl.add_column("Экипировка (слоты)", style="white")
    tbl.add_column("Расходники", style="yellow")

    for idx, raw_actor in enumerate(actors, start=1):
        preview = raw_actor.model_copy(deep=True)
        preview.apply_equipment()
        stats_str = f"{preview.max_hp} / {preview.ac} / {preview.armor_soak}"
        tbl.add_row(
            str(idx),
            preview.name,
            stats_str,
            _format_equipment_summary(raw_actor),
            _format_inventory_summary(raw_actor),
        )
    return tbl


def _discover_preset_files() -> list[Path]:
    """Сканирует presets/ (или корень проекта) в поисках доступных JSON-пресетов."""
    scan_dir = PRESETS_DIR if PRESETS_DIR.exists() else Path(__file__).resolve().parent
    return sorted(scan_dir.glob("*.json"), key=lambda p: p.name.lower())


def _peek_preset_name(path: Path) -> str:
    """Быстро извлекает название пресета из JSON-файла без полной валидации."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("name"):
            return str(data["name"])
    except Exception:
        pass
    return "—"


# =========================================================================
# ASCII-баннер, строка статуса и главное меню
# =========================================================================

BANNER = r"""
[bold cyan]
     █████╗ ██████╗ ███████╗███████╗
    ██╔══██╗██╔══██╗██╔════╝██╔════╝
    ███████║██████╔╝█████╗  ███████╗
    ██╔══██║██╔══██╗██╔══╝  ╚════██║
    ██║  ██║██║  ██║███████╗███████║
    ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝╚══════╝
[/bold cyan]
[bold white]  Adversarial Roleplaying Equilibrium System[/bold white]
[dim]  Универсальная СППР для балансировки боевых систем RPG[/dim]
"""


def show_banner() -> None:
    """Отображает стилизованный ASCII-баннер ARES."""
    console.print(
        Panel(
            Align.center(BANNER),
            border_style="bright_cyan",
            box=box.DOUBLE_EDGE,
            padding=(0, 2),
        )
    )


def show_status_header() -> None:
    """Отображает универсальную статусную панель активного пресета над главным меню."""
    if _current_preset is None:
        console.print(
            Panel(
                "[yellow][WARN] Пресет правил не загружен.[/yellow]",
                border_style="yellow",
                box=box.ROUNDED,
            )
        )
        return

    active_skills = _current_preset.skills or _current_preset.player.skills
    meta_parts: list[str] = []

    if getattr(_current_preset, "archetypes", None):
        meta_parts.append(f"Архетипов: [bold]{len(_current_preset.archetypes)}[/bold]")
    elif _current_preset.enemies_pool:
        meta_parts.append(
            f"Архетип: [bold]{_current_preset.player.name}[/bold] "
            f"(пул: {len(_current_preset.enemies_pool)})"
        )
    meta_parts.append(f"Навыков: {len(active_skills)}")

    max_ap = getattr(_current_preset.combat_config, "max_actions_per_turn", 1)
    if max_ap > 1:
        meta_parts.append(f"[bold yellow]ОД за ход: {max_ap}[/bold yellow]")
    if getattr(_current_preset.combat_config, "enable_map", False):
        meta_parts.append("[bold magenta]MAP: вкл.[/bold magenta]")

    meta_parts.append(f"Ресурсы: [cyan]{_format_resources(_current_preset)}[/cyan]")
    cpu_workers = min(os.cpu_count() or 4, 8)
    meta_parts.append(f"Воркеры: [bold blue]SubprocVecEnv ×{cpu_workers}[/bold blue]")

    # Краткая сводка по архетипам, экипировке и расходникам в шапке состояния
    summary_lines: list[str] = []
    archetypes_list = list(getattr(_current_preset, "archetypes", None) or [])
    if archetypes_list:
        summary_lines.append("[bold]Архетипы и снаряжение:[/bold]")
        for raw_arch in archetypes_list:
            arch = raw_arch.model_copy(deep=True)
            arch.apply_equipment()
            eq_str = _format_equipment_summary(raw_arch)
            inv_str = _format_inventory_summary(raw_arch)
            summary_lines.append(
                f"  [dim]•[/dim] [bold]{arch.name}[/bold] "
                f"(HP {arch.max_hp} / AC {arch.ac} / Soak {arch.armor_soak}) | "
                f"Экип.: [dim]{eq_str}[/dim] | Расх.: [yellow]{inv_str}[/yellow]"
            )
    else:
        p_preview = _current_preset.build_player()
        if p_preview.equipment or p_preview.inventory:
            summary_lines.append(
                f"  [bold]{p_preview.name}[/bold] "
                f"(HP {p_preview.max_hp} / AC {p_preview.ac} / Soak {p_preview.armor_soak}) | "
                f"Экип.: [dim]{_format_equipment_summary(_current_preset.player)}[/dim] | "
                f"Расх.: [yellow]{_format_inventory_summary(_current_preset.player)}[/yellow]"
            )

    report_badge = (
        "[green][Отчёт готов][/green]"
        if _current_report is not None
        else "[dim][Отчёт не сформирован][/dim]"
    )

    body = (
        f"[bold green]Активный пресет:[/bold green] [cyan]{_current_preset.name}[/cyan] "
        f"| Файл: [dim]{_current_preset_path.name}[/dim] | {report_badge}\n"
        + " | ".join(meta_parts)
    )
    if summary_lines:
        body += "\n" + "\n".join(summary_lines)

    console.print(
        Panel(
            body,
            border_style="green",
            box=box.ROUNDED,
        )
    )


def show_menu() -> str:
    """
    Отображает 5-шаговое главное меню и возвращает выбор пользователя.

    Returns:
        Строка с номером выбранного пункта ("0".."5").
    """
    menu_table = Table(
        title="[bold]ГЛАВНОЕ МЕНЮ[/bold]",
        box=box.ROUNDED,
        border_style="green",
        padding=(0, 2),
    )
    menu_table.add_column("№", style="bold green", justify="right")
    menu_table.add_column("Действие")
    menu_table.add_row("1", "Загрузить пресет правил (JSON)")
    menu_table.add_row("2", "Запустить симуляцию (Стресс-тест / Турнир классов)")
    menu_table.add_row("3", "Отчёт СППР и экспорт результатов")
    menu_table.add_row("4", "Сценарный анализ «Что, если?»")
    menu_table.add_row("5", "Авто-ребаланс (Пошаговый / Closed-Loop оптимизация)")
    menu_table.add_row("[red]0[/red]", "[red]Выход[/red]")
    console.print(menu_table)

    return Prompt.ask(
        "[bold yellow]Выберите действие[/bold yellow]",
        choices=["0", "1", "2", "3", "4", "5"],
        default="0",
    )


# =========================================================================
# 1. Загрузка пресета правил (JSON)
# =========================================================================

def load_rules_interactive() -> bool:
    """
    Сканирует директорию presets/ (или корень проекта), отображает нумерованный
    список доступных пресетов и загружает выбранный конфиг (либо пользовательский путь).

    Returns:
        True — если пресет успешно загружен, False — при отмене или ошибке.
    """
    global _current_preset, _current_preset_path, _current_report

    available = _discover_preset_files()

    preset_table = Table(
        title="[bold]Доступные пресеты правил (JSON)[/bold]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 2),
    )
    preset_table.add_column("№", style="bold cyan", justify="right")
    preset_table.add_column("Файл", style="bold")
    preset_table.add_column("Название пресета")

    for idx, p in enumerate(available, start=1):
        marker = " [green]*[/green]" if p.resolve() == _current_preset_path.resolve() else ""
        preset_table.add_row(str(idx), f"{p.name}{marker}", _peek_preset_name(p))

    preset_table.add_row("c", "Указать свой путь к JSON-файлу", "[dim]Ручной ввод пути[/dim]")
    preset_table.add_row("t", "Импорт из таблицы Excel (.xlsx) / CSV", "[dim]Табличный пресет геймдизайнера[/dim]")
    preset_table.add_row("[red]0[/red]", "[red]Назад[/red]", "[dim]Отмена[/dim]")
    console.print(preset_table)

    valid_choices = ["0", *[str(i) for i in range(1, len(available) + 1)], "c", "t"]
    selection = Prompt.ask(
        "[bold yellow]Выберите пресет[/bold yellow]",
        choices=valid_choices,
        default="0",
    )

    if selection == "0":
        console.print("[dim]Отмена загрузки пресета.[/dim]")
        return False

    is_tabular_import = selection == "t"
    if is_tabular_import:
        path_str = Prompt.ask(
            "[bold yellow]Путь к файлу .xlsx или папке с CSV-таблицами[/bold yellow]",
            default=str(PROJECT_ROOT / "exports"),
        ).strip()
        target_path = Path(path_str)
    elif selection == "c":
        path_str = Prompt.ask(
            "[bold yellow]Путь к JSON-файлу правил[/bold yellow]",
            default=str(DEFAULT_RULES_PATH),
        )
        target_path = resolve_preset_path(path_str.strip() or str(DEFAULT_RULES_PATH))
    else:
        target_path = available[int(selection) - 1]

    if not target_path.exists():
        console.print(
            Panel(
                f"[red]Файл или директория не найдены: {target_path}[/red]",
                title="[ERROR] Ошибка загрузки",
                border_style="red",
            )
        )
        return False

    try:
        if is_tabular_import or target_path.suffix.lower() == ".xlsx" or target_path.is_dir():
            if target_path.is_dir():
                preset = import_preset_from_csv_dir(target_path)
            else:
                preset = import_preset_from_excel(target_path)
        else:
            preset = load_rules(target_path)
        _current_preset = preset
        _current_preset_path = target_path
        _current_report = None

        loaded_skills = preset.skills or preset.player.skills
        resolutions = sorted({s.resolution_type or s.delivery_type for s in loaded_skills})
        res_mechanics_str = ", ".join(resolutions) if resolutions else "—"

        preview_lines = [
            f"  [dim]•[/dim] {s.name} [{s.resolution_type or s.delivery_type}] | "
            f"урон: {_format_skill_damage(s)} | ресурсы: {_format_skill_costs(s)} | КД: {s.cooldown}"
            for s in loaded_skills[:6]
        ]
        if len(loaded_skills) > 6:
            preview_lines.append(f"  [dim]... и ещё {len(loaded_skills) - 6} навыков[/dim]")

        console.print(
            Panel(
                f"[bold green][OK] Пресет «{preset.name}» успешно загружен.[/bold green]\n\n"
                f"[bold]Параметры системы:[/bold]\n"
                f"  Механики разрешения: [cyan]{res_mechanics_str}[/cyan]\n"
                f"  Пулы ресурсов:       [cyan]{_format_resources(preset)}[/cyan]\n"
                f"  Действий за ход:     {preset.combat_config.max_actions_per_turn}"
                + (" | [magenta]MAP: вкл.[/magenta]" if preset.combat_config.enable_map else "")
                + f"\n  Лимит ходов:         {preset.combat_config.max_turns} | "
                f"Стохастика: {'вкл.' if preset.combat_config.is_stochastic else 'выкл.'}\n\n"
                f"[bold]Навыки активного героя ({len(loaded_skills)} шт.):[/bold]\n"
                + "\n".join(preview_lines)
                + "\n\n[dim][INFO] Для запуска оценки перейдите к пункту [2].[/dim]",
                title=f"[OK] Загружен: {target_path.name}",
                border_style="green",
            )
        )
        arch_table = _build_archetypes_summary_table(preset)
        if arch_table is not None:
            console.print(arch_table)
        return True

    except Exception as exc:
        console.print(
            Panel(
                f"[red]Ошибка при разборе файла:[/red]\n{exc}",
                title="[ERROR] Ошибка валидации JSON",
                border_style="red",
            )
        )
        return False


# =========================================================================
# 2. Симуляция (Стресс-тест / Турнир классов)
# =========================================================================

def run_stress_test(
    preset: RulesPreset | None = None,
    skills: list[Skill] | None = None,
) -> BalanceReport:
    """
    Запускает полный цикл стресс-тестирования:
      1. Обучение MaskablePPO с прогресс-баром.
      2. Оценка против Random, Greedy и Mirror агентов.
      3. Генерация отчёта СППР и графа переходов NetworkX.

    Args:
        preset: Активный пресет правил (если None — глобальный _current_preset).
        skills: Переопределённый список навыков (для режима «Что, если?»).

    Returns:
        Объект BalanceReport с результатами.
    """
    global _current_preset
    from ares.ares_core import evaluate_agent, generate_balance_report, train_agent

    active_preset = preset or _current_preset or ensure_default_rules()

    if skills is not None:
        player = active_preset.player.model_copy(deep=True)
        player.skills = [s.model_copy(deep=True) for s in skills]
        player.init_cooldowns()

        enemy = active_preset.enemy.model_copy(deep=True)
        enemy.skills = [s.model_copy(deep=True) for s in skills]
        enemy.init_cooldowns()

        current_skills = skills
    else:
        player = active_preset.build_player()
        enemy = active_preset.build_enemy()
        current_skills = player.skills

    config = active_preset.combat_config
    total_steps = 20_000
    enemies_pool = getattr(active_preset, "enemies_pool", None) or [enemy]

    console.print()

    # --- Фаза 1: Обучение ---
    from ares.ares_core import resolve_n_envs

    n_workers = resolve_n_envs(None, total_steps)
    vec_badge = f"SubprocVecEnv ×{n_workers}" if n_workers > 1 else "DummyVecEnv ×1"
    console.print(
        Panel(
            f"[bold]Фаза 1/3: Обучение MaskablePPO ({vec_badge})[/bold]\n"
            f"Шаги обучения: {total_steps:,} | Параллельные воркеры CPU: {n_workers}",
            title="[ФАЗА 1] Обучение агента",
            border_style="blue",
        )
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Обучение MaskablePPO...", total=100)
        start_time = time.time()
        model = train_agent(
            player=player,
            enemy=enemy,
            config=config,
            total_timesteps=total_steps,
            enemies_pool=enemies_pool,
        )
        elapsed = time.time() - start_time
        progress.update(task, completed=100)

    console.print(f"  [green][OK][/green] Обучение завершено за {elapsed:.1f} сек.\n")

    # --- Фаза 2: Оценка ---
    console.print(
        Panel(
            "[bold]Фаза 2/3: Оценка агента[/bold]\n"
            "Прогон 200 эпизодов vs Random, Greedy и Mirror",
            title="[ФАЗА 2] Оценка",
            border_style="yellow",
        )
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold yellow]{task.description}"),
        BarColumn(bar_width=40),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Оценка агента...", total=None)
        eval_results = evaluate_agent(
            model=model,
            player=player,
            enemy=enemy,
            config=config,
            n_episodes=200,
            enemies_pool=enemies_pool,
        )
        progress.update(task, completed=100, total=100)

    console.print("  [green][OK][/green] Оценка завершена.\n")

    # --- Фаза 3: Анализ СППР ---
    console.print(
        Panel(
            "[bold]Фаза 3/3: Анализ данных СППР[/bold]\n"
            "Детекция дисбаланса, граф переходов и рекомендации",
            title="[ФАЗА 3] Анализ",
            border_style="magenta",
        )
    )

    from ares.ares_core import _actor_to_context

    report = generate_balance_report(
        eval_results=eval_results,
        skills_list=current_skills,
        actor_context=_actor_to_context(player),
        actor=player,
    )
    console.print("  [green][OK][/green] Отчёт СППР сформирован.\n")
    return report


def run_tournament_interactive() -> None:
    """Запускает круговой турнир классов (Round-Robin) на активном пресете и выводит матрицу Win Rate."""
    from ares.tournament import (
        collect_resource_keys,
        resolve_tournament_participants,
        run_round_robin_tournament,
    )

    preset = _current_preset or ensure_default_rules()
    source_name = _current_preset_path.name

    try:
        participants = resolve_tournament_participants(preset)
    except ValueError as exc:
        console.print(
            Panel(
                f"[yellow]{exc}[/yellow]\n"
                "[dim]Подсказка: загрузите многоархетипный пресет через пункт [1] "
                "(например, pf2e_3action_rules.json или dnd_archetypes.json).[/dim]",
                title="[WARN] Турнир невозможен",
                border_style="yellow",
            )
        )
        return

    all_resources = collect_resource_keys(participants)
    max_ap = preset.combat_config.max_actions_per_turn
    mech_parts = [f"ОД за ход: {max_ap}", f"Ресурсы: {', '.join(all_resources)}"]
    mech_parts.append("Стохастика: вкл." if preset.combat_config.is_stochastic else "Стохастика: выкл.")

    console.print(
        Panel(
            f"[bold cyan]Запуск кругового турнира классов (Round-Robin)[/bold cyan]\n"
            f"Активный пресет: [bold]{preset.name}[/bold] ([dim]{source_name}[/dim])\n"
            f"Механики: [cyan]{' | '.join(mech_parts)}[/cyan]\n"
            f"Участники ({len(participants)}): "
            + ", ".join(f"[bold]{a.name}[/bold]" for a in participants),
            border_style="cyan",
        )
    )

    out_dir = _get_reports_dir()
    res = run_round_robin_tournament(
        preset,
        n_episodes=100,
        reports_dir=str(out_dir),
        export_artifacts=True,
    )

    # Отображаем попарную матрицу Win Rate в терминале
    names = res["archetype_names"]
    matrix_table = Table(
        title=f"Турнирная матрица Win Rate (%) — {res['preset_name']}",
        box=box.ROUNDED,
        border_style="cyan",
    )
    matrix_table.add_column("Агент \\ Оппонент", style="bold")
    for col_name in names:
        matrix_table.add_column(col_name, justify="center")

    for i, row_name in enumerate(names):
        cells = [f"{res['matrix'][i][j]:.1f}%" for j in range(len(names))]
        matrix_table.add_row(row_name, *cells)

    console.print()
    console.print(matrix_table)

    # Блок прогноза смешанного равновесия Нэша
    nash = res.get("nash_equilibrium")
    if nash:
        nash_table = Table(
            title="Смешанное равновесие Нэша (Прогноз мета-игры)",
            box=box.ROUNDED,
            border_style="magenta",
        )
        nash_table.add_column("Архетип", style="bold")
        nash_table.add_column("Доля в равновесии", justify="center")
        nash_table.add_column("Статус", justify="center")
        shares = nash.get("equilibrium_shares", {})
        for arch_name, share in sorted(shares.items(), key=lambda item: item[1], reverse=True):
            if share > 1.0:
                status = "[bold green][META][/bold green]"
            elif share == 0.0:
                status = "[dim red][EXTINCT][/dim red]"
            else:
                status = "[yellow][NICHE][/yellow]"
            nash_table.add_row(arch_name, f"{share:.2f}%", status)

        console.print()
        console.print(nash_table)
        console.print(
            Panel(
                f"[bold magenta]{nash.get('summary', '')}[/bold magenta]\n"
                f"Цена игры (v*): [cyan]{nash.get('game_value', 0.0):.4f}[/cyan]",
                title="[NASH] Равновесие Нэша",
                border_style="magenta",
            )
        )

    console.print(
        f"\n[bold green][OK] Турнир завершён.[/bold green]\n"
        f"  Meta-Game Variance (Дисперсия): [yellow]{res['meta_variance']:.4f}[/yellow]\n"
        f"  Meta-Game Entropy:              [yellow]{res['meta_entropy']:.4f}[/yellow]\n"
        f"  [dim]Тепловая карта: {res['heatmap_path']}[/dim]\n"
        f"  [dim]JSON-отчёт:     {out_dir / 'tournament_report.json'}[/dim]"
    )


def run_simulation_menu() -> None:
    """Подменю пункта [2]: выбор между стресс-тестом баланса и турниром классов."""
    global _current_report

    console.print(
        Panel(
            "[bold]Режим симуляции[/bold]\n"
            "  [bold green]1[/] | Стандартный стресс-тест баланса (MaskablePPO vs Random/Greedy/Mirror)\n"
            "  [bold cyan]2[/] | Турнирная матрица классов (Round-Robin анализ архетипов)\n"
            "  [bold red]0[/] | Назад",
            title="[2] Запуск симуляции",
            border_style="blue",
        )
    )
    sub = Prompt.ask(
        "[bold yellow]Выберите режим симуляции[/bold yellow]",
        choices=["0", "1", "2"],
        default="1",
    )

    if sub == "0":
        return
    if sub == "1":
        _current_report = run_stress_test()
        show_report(_current_report)
    elif sub == "2":
        run_tournament_interactive()


# =========================================================================
# 3. Отчёт СППР и экспорт результатов
# =========================================================================

def show_report(report: BalanceReport) -> None:
    """
    Отображает отчёт СППР в виде таблиц Rich:
      - Win Rate и TTK по оппонентам.
      - Частота использования навыков.
      - Рекомендации по ребалансу.
      - Графовые метрики синергий (NetworkX).

    Args:
        report: Объект BalanceReport.
    """
    console.print()

    # --- Таблица метрик ---
    metrics_table = Table(
        title="Метрики баланса",
        box=box.ROUNDED,
        border_style="cyan",
        show_header=True,
        header_style="bold cyan",
    )
    metrics_table.add_column("Оппонент", style="bold")
    metrics_table.add_column("Win Rate", justify="center")
    metrics_table.add_column("Средний TTK (ходов)", justify="center")

    def wr_color(wr: float) -> str:
        if wr >= 70:
            return "green"
        if wr >= 40:
            return "yellow"
        return "red"

    metrics_table.add_row(
        "vs Random",
        f"[{wr_color(report.win_rate_vs_random)}]{report.win_rate_vs_random:.1f}%[/]",
        f"{report.avg_ttk_vs_random:.1f}",
    )
    metrics_table.add_row(
        "vs Greedy",
        f"[{wr_color(report.win_rate_vs_greedy)}]{report.win_rate_vs_greedy:.1f}%[/]",
        f"{report.avg_ttk_vs_greedy:.1f}",
    )
    metrics_table.add_row(
        "vs Self-Play (Mirror)",
        f"[{wr_color(report.win_rate_vs_mirror)}]{report.win_rate_vs_mirror:.1f}%[/]",
        f"{report.avg_ttk_vs_mirror:.1f}",
    )
    console.print(metrics_table)
    console.print()

    # --- Таблица использования навыков ---
    usage_table = Table(
        title="Частота использования навыков",
        box=box.ROUNDED,
        border_style="yellow",
        show_header=True,
        header_style="bold yellow",
    )
    usage_table.add_column("Навык", style="bold")
    usage_table.add_column("Доля использования", justify="center")
    usage_table.add_column("Статус", justify="center")

    for skill_name, usage in report.skill_usage.items():
        if skill_name in report.dominant_skills:
            status = "[bold red][DOMINANT][/]"
        elif skill_name in report.underused_skills:
            status = "[dim][LOW][/]"
        else:
            status = "[green][OK][/]"

        bar_len = int(usage * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)

        usage_table.add_row(skill_name, f"{bar} {usage:.1%}", status)

    console.print(usage_table)
    console.print()

    # --- Таблица использования расходников ([ITEM]) ---
    if getattr(report, "consumable_usage", None):
        item_table = Table(
            title="Использование боевых расходников ([ITEM])",
            box=box.ROUNDED,
            border_style="cyan",
            show_header=True,
            header_style="bold cyan",
        )
        item_table.add_column("Расходник", style="bold")
        item_table.add_column("Доля боёв с применением", justify="center")
        item_table.add_column("Статус", justify="center")

        broken_set = set(getattr(report, "broken_consumables", []))
        for item_name, rate in report.consumable_usage.items():
            status = "[bold red][BROKEN_CONSUMABLE][/]" if item_name in broken_set else "[green][OK][/]"
            bar_len = int(min(1.0, rate) * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            item_table.add_row(f"[ITEM] {item_name}", f"{bar} {rate:.1%}", status)

        console.print(item_table)
        console.print()

    # --- Рекомендации ---
    if report.recommendations:
        rec_table = Table(
            title="Рекомендации по ребалансу",
            box=box.ROUNDED,
            border_style="magenta",
            show_header=True,
            header_style="bold magenta",
        )
        rec_table.add_column("Навык", style="bold")
        rec_table.add_column("Дельта урона", justify="center")
        rec_table.add_column("Дельта КД", justify="center")
        rec_table.add_column("Дельта стоимости", justify="center")
        rec_table.add_column("Обоснование", max_width=50)

        def fmt_delta(val: int) -> str:
            if val > 0:
                return f"[green]+{val}[/]"
            if val < 0:
                return f"[red]{val}[/]"
            return "[dim]0[/]"

        for rec in report.recommendations:
            rec_table.add_row(
                rec.skill_name,
                fmt_delta(rec.damage_delta),
                fmt_delta(rec.cooldown_delta),
                fmt_delta(rec.cost_delta),
                rec.reason,
            )

        console.print(rec_table)
    else:
        console.print(
            Panel(
                "[green]Баланс в пределах нормы. "
                "Доминантных или недоиспользуемых навыков не обнаружено.[/green]",
                title="[OK] Заключение",
                border_style="green",
            )
        )

    # --- Рекомендации по базовым характеристикам бойцов ([STAT]) ---
    if getattr(report, "stat_recommendations", None):
        console.print()
        stat_table = Table(
            title="Рекомендации по базовым характеристикам бойцов ([STAT])",
            box=box.ROUNDED,
            border_style="yellow",
            show_header=True,
            header_style="bold yellow",
        )
        stat_table.add_column("Боец", style="bold")
        stat_table.add_column("Характеристика", justify="center")
        stat_table.add_column("Было -> Стало", justify="center")
        stat_table.add_column("Дельта", justify="center")
        stat_table.add_column("Обоснование", max_width=52)

        for sr in report.stat_recommendations:
            delta_str = f"[green]{sr.delta:+.0f}[/]" if sr.delta > 0 else f"[red]{sr.delta:+.0f}[/]"
            stat_table.add_row(
                sr.actor_name,
                sr.stat_name,
                f"{sr.current_value:.0f} -> {sr.new_value:.0f}",
                delta_str,
                sr.reason,
            )
        console.print(stat_table)

    console.print()

    # --- Топ-5 синергий по реальному вкладу (Synergy Lift ΔWR) ---
    if getattr(report, "synergy_lifts", None):
        lift_table = Table(
            title="Топ-5 синергий по реальному вкладу (Synergy Lift ΔWR)",
            box=box.ROUNDED,
            border_style="green",
            show_header=True,
            header_style="bold green",
        )
        lift_table.add_column("Связка (A -> B)", style="bold")
        lift_table.add_column("ΔWR", justify="center")
        lift_table.add_column("WR с ней", justify="center")
        lift_table.add_column("WR без неё", justify="center")
        lift_table.add_column("Выборка (с / без)", justify="center")

        for item in report.synergy_lifts[:5]:
            lift_color = "bold red" if item.lift_wr >= 15.0 else ("green" if item.lift_wr > 0 else "yellow")
            lift_table.add_row(
                f"{item.source_skill} -> {item.target_skill}",
                f"[{lift_color}]{item.lift_wr:+.1f}%[/]",
                f"{item.wr_with:.1f}%",
                f"{item.wr_without:.1f}%",
                f"{item.sample_with} / {item.sample_without}",
            )
        console.print(lift_table)
        console.print()

    # --- Графовый анализ синергий ---
    if getattr(report, "synergy_cycles", None) or getattr(report, "key_synergy_nodes", None):
        console.print(
            Panel(
                "[bold cyan]Анализ синергий и графовые метрики[/bold cyan]",
                border_style="cyan",
            )
        )

        if report.synergy_cycles:
            console.print("[bold yellow]Обнаружены циклические ротации (абьюз-лупы):[/bold yellow]")
            for cycle, min_weight in report.synergy_cycles:
                chain_str = " -> ".join(f"[{node}]" for node in cycle)
                console.print(f"  {chain_str} [dim](вес: {min_weight})[/dim]")
            console.print()

        if report.key_synergy_nodes:
            console.print("[bold yellow]Топ узлов по Betweenness Centrality (мосты):[/bold yellow]")
            for i, (node, score) in enumerate(report.key_synergy_nodes):
                console.print(
                    f"  {i + 1}. [bold cyan]{node}[/bold cyan] "
                    f"[red][KEY_SYNERGY_NODE][/red] (score: {score:.3f})"
                )
        console.print()

    # Информация об автоэкспортированных визуальных артефактах
    out_dir = _get_reports_dir()
    artifacts_info: list[str] = []
    for fname in ("synergy_graph.png", "synergy_graph.html", "transition_heatmap.png"):
        fpath = out_dir / fname
        if fpath.exists():
            artifacts_info.append(f"[dim]{fpath}[/dim]")
    if artifacts_info:
        console.print(
            "[bold cyan][ARTIFACTS][/bold cyan] Визуальные артефакты отчёта: "
            + " | ".join(artifacts_info)
        )
        console.print()


def _open_replay_inspector(report: BalanceReport) -> None:
    """Интерактивный инспектор пошаговых реплеев боя с детализацией бросков костей."""
    replays = getattr(report, "replays", None) or []
    if not replays:
        console.print(
            Panel(
                "[yellow]Реплеи боёв отсутствуют в текущем отчёте.[/yellow]\n"
                "Запустите симуляцию (пункт [2]), чтобы собрать пошаговые протоколы.",
                title="[INFO] Инспектор реплеев",
                border_style="yellow",
            )
        )
        return

    while True:
        tbl = Table(
            title="Инспектор реплеев боя (Показательные эпизоды)",
            box=box.ROUNDED,
            border_style="cyan",
        )
        tbl.add_column("#", style="bold cyan", justify="right")
        tbl.add_column("ID", style="bold")
        tbl.add_column("Тег аномалии", justify="center")
        tbl.add_column("Оппонент", justify="center")
        tbl.add_column("Исход", justify="center")
        tbl.add_column("Ходов", justify="center")
        tbl.add_column("Событий", justify="center")

        for idx, rep in enumerate(replays, start=1):
            out_color = "green" if rep.outcome == "win" else ("red" if rep.outcome == "loss" else "yellow")
            tbl.add_row(
                str(idx),
                rep.replay_id,
                f"[bold magenta][{rep.anomaly_tag}][/bold magenta]",
                rep.opponent_type,
                f"[{out_color}]{rep.outcome.upper()}[/{out_color}]",
                str(rep.turns),
                str(len(rep.steps)),
            )

        console.print()
        console.print(tbl)
        choices = ["0", *[str(i) for i in range(1, len(replays) + 1)]]
        sel = Prompt.ask(
            "[bold yellow]Выберите номер реплея для просмотра (0 — выход)[/bold yellow]",
            choices=choices,
            default="0",
        )
        if sel == "0":
            break

        chosen = replays[int(sel) - 1]
        formatted_lines: list[str] = []
        for step_no, line in enumerate(chosen.steps, start=1):
            if "[REACTION]" in line:
                styled = f"[bold magenta]{line}[/bold magenta]"
            elif "[HEAL]" in line:
                styled = f"[green]{line}[/green]"
            elif "[SOAK]" in line:
                styled = f"[cyan]{line}[/cyan]"
            elif "[MOVE]" in line:
                styled = f"[yellow]{line}[/yellow]"
            elif "КРИТИЧЕСКОЕ ПОПАДАНИЕ" in line:
                styled = f"[bold red]{line}[/bold red]"
            else:
                styled = line
            formatted_lines.append(f"[dim]{step_no:02d}.[/dim] {styled}")

        console.print(
            Panel(
                "\n".join(formatted_lines) if formatted_lines else "[dim]Протокол пуст.[/dim]",
                title=(
                    f"[REPLAY] {chosen.replay_id} | [{chosen.anomaly_tag}] | "
                    f"vs {chosen.opponent_type} | {chosen.outcome.upper()} ({chosen.turns} х.)"
                ),
                border_style="bright_cyan",
                box=box.ROUNDED,
            )
        )


def export_report(report: BalanceReport) -> None:
    """
    Запрашивает действие для текущего отчёта: экспорт (.md/.json), выгрузка
    активного пресета в Excel/CSV (в exports/) или открытие инспектора реплеев.

    Args:
        report: Объект BalanceReport для экспорта.
    """
    replays_cnt = len(getattr(report, "replays", None) or [])
    fmt = Prompt.ask(
        "[bold yellow]Действие с отчётом и пресетом: "
        "[1: Markdown (.md) / 2: JSON (.json) / 3: Оба / "
        "4: Пресет в Excel (.xlsx) / 5: Пресет в CSV / "
        f"6: Инспектор реплеев ({replays_cnt}) / 0: Нет][/bold yellow]",
        choices=["0", "1", "2", "3", "4", "5", "6"],
        default="0",
    )

    if fmt == "1":
        _export_markdown(report)
    elif fmt == "2":
        _export_json(report)
    elif fmt == "3":
        _export_markdown(report)
        _export_json(report)
    elif fmt == "4":
        active = _current_preset or ensure_default_rules()
        exports_dir = PROJECT_ROOT / "exports"
        safe_stem = _current_preset_path.stem or "preset"
        out_xlsx = export_preset_to_excel(active, exports_dir / f"{safe_stem}.xlsx")
        console.print(f"[green][OK] Пресет выгружен в Excel: [bold]{out_xlsx}[/bold][/green]")
    elif fmt == "5":
        active = _current_preset or ensure_default_rules()
        exports_dir = PROJECT_ROOT / "exports"
        safe_stem = _current_preset_path.stem or "preset"
        out_csv_dir = export_preset_to_csv_dir(active, exports_dir / f"{safe_stem}_csv")
        console.print(f"[green][OK] Пресет выгружен в CSV-папку: [bold]{out_csv_dir}[/bold][/green]")
    elif fmt == "6":
        _open_replay_inspector(report)


def _export_markdown(report: BalanceReport) -> None:
    """Экспортирует отчёт в формате Markdown в директорию reports/ (или корень)."""
    lines: list[str] = [
        "# Отчёт СППР — ARES",
        "",
        "## Метрики баланса",
        "",
        "| Оппонент | Win Rate | Средний TTK |",
        "|----------|----------|-------------|",
        f"| vs Random | {report.win_rate_vs_random:.1f}% | {report.avg_ttk_vs_random:.1f} ходов |",
        f"| vs Greedy | {report.win_rate_vs_greedy:.1f}% | {report.avg_ttk_vs_greedy:.1f} ходов |",
        f"| vs Self-Play (Mirror) | {report.win_rate_vs_mirror:.1f}% | {report.avg_ttk_vs_mirror:.1f} ходов |",
        "",
        "## Использование навыков",
        "",
        "| Навык | Доля |",
        "|-------|------|",
    ]

    for name, usage in report.skill_usage.items():
        lines.append(f"| {name} | {usage:.1%} |")

    lines.append("")

    if getattr(report, "consumable_usage", None):
        lines.append("## Использование боевых расходников ([ITEM])")
        lines.append("")
        lines.append("| Расходник | Доля боёв с применением | Статус |")
        lines.append("|-----------|-------------------------|--------|")
        broken_set = set(getattr(report, "broken_consumables", []))
        for item_name, rate in report.consumable_usage.items():
            st = "[BROKEN_CONSUMABLE]" if item_name in broken_set else "[OK]"
            lines.append(f"| [ITEM] {item_name} | {rate:.1%} | {st} |")
        lines.append("")

    if report.dominant_skills:
        lines.append("## [CRIT] Доминантные навыки")
        lines.append("")
        for s in report.dominant_skills:
            lines.append(f"- **{s}**")
        lines.append("")

    if report.underused_skills:
        lines.append("## [LOW] Недоиспользуемые навыки")
        lines.append("")
        for s in report.underused_skills:
            lines.append(f"- {s}")
        lines.append("")

    if report.recommendations:
        lines.append("## Рекомендации по ребалансу")
        lines.append("")
        for rec in report.recommendations:
            lines.append(f"### {rec.skill_name}")
            lines.append(f"- Дельта урона: **{rec.damage_delta:+d}**")
            lines.append(f"- Дельта кулдауна: **{rec.cooldown_delta:+d}**")
            lines.append(f"- Дельта стоимости: **{rec.cost_delta:+d}**")
            lines.append(f"- Обоснование: {rec.reason}")
            lines.append("")

    if getattr(report, "stat_recommendations", None):
        lines.append("## Рекомендации по базовым характеристикам ([STAT])")
        lines.append("")
        lines.append("| Боец | Стат | Было -> Стало | Дельта | Обоснование |")
        lines.append("|------|------|---------------|--------|-------------|")
        for sr in report.stat_recommendations:
            lines.append(
                f"| {sr.actor_name} | {sr.stat_name} | {sr.current_value:.0f} -> {sr.new_value:.0f} "
                f"| {sr.delta:+.0f} | {sr.reason} |"
            )
        lines.append("")

    if getattr(report, "synergy_lifts", None):
        lines.append("## Топ-5 синергий по реальному вкладу (Synergy Lift ΔWR)")
        lines.append("")
        lines.append("| Связка (A -> B) | ΔWR | WR с ней | WR без неё | Выборка (с / без) |")
        lines.append("|-----------------|-----|----------|------------|-------------------|")
        for item in report.synergy_lifts[:5]:
            lines.append(
                f"| {item.source_skill} -> {item.target_skill} | {item.lift_wr:+.1f}% "
                f"| {item.wr_with:.1f}% | {item.wr_without:.1f}% | {item.sample_with} / {item.sample_without} |"
            )
        lines.append("")

    out_dir = _get_reports_dir()
    path = out_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    console.print(
        f"[green][OK] Отчёт сохранён в файл: [bold]{path.resolve()}[/bold][/green]"
    )


def _export_json(report: BalanceReport) -> None:
    """Экспортирует отчёт в формате JSON в директорию reports/ (или корень)."""
    out_dir = _get_reports_dir()
    path = out_dir / "report.json"
    data = report.model_dump()
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    console.print(
        f"[green][OK] Отчёт сохранён в файл: [bold]{path.resolve()}[/bold][/green]"
    )


def show_report_and_export() -> None:
    """Пункт [3]: отображает текущий отчёт СППР и предлагает немедленный экспорт."""
    if _current_report is None:
        console.print(
            Panel(
                "[yellow]Отчёт ещё не сформирован.[/yellow]\n"
                "Сначала запустите симуляцию (пункт 2).",
                title="[INFO] Внимание",
                border_style="yellow",
            )
        )
        return

    show_report(_current_report)
    export_report(_current_report)


# =========================================================================
# 4. Сценарный анализ «Что, если?»
# =========================================================================

def _parse_value(raw: str, current: int) -> int:
    """
    Парсер ввода значений параметров навыков.

    Логика:
      - Строка начинается с '+' или '-': значение трактуется как дельта.
        new = max(0, current + delta)
      - Обычное число без знака: абсолютная перезапись.
        new = max(0, val)
      - Пустая строка: сохраняется текущее значение.
    """
    raw = raw.strip()
    if not raw:
        return current
    if raw.startswith(("+", "-")):
        try:
            delta = int(raw)
            return max(0, current + delta)
        except ValueError:
            return current
    try:
        return max(0, int(raw))
    except ValueError:
        return current


def _what_if_edit_skills(target_actor: Actor, skills: list[Skill]) -> bool:
    """Интерактивно редактирует выбранный навык (урон, формулу, ресурсы, КД). Возвращает True при изменении."""
    skill_table = Table(
        title=f"Текущие параметры навыков — {target_actor.name}",
        box=box.SIMPLE_HEAVY,
        border_style="cyan",
    )
    skill_table.add_column("#", style="bold", justify="center")
    skill_table.add_column("Навык", style="bold")
    skill_table.add_column("Урон / Лечение", justify="center")
    skill_table.add_column("Ресурсы", justify="center")
    skill_table.add_column("Кулдаун", justify="center")
    skill_table.add_column("Разрешение", justify="center")
    skill_table.add_column("Эффект", justify="left")

    for i, s in enumerate(skills):
        effect_str = "—"
        if s.applied_effect:
            eff_type = s.applied_effect.effect_type
            if eff_type == "Оглушение":
                effect_str = f"[STUN] {s.applied_effect.duration}х"
            elif eff_type == "ДоТ (периодический урон)":
                effect_str = f"[DOT] {s.applied_effect.value} ед. {s.applied_effect.duration}х"
            elif eff_type == "Щит":
                effect_str = f"[SHIELD] {s.applied_effect.value} ед. {s.applied_effect.duration}х"
            elif eff_type == "Усиление атаки":
                effect_str = f"[BUFF_ATK] +{s.applied_effect.value} {s.applied_effect.duration}х"
            elif eff_type == "Срез брони":
                effect_str = f"[DEBUFF_DEF] -{s.applied_effect.value} {s.applied_effect.duration}х"

        skill_table.add_row(
            str(i + 1),
            s.name,
            _format_skill_damage(s),
            _format_skill_costs(s),
            str(s.cooldown),
            s.resolution_type or s.delivery_type,
            effect_str,
        )

    console.print(skill_table)
    console.print()

    choices = [str(i + 1) for i in range(len(skills))] + ["0"]
    idx_str = Prompt.ask(
        "[bold yellow]Выберите номер навыка для редактирования (0 — отмена)[/]",
        choices=choices,
        default="0",
    )
    if idx_str == "0":
        return False

    skill_idx = int(idx_str) - 1
    skill = skills[skill_idx]

    console.print(
        f"\n[bold]Редактирование навыка: [cyan]{skill.name}[/cyan][/bold]\n"
        f"Текущие ресурсы: [dim]{_format_skill_costs(skill)}[/dim]"
        + (f" | Формула: [dim]{skill.damage_formula}[/dim]" if skill.damage_formula else "")
        + (f" | Лечение: [dim]{skill.heal_formula}[/dim]" if skill.heal_formula else "")
        + "\nВведите дельту ([bold]+3[/bold], [bold]-5[/bold]) или "
        "абсолютное значение ([bold]22[/bold]). Пусто — без изменений.\n"
    )

    raw_damage = Prompt.ask(f"  Базовый урон [dim](текущий: {skill.damage})[/dim]", default="")
    raw_formula = Prompt.ask(
        f"  Формула урона [dim](текущая: {skill.damage_formula or 'нет'})[/dim]",
        default="",
    )
    raw_cost = Prompt.ask(f"  Стоимость MP [dim](текущая: {skill.cost})[/dim]", default="")
    raw_cd = Prompt.ask(f"  Кулдаун [dim](текущий: {skill.cooldown})[/dim]", default="")

    new_damage = _parse_value(raw_damage, skill.damage)
    is_auto = skill.delivery_type == "auto" or skill.resolution_type == "auto"
    min_dmg = 1 if (skill.damage > 0 or not is_auto) else 0
    new_damage = max(min_dmg, new_damage)

    new_formula = raw_formula.strip() if raw_formula.strip() else skill.damage_formula
    new_cost = _parse_value(raw_cost, skill.cost)
    new_cd = _parse_value(raw_cd, skill.cooldown)

    new_resource_costs = dict(skill.resource_costs)
    if "mp" in new_resource_costs or new_cost > 0:
        new_resource_costs["mp"] = new_cost

    skills[skill_idx] = skill.model_copy(
        update={
            "damage": new_damage,
            "damage_formula": new_formula,
            "cost": new_cost,
            "cooldown": new_cd,
            "resource_costs": new_resource_costs,
        }
    )

    console.print(
        Panel(
            f"[bold green]Навык «{skill.name}» изменён:[/bold green]\n"
            f"  Урон:      {_format_skill_damage(skill)} -> {_format_skill_damage(skills[skill_idx])}\n"
            f"  Ресурсы:   {_format_skill_costs(skill)} -> {_format_skill_costs(skills[skill_idx])}\n"
            f"  Кулдаун:   {skill.cooldown} -> {skills[skill_idx].cooldown}",
            border_style="green",
        )
    )
    return True


def _what_if_edit_equipment(target_actor: Actor) -> bool:
    """Интерактивно редактирует экипировку архетипа (модификаторы статов и формулу оружия)."""
    if not target_actor.equipment:
        console.print("[yellow][INFO] У выбранного архетипа нет экипированных предметов.[/yellow]")
        return False

    eq_table = Table(
        title=f"Экипировка — {target_actor.name}",
        box=box.SIMPLE_HEAVY,
        border_style="cyan",
    )
    eq_table.add_column("#", style="bold", justify="center")
    eq_table.add_column("Предмет", style="bold")
    eq_table.add_column("Слот", justify="center")
    eq_table.add_column("Модификаторы", justify="left")
    eq_table.add_column("Формула оружия", justify="center")

    for idx, item in enumerate(target_actor.equipment, start=1):
        mods = ", ".join(f"{k}:{v:+d}" for k, v in item.stat_modifiers.items()) or "—"
        eq_table.add_row(str(idx), item.name, item.slot, mods, item.weapon_damage_formula or "—")

    console.print(eq_table)
    choices = [str(i) for i in range(1, len(target_actor.equipment) + 1)] + ["0"]
    sel = Prompt.ask(
        "[bold yellow]Выберите номер предмета экипировки (0 — отмена)[/]",
        choices=choices,
        default="0",
    )
    if sel == "0":
        return False

    item_idx = int(sel) - 1
    item = target_actor.equipment[item_idx]
    new_mods = dict(item.stat_modifiers)

    console.print(f"\n[bold]Редактирование экипировки: [cyan]{item.name}[/cyan] ({item.slot})[/bold]")
    if item.slot == "weapon" or item.weapon_damage_formula:
        raw_wf = Prompt.ask(
            f"  Формула урона оружия [dim](текущая: {item.weapon_damage_formula or 'нет'})[/dim]",
            default="",
        )
        new_wf = raw_wf.strip() if raw_wf.strip() else item.weapon_damage_formula
    else:
        new_wf = item.weapon_damage_formula

    for stat_key, cur_val in list(new_mods.items()):
        raw_val = Prompt.ask(f"  Модификатор {stat_key} [dim](текущий: {cur_val:+d})[/dim]", default="")
        if raw_val.strip():
            new_mods[stat_key] = _parse_value(raw_val, cur_val)

    extra_stat = Prompt.ask(
        "  Добавить/изменить модификатор (формат key=value, например ac=2; пусто — пропуск)",
        default="",
    ).strip()
    if "=" in extra_stat:
        k_raw, v_raw = extra_stat.split("=", 1)
        k_clean = k_raw.strip()
        try:
            new_mods[k_clean] = int(v_raw.strip())
        except ValueError:
            pass

    target_actor.equipment[item_idx] = item.model_copy(
        update={"stat_modifiers": new_mods, "weapon_damage_formula": new_wf}
    )
    console.print(
        Panel(
            f"[bold green]Предмет «{item.name}» обновлён:[/bold green]\n"
            f"  Модификаторы: {new_mods}\n"
            f"  Формула оружия: {new_wf or '—'}",
            border_style="green",
        )
    )
    return True


def _what_if_edit_consumables(target_actor: Actor) -> bool:
    """Интерактивно редактирует боевые расходники архетипа (заряды, урон/лечение)."""
    if not target_actor.inventory:
        console.print("[yellow][INFO] У выбранного архетипа нет боевых расходников.[/yellow]")
        return False

    inv_table = Table(
        title=f"Боевые расходники — {target_actor.name}",
        box=box.SIMPLE_HEAVY,
        border_style="yellow",
    )
    inv_table.add_column("#", style="bold", justify="center")
    inv_table.add_column("Расходник", style="bold")
    inv_table.add_column("Заряды", justify="center")
    inv_table.add_column("Ресурсы", justify="center")
    inv_table.add_column("Эффект / Формула", justify="left")

    for idx, item in enumerate(target_actor.inventory, start=1):
        res_s = ", ".join(f"{k}:{v}" for k, v in item.resource_costs.items()) or "—"
        inv_table.add_row(
            str(idx),
            item.name,
            f"{item.quantity}/{item.max_quantity}",
            res_s,
            _format_skill_damage(item.effect_skill),
        )

    console.print(inv_table)
    choices = [str(i) for i in range(1, len(target_actor.inventory) + 1)] + ["0"]
    sel = Prompt.ask(
        "[bold yellow]Выберите номер расходника (0 — отмена)[/]",
        choices=choices,
        default="0",
    )
    if sel == "0":
        return False

    item_idx = int(sel) - 1
    item = target_actor.inventory[item_idx]
    eff = item.effect_skill

    console.print(f"\n[bold]Редактирование расходника: [yellow]{item.name}[/yellow][/bold]")
    raw_qty = Prompt.ask(f"  Количество зарядов [dim](текущее: {item.quantity})[/dim]", default="")
    new_qty = _parse_value(raw_qty, item.quantity)
    new_max_qty = max(item.max_quantity, new_qty, 1)

    raw_heal = Prompt.ask(
        f"  Формула лечения heal_formula [dim](текущая: {eff.heal_formula or 'нет'})[/dim]",
        default="",
    )
    raw_dmg = Prompt.ask(
        f"  Формула урона damage_formula [dim](текущая: {eff.damage_formula or 'нет'})[/dim]",
        default="",
    )

    updated_eff = eff.model_copy(
        update={
            "heal_formula": raw_heal.strip() if raw_heal.strip() else eff.heal_formula,
            "damage_formula": raw_dmg.strip() if raw_dmg.strip() else eff.damage_formula,
        }
    )
    target_actor.inventory[item_idx] = item.model_copy(
        update={
            "quantity": new_qty,
            "max_quantity": new_max_qty,
            "effect_skill": updated_eff,
        }
    )
    console.print(
        Panel(
            f"[bold green]Расходник «{item.name}» обновлён:[/bold green]\n"
            f"  Заряды: {item.quantity} -> {new_qty} (макс. {new_max_qty})\n"
            f"  Эффект: {_format_skill_damage(updated_eff)}",
            border_style="green",
        )
    )
    return True


def what_if_analysis() -> BalanceReport | None:
    """
    Интерактивный режим сценарного анализа «Что, если?».

    Для многоархетипных пресетов позволяет выбрать любой архетип из preset.archetypes
    и редактировать его навыки, экипировку или расходники с последующим сохранением
    и повторной симуляцией.

    Returns:
        Новый отчёт BalanceReport или None при отмене.
    """
    global _current_preset

    active_preset = _current_preset or ensure_default_rules()
    working_preset = active_preset.model_copy(deep=True)
    archetypes = working_preset.archetypes

    console.print(
        Panel(
            "[bold]Режим сценарного анализа «Что, если?»[/bold]\n"
            f"Активный пресет: [cyan]{working_preset.name}[/cyan]\n"
            "Введите дельту (+3, -5) или абсолютное значение (22). Пусто — без изменений.",
            title="[4] Сценарный анализ",
            border_style="cyan",
        )
    )
    console.print()

    selected_arch_idx: int | None = None
    if len(archetypes) >= 2:
        arch_tbl = _build_archetypes_summary_table(
            working_preset,
            title="Выберите архетип для сценарного анализа",
        )
        if arch_tbl is not None:
            console.print(arch_tbl)
            console.print()
        arch_choices = [str(i) for i in range(1, len(archetypes) + 1)] + ["0"]
        arch_sel = Prompt.ask(
            "[bold yellow]Выберите номер архетипа (0 — отмена)[/]",
            choices=arch_choices,
            default="0",
        )
        if arch_sel == "0":
            console.print("[dim]Отмена сценарного анализа.[/dim]")
            return None
        selected_arch_idx = int(arch_sel) - 1
        target_actor = archetypes[selected_arch_idx]
    else:
        target_actor = working_preset.player

    has_items_or_gear = bool(target_actor.equipment or target_actor.inventory)
    if has_items_or_gear:
        console.print(
            Panel(
                f"[bold]Архетип: [cyan]{target_actor.name}[/cyan][/bold]\n"
                f"  [bold green]1[/] | Навыки и заклинания ({len(target_actor.skills or working_preset.skills)} шт.)\n"
                f"  [bold cyan]2[/] | Экипировка ({len(target_actor.equipment)} шт.)\n"
                f"  [bold yellow]3[/] | Боевые расходники ({len(target_actor.inventory)} шт.)\n"
                "  [bold red]0[/] | Отмена",
                title="Категория редактирования",
                border_style="blue",
            )
        )
        cat = Prompt.ask(
            "[bold yellow]Что изменить?[/]",
            choices=["0", "1", "2", "3"],
            default="1",
        )
    else:
        cat = "1"

    if cat == "0":
        console.print("[dim]Отмена сценарного анализа.[/dim]")
        return None

    changed = False
    edited_shared_skills: list[Skill] | None = None

    if cat == "1":
        if selected_arch_idx is None and working_preset.skills:
            edited_shared_skills = [s.model_copy(deep=True) for s in working_preset.skills]
            changed = _what_if_edit_skills(target_actor, edited_shared_skills)
            if changed:
                working_preset.skills = edited_shared_skills
        else:
            changed = _what_if_edit_skills(target_actor, target_actor.skills)
    elif cat == "2":
        changed = _what_if_edit_equipment(target_actor)
    elif cat == "3":
        changed = _what_if_edit_consumables(target_actor)

    if not changed:
        console.print("[dim]Отмена сценарного анализа.[/dim]")
        return None

    # Синхронизируем изменённый архетип с player / enemies_pool при совпадении имени
    if selected_arch_idx is not None:
        if working_preset.player.name == target_actor.name:
            working_preset.player = target_actor.model_copy(deep=True)
        for idx, pool_actor in enumerate(working_preset.enemies_pool):
            if pool_actor.name == target_actor.name:
                working_preset.enemies_pool[idx] = target_actor.model_copy(deep=True)

    save_choice = Prompt.ask(
        f"\n[bold yellow]Сохранить изменения в {_current_preset_path.name}?[/bold yellow] [dim][y/N][/dim]",
        default="n",
    )
    if save_choice.lower() == "y":
        save_rules(working_preset, _current_preset_path)
        _current_preset = working_preset
        console.print(
            f"  [green][OK][/green] Изменения сохранены в [cyan]{_current_preset_path.name}[/cyan]"
        )
    else:
        console.print("  [dim][INFO] Изменения применяются только для текущего прогона.[/dim]")

    console.print("\n[bold]Запуск повторного стресс-тестирования...[/bold]\n")
    if selected_arch_idx is not None:
        eval_preset = working_preset.model_copy(deep=True)
        eval_preset.player = target_actor.model_copy(deep=True)
        eval_preset.enemies_pool = [a.model_copy(deep=True) for a in working_preset.archetypes]
        eval_preset.skills = []
        return run_stress_test(preset=eval_preset)
    if edited_shared_skills is not None:
        return run_stress_test(preset=working_preset, skills=edited_shared_skills)
    return run_stress_test(preset=working_preset)


# =========================================================================
# 5. Авто-ребаланс (Пошаговый / Closed-Loop оптимизация)
# =========================================================================

def _apply_step_rebalance(apply_frozen_buffs: bool) -> None:
    """Выполняет один шаг авто-патчинга по рекомендациям текущего отчёта СППР."""
    global _current_report, _current_preset

    has_recs = bool(_current_report and (_current_report.recommendations or getattr(_current_report, "stat_recommendations", None)))
    if not has_recs:
        console.print(
            Panel(
                "[yellow]Нет доступных рекомендаций для пошагового авто-ребаланса.[/yellow]\n"
                "Сначала запустите стресс-тестирование (пункт 2).",
                title="[INFO] Авто-ребаланс",
                border_style="yellow",
            )
        )
        return

    if getattr(_current_report, "stat_recommendations", None):
        stat_preview = Table(
            title="Планируемые правки базовых характеристик ([STAT])",
            box=box.SIMPLE_HEAVY,
            border_style="yellow",
        )
        stat_preview.add_column("Боец", style="bold")
        stat_preview.add_column("Стат", justify="center")
        stat_preview.add_column("Изменение", justify="center")
        stat_preview.add_column("Обоснование")
        for sr in _current_report.stat_recommendations:
            stat_preview.add_row(
                sr.actor_name,
                sr.stat_name,
                f"{sr.current_value:.0f} -> {sr.new_value:.0f} ({sr.delta:+.0f})",
                sr.reason,
            )
        console.print(stat_preview)

    active_preset = _current_preset or ensure_default_rules()
    new_preset, diff_log = apply_balance_recommendations(
        preset=active_preset,
        report=_current_report,
        apply_frozen_buffs=apply_frozen_buffs,
    )

    if not diff_log:
        console.print("[yellow][INFO] Нет изменений для применения в выбранном режиме.[/yellow]")
        return

    diff_table = Table(
        title="Изменения в авто-патче (навыки и базовые статы)",
        box=box.SIMPLE_HEAVY,
        border_style="magenta",
    )
    diff_table.add_column("Применённые изменения", style="bold")
    for diff in diff_log:
        diff_table.add_row(diff)
    console.print(diff_table)

    save_choice = Prompt.ask(
        f"\n[bold yellow]Сохранить авто-патч в {_current_preset_path.name} и запустить повторное тестирование?[/bold yellow] [dim][Y/n][/dim]",
        default="y",
    )

    if save_choice.lower() == "y":
        save_rules(new_preset, _current_preset_path)
        _current_preset = new_preset
        skill_ch = [d for d in diff_log if "[STAT]" not in d]
        stat_ch = [d for d in diff_log if "[STAT]" in d]
        mode_lbl = "Полный пошаговый авто-патч (с баффами)" if apply_frozen_buffs else "Безопасный пошаговый авто-патч (только нерфы)"
        metrics_str = (
            f"WR(R/G/M)={_current_report.win_rate_vs_random:.1f}%/"
            f"{_current_report.win_rate_vs_greedy:.1f}%/{_current_report.win_rate_vs_mirror:.1f}%, "
            f"TTK(R)={_current_report.avg_ttk_vs_random:.1f}"
        )
        changelog_file = append_patch_changelog(
            preset_name=new_preset.name,
            mode_label=mode_lbl,
            skill_changes=skill_ch,
            stat_changes=stat_ch,
            metrics_summary=metrics_str,
        )
        console.print(
            f"  [green][OK][/green] Патч успешно сохранён в [cyan]{_current_preset_path.name}[/cyan] "
            f"(журнал: [dim]{changelog_file}[/dim])"
        )
        console.print("\n[bold]Запуск повторного стресс-тестирования...[/bold]\n")
        _current_report = run_stress_test()
        show_report(_current_report)
    else:
        console.print("[dim]Отмена сохранения.[/dim]")


def _run_closed_loop_interactive() -> None:
    """Запускает автономный цикл оптимизации Closed-Loop до сходимости или лимита итераций."""
    global _current_preset
    from ares.ares_core import run_closed_loop_optimization

    active_preset = _current_preset or ensure_default_rules()
    n_archetypes = len(getattr(active_preset, "archetypes", [])) or len(
        getattr(active_preset, "enemies_pool", [])
    )
    mode_hint = (
        f"Макро-режим (балансировка пула из {n_archetypes} архетипов)"
        if n_archetypes >= 2
        else "Стандартный режим (балансировка навыков пресета)"
    )

    console.print(
        Panel(
            f"[bold]Автономная оптимизация (Closed-Loop)[/bold]\n"
            f"Пресет: [cyan]{active_preset.name}[/cyan] | {mode_hint}\n"
            "Система будет итеративно обучать агента, собирать отчёты и нерфить эксплойты до стабилизации меты.",
            title="[Closed-Loop]",
            border_style="purple",
        )
    )

    max_iter = IntPrompt.ask("[bold yellow]Введите лимит итераций[/bold yellow]", default=5)
    console.print(f"\n[dim]Запуск {max_iter} итераций оптимизации...[/dim]")

    _current_preset, _history = run_closed_loop_optimization(
        preset=active_preset,
        max_iterations=max_iter,
        target_win_rate_range=(45.0, 55.0),
    )

    out_file = _get_reports_dir() / "optimized_rules.json"
    save_rules(_current_preset, out_file)
    console.print(f"\n[bold green][OK] Оптимизированный пресет сохранён в {out_file}[/bold green]")
    console.print("[dim]Графики сходимости сохранены в reports/convergence_history.png[/dim]")


def rebalance_menu() -> None:
    """Подменю пункта [5]: пошаговый авто-патч или автономный Closed-Loop."""
    console.print(
        Panel(
            "[bold]Автоматический ребаланс игровой системы[/bold]\n"
            "  [bold green]1[/] | Пошаговый авто-патч: безопасный режим (только нерфы доминантных ротаций)\n"
            "  [bold yellow]2[/] | Пошаговый авто-патч: полный ребаланс (включая баффы неиспользуемых умений)\n"
            "  [bold magenta]3[/] | Автономная оптимизация (Closed-Loop Run до сходимости)\n"
            "  [bold red]0[/] | Назад",
            title="[5] Авто-ребаланс",
            border_style="magenta",
        )
    )

    mode = Prompt.ask(
        "[bold cyan]Выберите режим[/bold cyan]",
        choices=["0", "1", "2", "3"],
        default="1",
    )

    if mode == "0":
        return
    if mode in ("1", "2"):
        _apply_step_rebalance(apply_frozen_buffs=(mode == "2"))
    elif mode == "3":
        _run_closed_loop_interactive()


# =========================================================================
# Парсинг аргументов CLI и главный цикл приложения
# =========================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разбирает аргументы командной строки ARES."""
    parser = argparse.ArgumentParser(
        prog="ARES",
        description="ARES — Система Поддержки Принятия Решений для балансировки боевых систем RPG.",
    )
    parser.add_argument(
        "--reliability",
        action="store_true",
        help="Запустить оценку надёжности ПО по ГОСТ 34.602-2020 (модели Миллса и Коркорэна) и завершить работу.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Путь или имя JSON-пресета правил для предварительной загрузки при старте.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Точка входа ARES.

    Обрабатывает флаги CLI (--reliability, --preset), отображает баннер
    и запускает 5-шаговый интерактивный цикл балансировки.
    """
    global _current_report, _current_preset, _current_preset_path

    args = parse_args(argv)

    # Флаг --reliability: инженерная диагностика ГОСТ 34.602-2020 без входа в меню
    if args.reliability:
        from tests.reliability_test import run_reliability_suite
        run_reliability_suite()
        return

    show_banner()

    # Загрузка стартового пресета (из --preset или default_rules.json)
    try:
        if args.preset:
            target = resolve_preset_path(args.preset)
            if not target.exists():
                raise FileNotFoundError(f"Файл пресета не найден: {target}")
            _current_preset = load_rules(target)
            _current_preset_path = target
        else:
            _current_preset = ensure_default_rules()
            _current_preset_path = DEFAULT_RULES_PATH
    except Exception as exc:
        console.print(
            f"[yellow][WARN] Не удалось загрузить пресет: {exc}. "
            f"Загружается конфигурация по умолчанию.[/yellow]"
        )
        _current_preset = ensure_default_rules()
        _current_preset_path = DEFAULT_RULES_PATH

    while True:
        console.print()
        show_status_header()
        choice = show_menu()

        if choice == "0":
            console.print(
                "\n[bold cyan]До встречи! Да пребудет баланс с вами.[/bold cyan]\n"
            )
            break

        elif choice == "1":
            try:
                load_rules_interactive()
            except Exception as exc:
                console.print(f"[red][ERROR] Ошибка при загрузке пресета: {exc}[/red]")

        elif choice == "2":
            try:
                run_simulation_menu()
            except Exception as exc:
                console.print(f"[red][ERROR] Ошибка при выполнении симуляции: {exc}[/red]")

        elif choice == "3":
            try:
                show_report_and_export()
            except Exception as exc:
                console.print(f"[red][ERROR] Ошибка при отображении/экспорте отчёта: {exc}[/red]")

        elif choice == "4":
            try:
                new_report = what_if_analysis()
                if new_report is not None:
                    _current_report = new_report
                    show_report(_current_report)
            except Exception as exc:
                console.print(f"[red][ERROR] Ошибка при сценарном анализе: {exc}[/red]")

        elif choice == "5":
            try:
                rebalance_menu()
            except Exception as exc:
                console.print(f"[red][ERROR] Ошибка при авто-ребалансе: {exc}[/red]")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
