"""
test_system_integrity.py — Комплексная сквозная проверка всех модулей системы ARES.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rich.console import Console

console = Console()


def run_tests() -> None:
    console.print("[bold cyan]=== СТАРТ КОМПЛЕКСНОЙ ПРОВЕРКИ СИСТЕМЫ ARES ===[/bold cyan]")

    # 1. Preset & Rules (включая разрешение голых имён в presets/)
    console.print("\n[1] Проверка загрузки пресетов и Pydantic-схем...")
    from ares.rules_manager import DEFAULT_RULES_PATH, REPORTS_DIR, load_rules

    preset = load_rules(DEFAULT_RULES_PATH)
    assert preset.player.hp > 0, "Игрок должен иметь HP > 0"
    assert len(preset.skills) > 0, "Должны быть загружены навыки"
    assert preset.player.ac >= 0, "У игрока должен быть класс брони (AC)"

    for bare_name in ("default_rules.json", "dnd_archetypes.json", "pf2e_3action_rules.json", "d100_pool_rules.json"):
        loaded = load_rules(bare_name)
        assert loaded.build_player().hp > 0, f"Не удалось загрузить пресет {bare_name}"
    console.print("[green][OK] Пресеты загружены и провалидированы.[/green]")

    # 2. Simulation & Environment
    console.print("\n[2] Проверка CombatSimulator и CombatEnv...")
    from ares.combat_env import CombatEnv

    env = CombatEnv(player=preset.build_player(), enemy=preset.build_enemy(), config=preset.combat_config)
    obs, info = env.reset()
    assert len(obs) == env.obs_size, "Неверный размер вектора наблюдений"

    action = 0
    obs, reward, terminated, truncated, info = env.step(action)
    assert isinstance(reward, float), "Награда должна быть числом"
    console.print("[green][OK] Среда и симулятор работают корректно.[/green]")

    # 3. Train & Eval
    console.print("\n[3] Проверка обучения и оценки агента (быстрый прогон)...")
    from ares.ares_core import evaluate_agent, train_agent

    model = train_agent(
        preset=preset,
        total_timesteps=1000,
    )
    assert model is not None, "Модель не должна быть пустой"

    eval_res = evaluate_agent(
        model=model,
        preset=preset,
        n_episodes=5,
    )
    assert "random" in eval_res, "Оценка должна содержать ключ 'random'"
    console.print("[green][OK] Обучение и оценка успешно завершены.[/green]")

    # 4. DSS Report
    console.print("\n[4] Проверка генерации отчета СППР...")
    from ares.ares_core import generate_balance_report

    report = generate_balance_report(eval_res, preset.skills)
    assert report.win_rate_vs_random >= 0, "Win Rate должен быть >= 0"
    assert isinstance(report.recommendations, list), "Рекомендации должны быть списком"
    console.print("[green][OK] Отчет СППР успешно сгенерирован.[/green]")

    # Menu 3 - What-If Delta Logic Parsing
    console.print("\n[Menu 3] Проверка логики парсинга дельт (What-If)...")
    from main import _parse_value

    assert _parse_value("+3", 10) == 13, "+3 не работает"
    assert _parse_value("-5", 10) == 5, "-5 не работает"
    assert _parse_value("-15", 10) == 0, "Ограничение снизу (0) не работает для дельты"
    assert _parse_value("22", 10) == 22, "Абсолютное значение не работает"
    assert _parse_value("-5", 0) == 0, "Ниже нуля не должно уходить"
    console.print("[green][OK] Парсинг дельт работает корректно.[/green]")

    # 5 & 8. Delta Logic & Auto-Patch
    console.print("\n[5 & 8] Проверка дельта-логики и авто-патчинга...")
    from ares.models import BalanceRecommendation
    from ares.rules_manager import apply_balance_recommendations

    rec = BalanceRecommendation(
        skill_name=preset.skills[0].name,
        reason="[TEST]",
        damage_delta=-9999,
        cooldown_delta=1,
        cost_delta=-9999,
    )
    report.recommendations.append(rec)

    patched_preset, applied = apply_balance_recommendations(preset, report, apply_frozen_buffs=True)
    patched_skill = next(s for s in patched_preset.skills if s.name == preset.skills[0].name)
    assert patched_skill.damage >= 0, "Урон не может быть отрицательным"
    assert patched_skill.cost >= 0, "Стоимость не может быть отрицательной"
    console.print("[green][OK] Авто-патчинг корректно применяет дельты и ограничивает значения.[/green]")

    # 6. Export (reports/report.md и reports/report.json)
    console.print("\n[6] Проверка экспорта (reports/report.md, reports/report.json)...")
    from main import export_report
    from rich.prompt import Prompt

    original_ask = Prompt.ask
    try:
        Prompt.ask = lambda *args, **kwargs: "1"
        export_report(report)
        md_path = REPORTS_DIR / "report.md"
        assert md_path.exists() and md_path.stat().st_size > 0, "Файл reports/report.md не создан или пуст"

        Prompt.ask = lambda *args, **kwargs: "2"
        export_report(report)
        json_path = REPORTS_DIR / "report.json"
        assert json_path.exists() and json_path.stat().st_size > 0, "Файл reports/report.json не создан или пуст"
    finally:
        Prompt.ask = original_ask
    console.print("[green][OK] Экспорт отчета в reports/ работает корректно.[/green]")

    # 7. Hot-Reload
    console.print("\n[7] Проверка горячей перезагрузки пресета...")
    from ares.rules_manager import save_rules

    tmp_preset_path = REPORTS_DIR / "test_reload.json"
    patched_preset.name = "HOT_RELOAD_TEST"
    save_rules(patched_preset, tmp_preset_path)
    reloaded_preset = load_rules(tmp_preset_path)
    assert reloaded_preset.name == "HOT_RELOAD_TEST", "Имя пресета не совпадает после перезагрузки"
    tmp_preset_path.unlink(missing_ok=True)
    console.print("[green][OK] Перезагрузка пресета успешна.[/green]")

    # 9. Closed-Loop Optimization
    console.print("\n[9] Проверка автономной оптимизации (Closed-Loop)...")
    from ares.ares_core import run_closed_loop_optimization

    optimized, history = run_closed_loop_optimization(
        preset=preset,
        max_iterations=1,
        target_win_rate_range=(0.0, 100.0),
    )
    assert len(history) == 1, "Должна быть выполнена 1 итерация"
    assert (REPORTS_DIR / "convergence_history.png").exists(), "График сходимости не сгенерирован"
    assert (REPORTS_DIR / "convergence_history.json").exists(), "JSON истории не сгенерирован"
    assert (REPORTS_DIR / "optimized_rules.json").exists(), "Файл reports/optimized_rules.json не сгенерирован"
    console.print("[green][OK] Автономная оптимизация работает штатно.[/green]")

    # 10. CLI Smoke Test (5-шаговое меню и флаг --reliability)
    console.print("\n[10] Проверка CLI интерфейса (Smoke Test)...")
    env_vars = os.environ.copy()
    env_vars["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, str(ROOT_DIR / "main.py")],
        input="0\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT_DIR),
        env=env_vars,
    )
    assert result.returncode == 0, f"CLI завершился с кодом {result.returncode}: {result.stderr}"
    assert "Загрузить пресет правил" in result.stdout, "Отсутствует пункт 1 в меню"
    assert "Запустить симуляцию" in result.stdout, "Отсутствует пункт 2 в меню"
    assert "Отчёт СППР и экспорт результатов" in result.stdout, "Отсутствует пункт 3 в меню"
    assert "Сценарный анализ" in result.stdout, "Отсутствует пункт 4 в меню"
    assert "Авто-ребаланс" in result.stdout, "Отсутствует пункт 5 в меню"
    assert "Выход" in result.stdout, "Отсутствует пункт 0 в меню"
    assert "Оценка надежности ПО" not in result.stdout, "ГОСТ-пункт должен быть вынесен во флаг --reliability"
    console.print("[green][OK] CLI интерфейс запускается и корректно выходит.[/green]")

    console.print("\n[bold green][ALL_TESTS_PASSED] Комплексная проверка пройдена![/bold green]")


if __name__ == "__main__":
    run_tests()
