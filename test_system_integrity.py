import os
import sys
import json
import subprocess
from pathlib import Path
from rich.console import Console

console = Console()

def run_tests():
    console.print("[bold cyan]=== СТАРТ КОМПЛЕКСНОЙ ПРОВЕРКИ СИСТЕМЫ ARES ===[/bold cyan]")
    
    # 1. Preset & Rules
    console.print("\\n[1] Проверка загрузки пресета и Pydantic-схем...")
    from rules_manager import load_rules, DEFAULT_RULES_PATH
    preset = load_rules(DEFAULT_RULES_PATH)
    assert preset.player.hp > 0, "Игрок должен иметь HP > 0"
    assert len(preset.skills) > 0, "Должны быть загружены навыки"
    assert preset.player.ac >= 0, "У игрока должен быть класс брони (AC)"
    console.print("[green]✓ Пресет загружен и провалидирован.[/green]")
    
    # 2. Simulation & Environment
    console.print("\\n[2] Проверка CombatSimulator и CombatEnv...")
    from simulator import CombatSimulator
    from combat_env import CombatEnv
    
    env = CombatEnv(player=preset.player, enemy=preset.enemy, config=preset.combat_config)
    obs, info = env.reset()
    assert len(obs) == env.obs_size, "Неверный размер вектора наблюдений"
    
    # Делаем один шаг
    action = 0 # Первый навык
    obs, reward, terminated, truncated, info = env.step(action)
    assert isinstance(reward, float), "Награда должна быть числом"
    console.print("[green]✓ Среда и симулятор работают корректно.[/green]")
    
    # 3. Train & Eval
    console.print("\\n[3] Проверка обучения и оценки агента (быстрый прогон)...")
    from ares_core import train_agent, evaluate_agent
    
    model = train_agent(
        player=preset.player,
        enemy=preset.enemy,
        config=preset.combat_config,
        total_timesteps=1000
    )
    assert model is not None, "Модель не должна быть пустой"
    
    eval_res = evaluate_agent(
        model=model,
        player=preset.player,
        enemy=preset.enemy,
        config=preset.combat_config,
        n_episodes=5
    )
    assert "random" in eval_res, "Оценка должна содержать ключ 'random'"
    console.print("[green]✓ Обучение и оценка успешно завершены.[/green]")
    
    # 4. DSS Report
    console.print("\\n[4] Проверка генерации отчета СППР...")
    from ares_core import generate_balance_report
    report = generate_balance_report(eval_res, preset.skills)
    assert report.win_rate_vs_random >= 0, "Win Rate должен быть >= 0"
    assert isinstance(report.recommendations, list), "Рекомендации должны быть списком"
    console.print("[green]✓ Отчет СППР успешно сгенерирован.[/green]")
    
    # Menu 3 - What-If Delta Logic Parsing
    console.print("\\n[Menu 3] Проверка логики парсинга дельт (What-If)...")
    from main import _parse_value
    assert _parse_value("+3", 10) == 13, "+3 не работает"
    assert _parse_value("-5", 10) == 5, "-5 не работает"
    assert _parse_value("-15", 10) == 0, "Ограничение снизу (0) не работает для дельты"
    assert _parse_value("22", 10) == 22, "Абсолютное значение не работает"
    assert _parse_value("-5", 0) == 0, "Ниже нуля не должно уходить"
    console.print("[green]✓ Парсинг дельт работает корректно.[/green]")
    
    # 5. Delta Logic & (8) Auto-Patch
    console.print("\\n[5 & 8] Проверка дельта-логики и авто-патчинга...")
    from rules_manager import apply_balance_recommendations
    
    # Добавим фиктивную рекомендацию для проверки лимитов
    from models import BalanceRecommendation
    rec = BalanceRecommendation(
        skill_name=preset.skills[0].name,
        reason="[TEST]",
        damage_delta=-9999, # должно быть clamp(1)
        cooldown_delta=1,
        cost_delta=-9999    # должно быть clamp(0)
    )
    report.recommendations.append(rec)
    
    patched_preset, applied = apply_balance_recommendations(preset, report, apply_frozen_buffs=True)
    patched_skill = next(s for s in patched_preset.skills if s.name == preset.skills[0].name)
    assert patched_skill.damage >= 0, "Урон не может быть отрицательным"
    assert patched_skill.cost >= 0, "Стоимость не может быть отрицательной"
    console.print("[green]✓ Авто-патчинг корректно применяет дельты и ограничивает значения.[/green]")
    
    # 6. Export
    console.print("\\n[6] Проверка экспорта (markdown, json)...")
    from main import export_report
    from rich.prompt import Prompt
    # Mock Prompt.ask
    original_ask = Prompt.ask
    
    # Test Markdown
    Prompt.ask = lambda *args, **kwargs: "1"
    export_report(report)
    assert os.path.exists("report.md"), "Файл MD отчета не создан"
    assert os.path.getsize("report.md") > 0, "Файл MD отчета пуст"
    
    # Test JSON
    Prompt.ask = lambda *args, **kwargs: "2"
    export_report(report)
    assert os.path.exists("report.json"), "Файл JSON отчета не создан"
    assert os.path.getsize("report.json") > 0, "Файл JSON отчета пуст"
    
    Prompt.ask = original_ask
    console.print("[green]✓ Экспорт отчета работает корректно.[/green]")
    
    # 7. Hot-Reload
    console.print("\\n[7] Проверка горячей перезагрузки пресета...")
    # Модифицируем файл и загружаем заново
    from rules_manager import save_rules
    patched_preset.name = "HOT_RELOAD_TEST"
    save_rules(patched_preset, Path("test_reload.json"))
    reloaded_preset = load_rules(Path("test_reload.json"))
    assert reloaded_preset.name == "HOT_RELOAD_TEST", "Имя пресета не совпадает после перезагрузки"
    os.remove("test_reload.json")
    console.print("[green]✓ Перезагрузка пресета успешна.[/green]")
    
    # 9. Closed-Loop Optimization
    console.print("\\n[9] Проверка автономной оптимизации (Closed-Loop)...")
    from ares_core import run_closed_loop_optimization
    
    optimized, history = run_closed_loop_optimization(
        preset=preset,
        max_iterations=1,
        target_win_rate_range=(0.0, 100.0) # Чтобы сразу остановиться
    )
    assert len(history) == 1, "Должна быть выполнена 1 итерация"
    assert os.path.exists("reports/convergence_history.png"), "График сходимости не сгенерирован"
    assert os.path.exists("reports/convergence_history.json"), "JSON истории не сгенерирован"
    console.print("[green]✓ Автономная оптимизация работает штатно.[/green]")
    
    # 10. CLI Smoke Test
    console.print("\\n[10] Проверка CLI интерфейса (Smoke Test)...")
    # Создаем файл с вводом "0" (выход)
    with open("test_input.txt", "w") as f:
        f.write("0\\n")
    
    result = subprocess.run(
        [sys.executable, "main.py"],
        stdin=open("test_input.txt", "r"),
        capture_output=True,
        text=True,
        encoding="utf-8"
    )
    os.remove("test_input.txt")
    
    assert "Автономная оптимизация" in result.stdout, "Отсутствует пункт 7 в меню"
    assert "Выход" in result.stdout, "Отсутствует пункт 0 в меню"
    console.print("[green]✓ CLI интерфейс запускается и корректно выходит.[/green]")
    
    console.print("\\n[bold green][ALL_TESTS_PASSED] Комплексная проверка пройдена![/bold green]")

if __name__ == "__main__":
    run_tests()
