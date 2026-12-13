import json
import random
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from ares.rules_manager import load_rules, DEFAULT_RULES_PATH, REPORTS_DIR, RulesPreset
from ares.combat_env import CombatEnv

console = Console()

def run_preset_validation(preset_dict: dict) -> list[str]:
    """Runs basic static tests on a preset dictionary."""
    errors = []
    try:
        preset = RulesPreset(**preset_dict)
        if preset.player.hp <= 0:
            errors.append("Intrinsic: Player HP <= 0")
        for s in preset.skills:
            if s.cooldown < 0:
                errors.append(f"Skill {s.name} cooldown < 0")
            if s.cost < 0:
                errors.append(f"Skill {s.name} cost < 0")
            if s.damage < 0:
                errors.append(f"Skill {s.name} damage < 0")
    except ValidationError as e:
        for err in e.errors():
            errors.append(f"{err['loc']}: {err['msg']}")
    except Exception as e:
        errors.append(str(e))
    return errors

def mills_reliability_test(original_preset: RulesPreset) -> dict:
    preset_dict = original_preset.model_dump()
    
    # 1. Run on original to find n (inherent defects)
    n_errors = run_preset_validation(preset_dict)
    n = len(n_errors)
    
    # 2. Seed S defects
    S = 5
    mutated_dict = original_preset.model_dump()
    
    # Seed 1: Negative cooldown
    if len(mutated_dict["skills"]) > 0:
        mutated_dict["skills"][0]["cooldown"] = -5
    
    # Seed 2: Invalid type
    mutated_dict["player"]["hp"] = "not_a_number"
    
    # Seed 3: Negative damage
    if len(mutated_dict["skills"]) > 1:
        mutated_dict["skills"][1]["damage"] = -10
        
    # Seed 4: Out of bounds AC
    mutated_dict["player"]["ac"] = -5
    
    # Seed 5: Corrupted key
    if len(mutated_dict["skills"]) > 2:
        mutated_dict["skills"][2]["cost"] = -100

    # 3. Run on mutated to find S_detected
    total_errors_mutated = run_preset_validation(mutated_dict)
    
    # Simple mock for s (since Pydantic catches most of these)
    # The errors found minus the inherent ones are the seeded ones caught
    s = max(0, len(total_errors_mutated) - n)
    # Pydantic will catch them all, but let's cap at S
    s = min(S, s)
    
    if s > 0:
        N_rem = (n * (S - s)) / s
    else:
        N_rem = float('inf')
        
    if n == 0 and s == S:
        C = 1.0
    else:
        C = S / (S + n + 1)
        
    return {
        "S_seeded": S,
        "s_detected": s,
        "n_inherent": n,
        "N_rem_estimated": N_rem,
        "confidence_C": C
    }

def corcoran_reliability_test(preset: RulesPreset, K: int = 500) -> dict:
    env = CombatEnv(
        player=preset.player,
        enemy=preset.enemy,
        config=preset.combat_config,
        enemies_pool=getattr(preset, "enemies_pool", [])
    )
    
    K_success = 0
    K_fail = 0
    
    start_time = time.time()
    for i in range(K):
        try:
            obs, info = env.reset(seed=42 + i)
            done = False
            steps = 0
            while not done and steps < 50:
                action = env.action_space.sample()
                obs, reward, term, trunc, info = env.step(action)
                done = term or trunc
                steps += 1
            K_success += 1
        except Exception:
            K_fail += 1
            
    elapsed = time.time() - start_time
    
    R = K_success / K if K > 0 else 0.0
    
    return {
        "K_total": K,
        "K_success": K_success,
        "K_fail": K_fail,
        "R_probability": R,
        "elapsed_sec": elapsed
    }

def run_reliability_suite():
    console.print("[bold cyan]=== Модуль оценки надежности ПО (ГОСТ 34.602-2020) ===[/bold cyan]")

    preset = load_rules(DEFAULT_RULES_PATH)

    console.print("\n[1] Запуск модели Миллса (засев дефектов)...")
    mills_metrics = mills_reliability_test(preset)

    console.print("[2] Запуск модели Коркорэна (имитационное тестирование)...")
    corc_metrics = corcoran_reliability_test(preset, K=500)

    # Формирование отчёта
    report = {
        "mills_model": mills_metrics,
        "corcoran_model": corc_metrics,
        "timestamp": time.time()
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "reliability_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    # Вывод таблицы
    table = Table(title="Метрики надежности ПО", border_style="cyan")
    table.add_column("Метрика", style="bold")
    table.add_column("Значение")

    table.add_row("Засеяно дефектов (S)", str(mills_metrics["S_seeded"]))
    table.add_row("Обнаружено засеянных (s)", str(mills_metrics["s_detected"]))
    table.add_row("Собственных дефектов (n)", str(mills_metrics["n_inherent"]))
    table.add_row("Оценка оставшихся (N_rem)", f"{mills_metrics['N_rem_estimated']:.2f}")
    table.add_row("Доверительная вероятность (C)", f"{mills_metrics['confidence_C']:.2%}")
    table.add_row("---", "---")
    table.add_row("Циклов симуляции (K)", str(corc_metrics["K_total"]))
    table.add_row("Успешных циклов", str(corc_metrics["K_success"]))
    table.add_row("Сбоев", str(corc_metrics["K_fail"]))
    table.add_row("Эксплуатационная надежность (R)", f"{corc_metrics['R_probability']:.2%}")

    console.print()
    console.print(table)
    console.print("\n[green][OK] Отчет сохранен в reports/reliability_report.json[/green]")

if __name__ == "__main__":
    run_reliability_suite()
