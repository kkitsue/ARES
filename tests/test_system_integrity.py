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

    # 11. Экипировка, расходники, armor_soak, heal_formula, MAP и [BROKEN_CONSUMABLE]
    console.print("\n[11] Проверка экипировки, расходников, armor_soak, лечения и MAP...")
    test_equipment_application_and_idempotency()
    test_consumables_action_masking_and_healing()
    test_armor_soak_physical_vs_magical()
    test_multiple_attack_penalty_map()
    test_broken_consumable_dss_detection()
    test_backward_compatibility_and_authentic_presets()
    test_k_policy_asymmetric_tournament_inference()
    test_roll_d20_advantage_disadvantage_and_cancellation()
    test_range_zones_and_tactical_movement()
    test_off_turn_reactions_counterspell_aoo_and_shield()
    test_party_3v3_aoe_ally_heal_and_action_masking()
    test_nash_equilibrium_solver()
    test_synergy_lift_delta_wr_calculation()
    test_stat_recommendations_generation_and_patching()
    test_excel_and_csv_round_trip_conversion()
    test_cycle_highlighted_synergy_graph_and_heatmap()
    test_battle_replays_and_patch_changelog()
    test_subproc_vec_env_parallel_training()
    console.print("[green][OK] Все механики, СППР 2.0, инструменты и SubprocVecEnv проверены.[/green]")

    console.print("\n[bold green][ALL_TESTS_PASSED] Комплексная проверка пройдена![/bold green]")


# =========================================================================
# Модульные тесты (обнаруживаются pytest)
# =========================================================================

def test_equipment_application_and_idempotency() -> None:
    """Проверяет применение статов, формулы оружия, granted_skill и идемпотентность экипировки."""
    from ares.models import Actor, EquipmentItem, Skill, SkillType

    granted = Skill(
        name="Аура артефакта",
        cost=0,
        damage=10,
        damage_formula="1d8 + 2",
        cooldown=2,
        skill_type=SkillType.MAGICAL,
        resolution_type="auto",
    )
    base_strike = Skill(
        name="Удар оружием",
        cost=0,
        damage=6,
        damage_formula="1d6",
        cooldown=0,
        skill_type=SkillType.PHYSICAL,
        tags=["attack", "weapon"],
        resolution_type="d20_over",
    )
    actor = Actor(
        name="Тестовый боец",
        hp=50,
        max_hp=50,
        ac=10,
        attack_bonus=4,
        save_bonus=2,
        armor_soak=0,
        resources={"action": 1, "fate_points": 2},
        max_resources={"action": 1, "fate_points": 2},
        skills=[base_strike],
        equipment=[
            EquipmentItem(
                name="Латы",
                slot="armor",
                stat_modifiers={"ac": 8, "armor_soak": 2, "max_hp": 10},
            ),
            EquipmentItem(
                name="Меч +1",
                slot="weapon",
                stat_modifiers={"attack_bonus": 1},
                weapon_damage_formula="2d8 + 5",
            ),
            EquipmentItem(
                name="Талисман",
                slot="accessory",
                stat_modifiers={"save_bonus": 2, "fate_points": 1},
                granted_skill=granted,
            ),
        ],
    )

    actor.apply_equipment()
    assert actor.ac == 18, f"Ожидался AC 18, получено {actor.ac}"
    assert actor.attack_bonus == 5, f"Ожидался attack_bonus 5, получено {actor.attack_bonus}"
    assert actor.save_bonus == 4, f"Ожидался save_bonus 4, получено {actor.save_bonus}"
    assert actor.armor_soak == 2, f"Ожидался armor_soak 2, получено {actor.armor_soak}"
    assert actor.max_hp == 60 and actor.hp == 60, "Модификатор max_hp должен увеличивать max_hp и hp"
    assert actor.resources["fate_points"] == 3 and actor.max_resources["fate_points"] == 3
    assert actor.skills[0].damage_formula == "2d8 + 5", "weapon_damage_formula должна переопределять формулу оружия"
    assert any(s.name == "Аура артефакта" for s in actor.skills), "granted_skill должен добавляться бойцу"

    # Повторный вызов не должен удваивать бонусы
    actor.apply_equipment()
    assert actor.ac == 18
    assert actor.attack_bonus == 5
    assert actor.max_hp == 60
    assert len(actor.skills) == 2


def test_consumables_action_masking_and_healing() -> None:
    """Проверяет Action/Observation Space расходников, списание зарядов, action_masks и heal_formula."""
    from ares.combat_env import CombatEnv
    from ares.models import Actor, CombatConfig, ConsumableItem, Skill, SkillType

    strike = Skill(
        name="Удар",
        damage=8,
        skill_type=SkillType.PHYSICAL,
        tags=["attack"],
        resolution_type="auto",
        resource_costs={"action": 1},
    )
    potion_effect = Skill(
        name="Зелье лечения",
        damage=0,
        heal_formula="2d4 + 6",
        skill_type=SkillType.MAGICAL,
        target_self=True,
        resolution_type="auto",
        resource_costs={"bonus_action": 1},
    )
    potion = ConsumableItem(
        name="Зелье лечения",
        quantity=1,
        max_quantity=2,
        resource_costs={"bonus_action": 1},
        effect_skill=potion_effect,
    )

    player = Actor(
        name="Герой",
        hp=50,
        max_hp=50,
        resources={"action": 1, "bonus_action": 1},
        max_resources={"action": 1, "bonus_action": 1},
        resource_regen={"action": 1, "bonus_action": 1},
        skills=[strike],
        inventory=[potion],
    )
    enemy = Actor(
        name="Манекен",
        hp=80,
        max_hp=80,
        resources={"action": 1, "bonus_action": 1},
        max_resources={"action": 1, "bonus_action": 1},
        resource_regen={"action": 1, "bonus_action": 1},
        skills=[strike.model_copy(deep=True)],
    )
    cfg = CombatConfig(max_turns=10, mp_regen=0, is_stochastic=False, max_actions_per_turn=2)

    env = CombatEnv(player=player, enemy=enemy, config=cfg)
    assert env.action_space.n == len(player.skills) + len(player.inventory) + 1
    assert env.skip_action_idx == 2

    obs, _ = env.reset(seed=42)
    assert len(obs) == env.obs_size
    # В obs перед 7 статус-признаками лежит нормализованный заряд расходника: 1 / 2 = 0.5
    inv_idx = env.obs_size - 7 - env.num_items
    assert abs(float(obs[inv_idx]) - 0.5) < 1e-5, f"Ожидался нормализованный заряд 0.5, получено {obs[inv_idx]}"

    # Наносим герою урон и применяем зелье лечения (индекс 1)
    env.sim.player.hp = 35
    mask_before = env.action_masks()
    assert bool(mask_before[1]) is True, "Доступный расходник должен быть разрешён в маске"

    obs_after, _, _, _, info = env.step(1)
    assert info.get("used_consumable") == "Зелье лечения"
    assert env.sim.player.inventory[0].quantity == 0, "Заряд расходника должен уменьшиться до 0"
    assert 35 < env.sim.player.hp <= env.sim.player.max_hp, "Лечение должно восстановить HP без превышения max_hp"
    assert abs(float(obs_after[inv_idx]) - 0.0) < 1e-5, "Нормализованный заряд должен стать 0.0"

    # После обнуления зарядов маска обязана блокировать расходник
    mask_after = env.action_masks()
    assert bool(mask_after[1]) is False, "Израсходованный предмет должен быть заблокирован в action_masks()"


def test_armor_soak_physical_vs_magical() -> None:
    """Проверяет, что armor_soak снижает только физический урон и не влияет на магический."""
    from ares.models import Actor, CombatConfig, Skill, SkillType
    from ares.simulator import CombatSimulator

    phys_skill = Skill(
        name="Физ. удар",
        damage=15,
        damage_formula="15",
        skill_type=SkillType.PHYSICAL,
        resolution_type="auto",
    )
    mag_skill = Skill(
        name="Маг. разряд",
        damage=15,
        damage_formula="15",
        skill_type=SkillType.MAGICAL,
        resolution_type="auto",
    )
    attacker = Actor(name="Атакующий", hp=60, max_hp=60, skills=[phys_skill, mag_skill])
    defender = Actor(name="Бронированный", hp=60, max_hp=60, armor_soak=4, skills=[phys_skill.model_copy(deep=True)])

    sim = CombatSimulator(attacker, defender, CombatConfig(is_stochastic=False), seed=7)
    sim.reset()

    # Физический урон: 15 - 4 = 11
    sim.execute_action(sim.player, sim.enemy, 0)
    assert sim.enemy.hp == 49, f"Ожидалось 49 HP после armor_soak=4, получено {sim.enemy.hp}"

    # Магический урон: 15 (без вычета armor_soak)
    sim.execute_action(sim.player, sim.enemy, 1)
    assert sim.enemy.hp == 34, f"Магический урон не должен снижаться armor_soak, получено {sim.enemy.hp}"


def test_multiple_attack_penalty_map() -> None:
    """Проверяет расчёт штрафа MAP (-5/-10 и -4/-8 для agile) и сброс счётчика в начале хода."""
    from ares.models import Actor, CombatConfig, Skill, SkillType
    from ares.simulator import CombatSimulator

    normal_atk = Skill(
        name="Обычный удар",
        damage=10,
        skill_type=SkillType.PHYSICAL,
        tags=["attack"],
        resolution_type="d20_over",
        resource_costs={"action_points": 1},
    )
    agile_atk = Skill(
        name="Быстрый выпад",
        damage=8,
        skill_type=SkillType.PHYSICAL,
        tags=["attack", "agile"],
        resolution_type="d20_over",
        resource_costs={"action_points": 1},
    )
    buff_skill = Skill(
        name="Стойка",
        damage=0,
        skill_type=SkillType.PHYSICAL,
        tags=["defense"],
        target_self=True,
        resolution_type="auto",
        resource_costs={"action_points": 1},
    )

    hero = Actor(
        name="Боец PF2e",
        hp=80,
        max_hp=80,
        ac=16,
        attack_bonus=10,
        resources={"action_points": 3},
        max_resources={"action_points": 3},
        resource_regen={"action_points": 3},
        skills=[normal_atk, agile_atk, buff_skill],
    )
    foe = Actor(
        name="Цель",
        hp=120,
        max_hp=120,
        ac=16,
        attack_bonus=10,
        resources={"action_points": 3},
        max_resources={"action_points": 3},
        resource_regen={"action_points": 3},
        skills=[normal_atk.model_copy(deep=True)],
    )

    # При enable_map=True штрафы растут от числа атак за ход
    sim = CombatSimulator(
        hero,
        foe,
        CombatConfig(is_stochastic=True, max_actions_per_turn=3, enable_map=True),
        seed=101,
    )
    sim.reset()

    assert sim.get_map_penalty(sim.player, sim.player.skills[0]) == 0
    assert sim.get_map_penalty(sim.player, sim.player.skills[1]) == 0

    # Не-атакующий навык не увеличивает счётчик атак
    sim.execute_action(sim.player, sim.enemy, 2)
    assert sim.player_attacks_this_turn == 0
    assert sim.get_map_penalty(sim.player, sim.player.skills[0]) == 0

    # 1-я атака -> счётчик = 1 -> следующая обычная -5, agile -4
    sim.execute_action(sim.player, sim.enemy, 0)
    assert sim.player_attacks_this_turn == 1
    assert sim.get_map_penalty(sim.player, sim.player.skills[0]) == -5
    assert sim.get_map_penalty(sim.player, sim.player.skills[1]) == -4

    # 2-я атака -> счётчик = 2 -> третья обычная -10, agile -8
    sim.execute_action(sim.player, sim.enemy, 1)
    assert sim.player_attacks_this_turn == 2
    assert sim.get_map_penalty(sim.player, sim.player.skills[0]) == -10
    assert sim.get_map_penalty(sim.player, sim.player.skills[1]) == -8

    # Сброс в начале следующего хода
    sim.start_turn_phase(sim.player)
    assert sim.player_attacks_this_turn == 0
    assert sim.get_map_penalty(sim.player, sim.player.skills[0]) == 0

    # При enable_map=False штраф всегда 0
    sim_no_map = CombatSimulator(
        hero,
        foe,
        CombatConfig(is_stochastic=True, max_actions_per_turn=3, enable_map=False),
        seed=101,
    )
    sim_no_map.reset()
    sim_no_map.execute_action(sim_no_map.player, sim_no_map.enemy, 0)
    assert sim_no_map.get_map_penalty(sim_no_map.player, sim_no_map.player.skills[0]) == 0


def test_broken_consumable_dss_detection() -> None:
    """Проверяет выявление аномалии [BROKEN_CONSUMABLE] в generate_balance_report()."""
    from ares.ares_core import generate_balance_report
    from ares.models import Skill, SkillType

    skills = [
        Skill(name="Удар А", damage=12, skill_type=SkillType.PHYSICAL),
        Skill(name="Удар Б", damage=14, skill_type=SkillType.MAGICAL),
    ]
    eval_results = {
        "random": {
            "win_rate": 85.0,
            "avg_ttk": 3.5,
            "skill_usage": {0: 0.5, 1: 0.5},
            "skip_rate": 0.0,
            "stun_rate_in_wins": 0.0,
            "transition_counts": {},
            "consumable_stats": {
                "Эликсир бессмертия": {
                    "battle_usage_rate": 0.92,
                    "action_share": 0.25,
                    "battles_with": 92,
                    "wins_with": 88,
                    "ttk_sum_with": 310,
                    "battles_without": 8,
                    "wins_without": 2,
                    "ttk_sum_without": 56,
                },
                "Обычный бинт": {
                    "battle_usage_rate": 0.40,
                    "action_share": 0.05,
                    "battles_with": 40,
                    "wins_with": 22,
                    "ttk_sum_with": 200,
                    "battles_without": 60,
                    "wins_without": 30,
                    "ttk_sum_without": 300,
                },
            },
        },
        "greedy": {
            "win_rate": 80.0,
            "avg_ttk": 4.0,
            "skill_usage": {0: 0.5, 1: 0.5},
            "skip_rate": 0.0,
            "stun_rate_in_wins": 0.0,
            "transition_counts": {},
            "consumable_stats": {
                "Эликсир бессмертия": {
                    "battle_usage_rate": 0.90,
                    "action_share": 0.22,
                    "battles_with": 90,
                    "wins_with": 84,
                    "ttk_sum_with": 340,
                    "battles_without": 10,
                    "wins_without": 2,
                    "ttk_sum_without": 75,
                },
                "Обычный бинт": {
                    "battle_usage_rate": 0.35,
                    "action_share": 0.04,
                    "battles_with": 35,
                    "wins_with": 18,
                    "ttk_sum_with": 180,
                    "battles_without": 65,
                    "wins_without": 32,
                    "ttk_sum_without": 320,
                },
            },
        },
        "mirror": {
            "win_rate": 50.0,
            "avg_ttk": 5.0,
            "skill_usage": {0: 0.5, 1: 0.5},
            "skip_rate": 0.0,
            "stun_rate_in_wins": 0.0,
            "transition_counts": {},
            "consumable_stats": {},
        },
    }

    report = generate_balance_report(eval_results, skills)
    assert "Эликсир бессмертия" in report.consumable_usage
    assert "[ITEM] Эликсир бессмертия" in report.skill_usage
    assert "Эликсир бессмертия" in report.broken_consumables
    assert "Обычный бинт" not in report.broken_consumables
    assert any(
        "[BROKEN_CONSUMABLE]" in r.reason and "Эликсир бессмертия" in r.skill_name
        for r in report.recommendations
    ), "Должна быть сформирована рекомендация с тегом [BROKEN_CONSUMABLE]"


def test_backward_compatibility_and_authentic_presets() -> None:
    """Проверяет обратную совместимость старых JSON и аутентичность обновлённых пресетов."""
    from ares.rules_manager import load_rules

    # Старые пресеты без equipment/inventory/enable_map валидируются без ошибок
    for legacy_name in ("default_rules.json", "massive_rules.json"):
        legacy = load_rules(legacy_name)
        p = legacy.build_player()
        assert p.equipment == []
        assert p.inventory == []
        assert p.armor_soak == 0
        assert legacy.combat_config.enable_map is False

    # D&D 5e 5-го уровня (компендиум 8 архетипов)
    dnd = load_rules("dnd_archetypes.json")
    assert dnd.combat_config.max_actions_per_turn == 2
    assert dnd.combat_config.max_turns == 40
    assert len(dnd.archetypes) == 8
    assert sum(len(a.equipment) for a in dnd.archetypes) >= 20
    assert sum(len(a.inventory) for a in dnd.archetypes) >= 10
    assert sum(len(a.skills) + sum(1 for e in a.equipment if e.granted_skill) for a in dnd.archetypes) >= 35
    warrior = dnd.build_player()
    assert warrior.ac == 20, f"У Воина в латах + щит ожидался AC 20, получено {warrior.ac}"
    assert warrior.attack_bonus == 8, f"У Воина с мечом +1 ожидался attack_bonus 8, получено {warrior.attack_bonus}"
    assert any(it.name == "Зелье лечения" and it.quantity == 2 for it in warrior.inventory)
    wizard = dnd.build_enemy()
    assert wizard.resources["slot_1"] == 4
    assert wizard.resources["slot_2"] == 3
    assert wizard.resources["slot_3"] == 2
    assert "slot_1" not in wizard.resource_regen and "slot_3" not in wizard.resource_regen

    # Pathfinder 2e Remaster (8 архетипов, 3 AP + MAP)
    pf2e = load_rules("pf2e_3action_rules.json")
    assert pf2e.combat_config.enable_map is True
    assert pf2e.combat_config.max_actions_per_turn == 3
    assert pf2e.combat_config.max_turns == 40
    assert len(pf2e.archetypes) == 8
    assert sum(len(a.equipment) for a in pf2e.archetypes) >= 20
    assert sum(len(a.inventory) for a in pf2e.archetypes) >= 10
    assert sum(len(a.skills) + sum(1 for e in a.equipment if e.granted_skill) for a in pf2e.archetypes) >= 35
    pf_player = pf2e.build_player()
    assert pf_player.resources["action_points"] == 3
    assert any("Малый эликсир жизни" == it.name for it in pf_player.inventory)
    assert any("agile" in s.tags for a in pf2e.archetypes for s in a.skills)

    # Dark Fantasy: 4 d100_under + 4 dice_pool (компендиум 8 архетипов)
    d100 = load_rules("d100_pool_rules.json")
    assert d100.combat_config.max_turns == 40
    assert len(d100.archetypes) == 8
    assert sum(len(a.equipment) for a in d100.archetypes) >= 20
    assert sum(len(a.inventory) for a in d100.archetypes) >= 10
    assert sum(len(a.skills) + sum(1 for e in a.equipment if e.granted_skill) for a in d100.archetypes) >= 35
    hunter = d100.build_player()
    occultist = d100.build_enemy()
    assert hunter.armor_soak == 4, f"Ожидался armor_soak 4 у Охотника, получено {hunter.armor_soak}"
    assert hunter.resources["fate_points"] == 4
    assert any(it.name == "Целебная припарка" for it in hunter.inventory)
    assert any(s.resolution_type == "dice_pool" and s.resolution_params.get("pool_size") == 7 for s in occultist.skills)
    assert any(s.name == "Печать Затмения (7d10>=7)" for s in occultist.skills), "granted_skill Гримуара должен примениться"


def test_k_policy_asymmetric_tournament_inference() -> None:
    """Проверяет обучение K универсальных политик и инференс матрицы K x K при разном числе навыков и предметов."""
    from ares.rules_manager import load_rules
    from ares.tournament import run_round_robin_tournament

    # Берём Воина (5 навыков после артефакта, 2 расходника) и Волшебника (6 навыков после артефакта, 3 расходника)
    dnd = load_rules("dnd_archetypes.json")
    pair = [dnd.archetypes[0], dnd.archetypes[5]]
    res = run_round_robin_tournament(
        pair,
        config=dnd.combat_config,
        n_episodes=6,
        timesteps=256,
        export_artifacts=False,
    )
    assert len(res["matrix"]) == 2 and len(res["matrix"][0]) == 2
    for row in res["matrix"]:
        for val in row:
            assert 0.0 <= val <= 100.0


def test_roll_d20_advantage_disadvantage_and_cancellation() -> None:
    """Проверяет roll_d20 (normal/advantage/disadvantage), ranged_in_melee_penalty и взаимное гашение."""
    import random
    from ares.dice_engine import roll_d20
    from ares.models import Actor, CombatConfig, EffectType, RangeZone, Skill, SkillType, StatusEffect
    from ares.simulator import CombatSimulator

    # Проверка roll_d20 на фиксированных сидах
    rng_adv = random.Random(1234)
    val_adv, str_adv = roll_d20("advantage", rng_adv)
    rng_check = random.Random(1234)
    d1, d2 = rng_check.randint(1, 20), rng_check.randint(1, 20)
    assert val_adv == max(d1, d2)
    assert str_adv == f"[2d20 adv({d1}, {d2}) = {val_adv}]"

    rng_dis = random.Random(1234)
    val_dis, str_dis = roll_d20("disadvantage", rng_dis)
    assert val_dis == min(d1, d2)
    assert str_dis == f"[2d20 dis({d1}, {d2}) = {val_dis}]"

    rng_norm = random.Random(1234)
    val_norm, str_norm = roll_d20("normal", rng_norm)
    assert val_norm == d1 and str_norm == f"[1d20({d1}) = {d1}]"

    # Проверка определения режима и взаимного гашения в CombatSimulator
    ranged_shot = Skill(
        name="Выстрел из лука",
        damage=10,
        skill_type=SkillType.PHYSICAL,
        tags=["attack"],
        ranged_in_melee_penalty=True,
        resolution_type="d20_over",
    )
    archer = Actor(name="Лучник", hp=40, max_hp=40, zone=RangeZone.MELEE, skills=[ranged_shot])
    target = Actor(name="Цель", hp=40, max_hp=40, zone=RangeZone.MELEE, skills=[ranged_shot.model_copy(deep=True)])
    sim = CombatSimulator(archer, target, CombatConfig(is_stochastic=True), seed=7)

    # Оба в MELEE + ranged_in_melee_penalty -> disadvantage
    assert sim.determine_d20_mode(sim.player, sim.enemy, sim.player.skills[0]) == "disadvantage"

    # Добавляем атакующему ADVANTAGE_NEXT -> взаимное гашение с ranged_in_melee_penalty -> normal
    sim.player.active_effects.append(
        StatusEffect(name="Преимущество", effect_type=EffectType.ADVANTAGE_NEXT, value=0, duration=1)
    )
    assert sim.determine_d20_mode(sim.player, sim.enemy, sim.player.skills[0]) == "normal"

    # При consume=True ADVANTAGE_NEXT снимается после броска
    sim.player.zone = RangeZone.RANGED
    assert sim.determine_d20_mode(sim.player, sim.enemy, sim.player.skills[0], consume=True) == "advantage"
    assert not any(e.effect_type == EffectType.ADVANTAGE_NEXT for e in sim.player.active_effects)

    # Наличие DISADVANTAGE_NEXT у цели даёт помеху
    sim.enemy.active_effects.append(
        StatusEffect(name="Уклонение", effect_type=EffectType.DISADVANTAGE_NEXT, value=0, duration=1)
    )
    assert sim.determine_d20_mode(sim.player, sim.enemy, sim.player.skills[0]) == "disadvantage"


def test_range_zones_and_tactical_movement() -> None:
    """Проверяет зоны дистанции MELEE/MID/RANGED, проверку min_range..max_range и маневры advance/retreat."""
    from ares.models import Actor, CombatConfig, RangeZone, Skill, SkillType
    from ares.simulator import CombatSimulator

    melee_slash = Skill(
        name="Удар мечом",
        damage=12,
        skill_type=SkillType.PHYSICAL,
        min_range=RangeZone.MELEE,
        max_range=RangeZone.MELEE,
        resource_costs={"action": 1},
    )
    sniper_shot = Skill(
        name="Дальний выстрел",
        damage=12,
        skill_type=SkillType.PHYSICAL,
        min_range=RangeZone.MID,
        max_range=RangeZone.RANGED,
        resource_costs={"action": 1},
    )

    knight = Actor(
        name="Рыцарь",
        hp=50,
        max_hp=50,
        zone=RangeZone.RANGED,
        resources={"action": 2},
        max_resources={"action": 2},
        resource_regen={"action": 2},
        skills=[melee_slash, sniper_shot],
    )
    goblin = Actor(
        name="Гоблин",
        hp=40,
        max_hp=40,
        zone=RangeZone.MELEE,
        resources={"action": 1},
        max_resources={"action": 1},
        skills=[melee_slash.model_copy(deep=True)],
    )
    sim = CombatSimulator(knight, goblin, CombatConfig(is_stochastic=False), seed=11)

    # Дистанция |RANGED(2) - MELEE(0)| = 2: ближний удар недоступен, дальний выстрел доступен
    assert sim.get_distance(sim.player, sim.enemy) == 2
    mask = sim.get_valid_actions(sim.player)
    assert mask[0] is False, "Навык max_range=MELEE должен быть заблокирован на дистанции 2"
    assert mask[1] is True, "Навык min_range=MID..RANGED должен быть доступен на дистанции 2"

    # Два сближения (advance): RANGED -> MID -> MELEE
    assert sim.execute_move(sim.player, "advance") is True
    assert sim.player.zone == RangeZone.MID
    assert sim.execute_move(sim.player, "advance") is True
    assert sim.player.zone == RangeZone.MELEE
    assert sim.player.resources["action"] == 0

    # Восстанавливаем действия: теперь на дистанции 0 доступен ближний удар, а sniper (min=MID) заблокирован
    sim.start_turn_phase(sim.player)
    mask_melee = sim.get_valid_actions(sim.player)
    assert mask_melee[0] is True, "В зоне MELEE ближний удар должен стать доступным"
    assert mask_melee[1] is False, "Навык с min_range=MID должен быть заблокирован вплотную (dist=0)"

    # Отход (retreat): MELEE -> MID
    assert sim.execute_move(sim.player, "retreat") is True
    assert sim.player.zone == RangeZone.MID


def test_off_turn_reactions_counterspell_aoo_and_shield() -> None:
    """Проверяет реакции вне хода: Контрзаклинание, Атаку по возможности и Реактивный Щит (+5 AC)."""
    from ares.models import Actor, CombatConfig, RangeZone, Skill, SkillType
    from ares.simulator import CombatSimulator

    fireball = Skill(
        name="Огненный шар",
        damage=25,
        damage_formula="25",
        skill_type=SkillType.MAGICAL,
        tags=["spell"],
        resolution_type="auto",
        resource_costs={"action": 1},
    )
    counterspell = Skill(
        name="Контрзаклинание",
        damage=0,
        skill_type=SkillType.MAGICAL,
        tags=["spell"],
        is_reaction=True,
        reaction_trigger="on_enemy_spell",
        resolution_type="auto",
        resource_costs={"reaction": 1},
    )
    aoo = Skill(
        name="Атака по возможности",
        damage=12,
        damage_formula="12",
        skill_type=SkillType.PHYSICAL,
        tags=["attack"],
        min_range=RangeZone.MELEE,
        max_range=RangeZone.MELEE,
        is_reaction=True,
        reaction_trigger="on_enemy_retreat",
        resolution_type="auto",
        resource_costs={"reaction": 1},
    )
    react_shield = Skill(
        name="Реактивный Щит",
        damage=0,
        skill_type=SkillType.MAGICAL,
        tags=["spell"],
        target_scope="self",
        is_reaction=True,
        reaction_trigger="on_hit_taken",
        resolution_type="auto",
        resolution_params={"ac_bonus": 5},
        resource_costs={"reaction": 1},
    )

    caster = Actor(
        name="Маг",
        hp=40,
        max_hp=40,
        zone=RangeZone.MELEE,
        resources={"action": 2, "reaction": 1},
        max_resources={"action": 2, "reaction": 1},
        resource_regen={"action": 2, "reaction": 1},
        skills=[fireball],
    )
    defender = Actor(
        name="Страж-Чародей",
        hp=50,
        max_hp=50,
        ac=12,
        zone=RangeZone.MELEE,
        resources={"action": 1, "reaction": 1},
        max_resources={"action": 1, "reaction": 1},
        resource_regen={"action": 1, "reaction": 1},
        skills=[counterspell, aoo, react_shield],
    )

    # 1. Контрзаклинание отменяет заклинание и тратит reaction
    sim = CombatSimulator(caster, defender, CombatConfig(is_stochastic=False), seed=5)
    dmg = sim.execute_action(sim.player, sim.enemy, 0)
    assert dmg == 0 and sim.enemy.hp == 50, "Контрзаклинание обязано отменить урон заклинания"
    assert sim.enemy.resources["reaction"] == 0, "Реакция должна быть израсходована"
    assert any("ОТМЕНЕНО" in entry for entry in sim.combat_log)

    # 2. Восстанавливаем reaction в начале хода Стража -> отход Мага из MELEE вызывает Атаку по возможности
    sim.start_turn_phase(sim.enemy)
    assert sim.enemy.resources["reaction"] == 1
    moved = sim.execute_move(sim.player, "retreat")
    assert moved is True and sim.player.zone == RangeZone.MID
    assert sim.player.hp == 28, f"Атака по возможности (12 урона) должна снизить HP до 28, получено {sim.player.hp}"
    assert sim.enemy.resources["reaction"] == 0

    # 3. Реакция on_hit_taken (+5 AC) отражает пограничное попадание и держит бонус до начала хода
    sim.start_turn_phase(sim.enemy)
    blocked, new_ac = sim._try_hit_taken_reaction(sim.player, sim.enemy, total_attack=15, base_ac=12, verbose=False)
    assert blocked is True and new_ac == 17 and sim.get_effective_ac(sim.enemy) == 17
    sim.start_turn_phase(sim.enemy)
    assert sim.get_effective_ac(sim.enemy) == 12, "Временный бонус AC от реакции должен сброситься в начале хода"


def test_party_3v3_aoe_ally_heal_and_action_masking() -> None:
    """Проверяет отрядный бой 3×3: AoE, лечение союзника, маскирование [Action×Target] и шаг CombatEnv."""
    from ares.combat_env import CombatEnv
    from ares.rules_manager import load_rules

    preset = load_rules("party_tactical_3v3.json")
    assert preset.is_party_preset() is True
    allies = preset.build_player_party()
    enemies = preset.build_enemy_party()
    assert len(allies) == 3 and len(enemies) == 3

    env = CombatEnv(allies=allies, enemies=enemies, config=preset.combat_config)
    assert env.is_party_mode is True
    assert env.action_space.n == env.total_action_slots * env.max_targets + 1

    obs, _ = env.reset(seed=42)
    assert len(obs) == env.obs_size

    # Активный союзник 0: Танк-Страж в MELEE.
    # Удар топором (слот 0, max_range=MELEE): доступен ТОЛЬКО по Орку (target 0 в MELEE),
    # но заблокирован по Гоблину (MID, dist=1) и Некроманту (RANGED, dist=2)!
    mask_tank = env.action_masks()
    assert bool(mask_tank[0 * env.max_targets + 0]) is True, "Танк должен доставать Орка в MELEE"
    assert bool(mask_tank[0 * env.max_targets + 1]) is False, "Топор (MELEE) не должен доставать Гоблина в MID"
    assert bool(mask_tank[0 * env.max_targets + 2]) is False, "Топор (MELEE) не должен доставать Некроманта в RANGED"
    # Провокация (слот 1, target_scope=self): разрешён ТОЛЬКО target_slot == 0
    assert bool(mask_tank[1 * env.max_targets + 0]) is True
    assert bool(mask_tank[1 * env.max_targets + 1]) is False
    assert bool(mask_tank[1 * env.max_targets + 2]) is False
    # Реакция (слот 4, is_reaction=True): заблокирована в свой ход
    assert not any(bool(mask_tank[4 * env.max_targets + t]) for t in range(env.max_targets))
    # Перемещение: из MELEE можно retreat (слот move_retreat, target 0), но нельзя advance
    assert bool(mask_tank[env.move_advance_slot * env.max_targets]) is False
    assert bool(mask_tank[env.move_retreat_slot * env.max_targets]) is True

    # Отключаем реакцию Контрзаклинания Некроманта, чтобы изолированно проверить лечение и AoE
    env.sim.enemies[2].resources["reaction"] = 0

    # Проверка лечения союзника Жрецом (союзник 1 -> лечит раненого Танка 0)
    tank = env.sim.allies[0]
    healer = env.sim.allies[1]
    mage = env.sim.allies[2]
    tank.hp = 30
    env.sim.execute_action(healer, tank, 0)  # Лечение ран (single_ally)
    assert tank.hp > 30, "Жрец должен восстановить HP раненому союзнику-Танку"

    # Проверка AoE-Огненного шара Мага (урон по всем 3 врагам)
    hp_before = [e.hp for e in env.sim.enemies]
    total_aoe_dmg = env.sim.execute_action(mage, env.sim.enemies[0], 1)  # Огненный шар (all_enemies)
    assert total_aoe_dmg > 0
    assert all(e.hp < before for e, before in zip(env.sim.enemies, hp_before)), (
        "AoE-Огненный шар должен нанести урон всем трём живым противникам"
    )

    # Проверка полного цикла step() в командном режиме 3×3 без исключений
    obs, _ = env.reset(seed=99)
    for _ in range(15):
        m = env.action_masks()
        valid_acts = [i for i, ok in enumerate(m) if ok]
        obs, reward, term, trunc, _info = env.step(valid_acts[0])
        assert len(obs) == env.obs_size
        if term or trunc:
            break


def test_nash_equilibrium_solver() -> None:
    """Проверяет LP-солвер Нэша на игре Камень-Ножницы-Бумага и вытеснении доминируемого класса."""
    from ares.tournament import compute_nash_equilibrium

    # 1. Камень-Ножницы-Бумага -> равные доли ~33.33%
    rps_names = ["Камень", "Ножницы", "Бумага"]
    rps_matrix = [
        [50.0, 100.0, 0.0],
        [0.0, 50.0, 100.0],
        [100.0, 0.0, 50.0],
    ]
    res_rps = compute_nash_equilibrium(rps_names, rps_matrix)
    for name in rps_names:
        assert abs(res_rps["equilibrium_shares"][name] - 33.33) < 0.2, (
            f"Для КНБ ожидалась доля ~33.33% у {name}, получено {res_rps['equilibrium_shares']}"
        )
    assert abs(res_rps["game_value"]) < 1e-4
    assert res_rps["extinct_archetypes"] == []
    assert len(res_rps["dominant_meta"]) == 3

    # 2. КНБ + строго доминируемый 4-й архетип -> доля 0.0% и попадание в extinct_archetypes
    dom_names = ["Камень", "Ножницы", "Бумага", "Слабый"]
    dom_matrix = [
        [50.0, 100.0, 0.0, 90.0],
        [0.0, 50.0, 100.0, 90.0],
        [100.0, 0.0, 50.0, 90.0],
        [10.0, 10.0, 10.0, 50.0],
    ]
    res_dom = compute_nash_equilibrium(dom_names, dom_matrix)
    assert res_dom["equilibrium_shares"]["Слабый"] == 0.0
    assert "Слабый" in res_dom["extinct_archetypes"]
    assert "Слабый" not in res_dom["dominant_meta"]
    assert abs(sum(res_dom["equilibrium_shares"].values()) - 100.0) < 0.2
    assert "вытеснены (0%): Слабый" in res_dom["summary"]


def test_synergy_lift_delta_wr_calculation() -> None:
    """Проверяет расчёт Synergy Lift (ΔWR) и диагностику [HIGH_SYNERGY_LIFT] на синтетических траекториях."""
    from ares.ares_core import compute_synergy_lifts, generate_balance_report
    from ares.models import Skill, SkillType

    skills = [
        Skill(name="Метка", damage=6, skill_type=SkillType.PHYSICAL),
        Skill(name="Казнь", damage=16, skill_type=SkillType.PHYSICAL),
        Skill(name="Тычок", damage=8, skill_type=SkillType.PHYSICAL),
    ]
    # 6 побед с комбо Метка -> Казнь, 6 боёв без комбо (1 победа, 5 поражений)
    # Итого WR_with = 100.0%, WR_without = 16.67%, ΔWR = +83.33%
    # Редкая пара Тычок -> Метка (1 бой) должна отфильтроваться по sample_with < 3
    trajectories = [
        (["Метка", "Казнь"], True),
        (["Метка", "Казнь", "Тычок"], True),
        (["Метка", "Казнь"], True),
        (["Метка", "Казнь"], True),
        (["Метка", "Казнь"], True),
        (["Метка", "Казнь"], True),
        (["Тычок", "Тычок"], True),
        (["Тычок", "Тычок"], False),
        (["Тычок", "Тычок"], False),
        (["Тычок", "Тычок"], False),
        (["Тычок", "Тычок"], False),
        (["Тычок", "Метка"], False),
    ]
    eval_results = {
        "random": {
            "win_rate": 72.0,
            "avg_ttk": 6.0,
            "skill_usage": {0: 0.30, 1: 0.30, 2: 0.40},
            "skip_rate": 0.0,
            "stun_rate_in_wins": 0.0,
            "transition_counts": {},
            "episode_trajectories": trajectories,
        },
        "greedy": {
            "win_rate": 68.0,
            "avg_ttk": 6.5,
            "skill_usage": {0: 0.30, 1: 0.30, 2: 0.40},
            "skip_rate": 0.0,
            "stun_rate_in_wins": 0.0,
            "transition_counts": {},
        },
        "mirror": {
            "win_rate": 50.0,
            "avg_ttk": 7.0,
            "skill_usage": {0: 0.30, 1: 0.30, 2: 0.40},
            "skip_rate": 0.0,
            "stun_rate_in_wins": 0.0,
            "transition_counts": {},
        },
    }

    lifts = compute_synergy_lifts(eval_results, min_sample=3)
    assert len(lifts) >= 1
    top = lifts[0]
    assert top.source_skill == "Метка" and top.target_skill == "Казнь"
    assert top.sample_with == 6 and top.sample_without == 6
    assert abs(top.wr_with - 100.0) < 0.01
    assert abs(top.wr_without - 16.67) < 0.1
    assert top.lift_wr > 80.0
    assert not any(it.source_skill == "Тычок" and it.target_skill == "Метка" for it in lifts)

    report = generate_balance_report(eval_results, skills, export_graph=False)
    assert len(report.synergy_lifts) >= 1
    assert any("[HIGH_SYNERGY_LIFT]" in rec.reason for rec in report.recommendations), (
        "При ΔWR >= 15% и Avg WR >= 65% должен выставляться тег [HIGH_SYNERGY_LIFT]"
    )


def test_stat_recommendations_generation_and_patching() -> None:
    """Проверяет генерацию и применение StatRecommendation (max_hp, ac, armor_soak, resource_regen)."""
    from ares.ares_core import generate_balance_report
    from ares.models import Actor, Skill, SkillType
    from ares.rules_manager import RulesPreset, apply_balance_recommendations

    skills = [
        Skill(name="Удар 1", damage=10, skill_type=SkillType.PHYSICAL),
        Skill(name="Удар 2", damage=10, skill_type=SkillType.PHYSICAL),
        Skill(name="Удар 3", damage=10, skill_type=SkillType.PHYSICAL),
    ]
    even_usage = {0: 0.34, 1: 0.33, 2: 0.33}

    # 1. [STAT_OVER_TANKY]: WR >= 70% и TTK >= 16 -> снижение max_hp и armor_soak
    tank = Actor(
        name="Танк-Тест",
        hp=100,
        max_hp=100,
        ac=18,
        armor_soak=3,
        resources={"mp": 30},
        max_resources={"mp": 30},
        resource_regen={"mp": 4},
        skills=skills,
    )
    eval_tanky = {
        "random": {"win_rate": 80.0, "avg_ttk": 18.0, "skill_usage": even_usage, "skip_rate": 0.0, "stun_rate_in_wins": 0.0, "transition_counts": {}},
        "greedy": {"win_rate": 74.0, "avg_ttk": 17.0, "skill_usage": even_usage, "skip_rate": 0.0, "stun_rate_in_wins": 0.0, "transition_counts": {}},
        "mirror": {"win_rate": 50.0, "avg_ttk": 16.0, "skill_usage": even_usage, "skip_rate": 0.0, "stun_rate_in_wins": 0.0, "transition_counts": {}},
    }
    rep_tanky = generate_balance_report(eval_tanky, skills, export_graph=False, actor=tank)
    stat_names_tanky = {s.stat_name for s in rep_tanky.stat_recommendations}
    assert "max_hp" in stat_names_tanky and "armor_soak" in stat_names_tanky
    assert all("[STAT_OVER_TANKY]" in s.reason for s in rep_tanky.stat_recommendations)

    preset_tanky = RulesPreset(name="tanky_test", player=tank, enemy=tank.model_copy(deep=True), skills=[])
    patched_tanky, diffs = apply_balance_recommendations(preset_tanky, rep_tanky, apply_frozen_buffs=False)
    assert patched_tanky.player.max_hp == 90 and patched_tanky.player.hp == 90
    assert patched_tanky.player.armor_soak == 2
    assert any("[STAT]" in d for d in diffs)

    # 2. [STAT_DOMINANT_CHASSIS]: WR >= 72%, TTK < 16, без одиночного имба-навыка -> max_hp (-8%) и ac (-1)
    chassis = Actor(name="Шасси-Тест", hp=80, max_hp=80, ac=15, armor_soak=0, skills=skills)
    eval_dom = {
        "random": {"win_rate": 78.0, "avg_ttk": 8.0, "skill_usage": even_usage, "skip_rate": 0.0, "stun_rate_in_wins": 0.0, "transition_counts": {}},
        "greedy": {"win_rate": 74.0, "avg_ttk": 9.0, "skill_usage": even_usage, "skip_rate": 0.0, "stun_rate_in_wins": 0.0, "transition_counts": {}},
        "mirror": {"win_rate": 50.0, "avg_ttk": 8.5, "skill_usage": even_usage, "skip_rate": 0.0, "stun_rate_in_wins": 0.0, "transition_counts": {}},
    }
    rep_dom = generate_balance_report(eval_dom, skills, export_graph=False, actor=chassis)
    assert any(s.stat_name == "ac" and s.delta == -1.0 and "[STAT_DOMINANT_CHASSIS]" in s.reason for s in rep_dom.stat_recommendations)
    preset_dom = RulesPreset(name="dom_test", player=chassis, enemy=chassis.model_copy(deep=True), skills=[])
    patched_dom, _ = apply_balance_recommendations(preset_dom, rep_dom, apply_frozen_buffs=False)
    assert patched_dom.player.ac == 14
    assert patched_dom.player.max_hp < 80 and patched_dom.player.hp == patched_dom.player.max_hp

    # 3. [STAT_UNDERPOWERED_CHASSIS]: WR <= 30% -> max_hp (+12%) и resource_regen (+1)
    weak = Actor(
        name="Слабый-Тест",
        hp=50,
        max_hp=50,
        ac=12,
        resources={"mp": 30},
        max_resources={"mp": 30},
        resource_regen={"mp": 3},
        skills=skills,
    )
    eval_weak = {
        "random": {"win_rate": 25.0, "avg_ttk": 7.0, "skill_usage": even_usage, "skip_rate": 0.0, "stun_rate_in_wins": 0.0, "transition_counts": {}},
        "greedy": {"win_rate": 15.0, "avg_ttk": 6.0, "skill_usage": even_usage, "skip_rate": 0.0, "stun_rate_in_wins": 0.0, "transition_counts": {}},
        "mirror": {"win_rate": 50.0, "avg_ttk": 7.0, "skill_usage": even_usage, "skip_rate": 0.0, "stun_rate_in_wins": 0.0, "transition_counts": {}},
    }
    rep_weak = generate_balance_report(eval_weak, skills, export_graph=False, actor=weak)
    assert any(s.stat_name == "max_hp" and s.delta >= 5.0 and "[STAT_UNDERPOWERED_CHASSIS]" in s.reason for s in rep_weak.stat_recommendations)
    assert any(s.stat_name == "resource_regen" and s.delta == 1.0 for s in rep_weak.stat_recommendations)
    preset_weak = RulesPreset(name="weak_test", player=weak, enemy=weak.model_copy(deep=True), skills=[])
    patched_weak, _ = apply_balance_recommendations(preset_weak, rep_weak, apply_frozen_buffs=True)
    assert patched_weak.player.max_hp == 56 and patched_weak.player.hp == 56
    assert patched_weak.player.resource_regen["mp"] == 4


def test_excel_and_csv_round_trip_conversion() -> None:
    """Проверяет двустороннюю конвертацию Excel (.xlsx) <-> RulesPreset и CSV dir <-> RulesPreset."""
    import tempfile
    from ares.rules_manager import (
        export_preset_to_csv_dir,
        export_preset_to_excel,
        import_preset_from_csv_dir,
        import_preset_from_excel,
        load_rules,
    )

    dnd = load_rules("dnd_archetypes.json")
    party = load_rules("party_tactical_3v3.json")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        # 1. Excel round-trip на компендиуме D&D 5e (8 архетипов, экипировка, расходники)
        xlsx_file = tmp_path / "dnd_roundtrip.xlsx"
        export_preset_to_excel(dnd, xlsx_file)
        assert xlsx_file.exists() and xlsx_file.stat().st_size > 0

        dnd_from_xlsx = import_preset_from_excel(xlsx_file)
        assert dnd_from_xlsx.name == dnd.name
        assert dnd_from_xlsx.combat_config.max_actions_per_turn == 2
        assert len(dnd_from_xlsx.archetypes) == len(dnd.archetypes) == 8
        assert sum(len(a.skills) for a in dnd_from_xlsx.archetypes) == sum(len(a.skills) for a in dnd.archetypes)
        assert sum(len(a.equipment) for a in dnd_from_xlsx.archetypes) == sum(len(a.equipment) for a in dnd.archetypes)
        assert sum(len(a.inventory) for a in dnd_from_xlsx.archetypes) == sum(len(a.inventory) for a in dnd.archetypes)
        assert dnd_from_xlsx.build_player().ac == dnd.build_player().ac

        # 2. CSV dir round-trip на отрядном пресете 3v3 (зоны, роли, реакции)
        csv_dir = tmp_path / "party_csv"
        export_preset_to_csv_dir(party, csv_dir)
        for fname in ("config.csv", "actors.csv", "skills.csv", "equipment.csv", "consumables.csv"):
            assert (csv_dir / fname).exists(), f"Отсутствует таблица {fname}"

        party_from_csv = import_preset_from_csv_dir(csv_dir)
        assert party_from_csv.is_party_preset() is True
        assert len(party_from_csv.player_party) == 3 and len(party_from_csv.enemy_party) == 3
        assert party_from_csv.player_party[2].zone.value == "ranged"
        assert any(s.is_reaction and s.reaction_trigger == "on_enemy_spell" for s in party_from_csv.player_party[2].skills)


def test_cycle_highlighted_synergy_graph_and_heatmap() -> None:
    """Проверяет рендеринг synergy_graph.png/.html с подсветкой циклов (#E63946) и transition_heatmap.png."""
    import tempfile
    from ares.analytics import export_synergy_graph, export_transition_heatmap

    transitions = {
        ("Огненный шар", "Щит"): 55,
        ("Щит", "Огненный шар"): 48,
        ("Огненный шар", "Волшебная стрела"): 18,
        ("Волшебная стрела", "[ITEM] Зелье лечения"): 9,
    }
    cycles = [(["Огненный шар", "Щит", "Огненный шар"], 48)]
    skill_types = {"Огненный шар": "Маг.", "Щит": "Маг.", "Волшебная стрела": "Маг."}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        png_path = Path(
            export_synergy_graph(
                transitions,
                reports_dir=str(tmp_path),
                synergy_cycles=cycles,
                skill_types=skill_types,
            )
        )
        html_path = tmp_path / "synergy_graph.html"
        heatmap_path = Path(export_transition_heatmap(transitions, path=str(tmp_path / "transition_heatmap.png")))

        assert png_path.exists() and png_path.stat().st_size > 1000
        assert html_path.exists() and "#E63946" in html_path.read_text(encoding="utf-8")
        assert heatmap_path.exists() and heatmap_path.stat().st_size > 1000


def test_battle_replays_and_patch_changelog() -> None:
    """Проверяет сбор BattleReplay с детализацией бросков костей и запись патчей в changelog.md."""
    import tempfile
    from ares.ares_core import _actor_to_context, evaluate_agent, generate_balance_report, train_agent
    from ares.rules_manager import append_patch_changelog, load_rules

    dnd = load_rules("dnd_archetypes.json")
    model = train_agent(preset=dnd, total_timesteps=256, model_path=None)
    eval_res = evaluate_agent(model=model, preset=dnd, n_episodes=8)
    player = dnd.build_player()
    report = generate_balance_report(
        eval_res,
        player.skills,
        actor_context=_actor_to_context(player),
        export_graph=False,
        actor=player,
    )

    assert 1 <= len(report.replays) <= 4, f"Ожидалось от 1 до 4 реплеев, получено {len(report.replays)}"
    all_steps = [line for rep in report.replays for line in rep.steps]
    assert len(all_steps) > 0, "Реплеи должны содержать пошаговый протокол"
    assert any(("[D20]" in s or "[SAVE]" in s or "[AUTO]" in s) for s in all_steps), (
        "В протоколе реплея должны фиксироваться детализированные строки бросков из CombatSimulator"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        cl_path = Path(tmpdir) / "changelog.md"
        out_str = append_patch_changelog(
            preset_name="D&D Test",
            mode_label="Closed-Loop Итерация 1/5",
            skill_changes=["[bold cyan]Огненный шар[/bold cyan]: формула '8d6' -> '8d6 - 4'"],
            stat_changes=["[bold yellow][STAT] Воин[/bold yellow]: max_hp: 49 -> 44"],
            metrics_summary="WR(R/G/M)=75.0%/65.0%/50.0%",
            changelog_path=cl_path,
        )
        assert Path(out_str).exists()
        content = cl_path.read_text(encoding="utf-8")
        assert "Журнал патчей авто-ребаланса ARES" in content
        assert "D&D Test" in content
        assert "Огненный шар: формула '8d6' -> '8d6 - 4'" in content
        assert "[STAT] Воин: max_hp: 49 -> 44" in content
        assert "[bold cyan]" not in content, "Стили Rich должны очищаться перед записью в Markdown"


def test_subproc_vec_env_parallel_training() -> None:
    """Проверяет параллельное обучение MaskablePPO через SubprocVecEnv (n_envs=2, Windows spawn)."""
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from ares.ares_core import train_agent
    from ares.combat_env import CombatEnv, build_vec_combat_env
    from ares.rules_manager import load_rules

    preset = load_rules("dnd_archetypes.json")
    player = preset.build_player()
    enemy = preset.build_enemy()

    # 1. Прямая проверка создания, шага и закрытия SubprocVecEnv
    vec_env = build_vec_combat_env(
        player=player,
        enemy=enemy,
        config=preset.combat_config,
        enemies_pool=preset.enemies_pool or [enemy],
        n_envs=2,
        use_subproc=True,
    )
    try:
        assert isinstance(vec_env, SubprocVecEnv), f"Ожидался SubprocVecEnv, получен {type(vec_env).__name__}"
        assert vec_env.num_envs == 2
        obs = vec_env.reset()
        assert obs.shape[0] == 2
        masks = vec_env.env_method("action_masks")
        assert len(masks) == 2
    finally:
        vec_env.close()

    # 2. Полный цикл обучения MaskablePPO через SubprocVecEnv (n_envs=2, total_timesteps=512)
    model = train_agent(
        preset=preset,
        total_timesteps=512,
        model_path=None,
        n_envs=2,
        use_subproc=True,
    )
    assert model is not None

    eval_env = CombatEnv(
        player=player,
        enemy=enemy,
        config=preset.combat_config,
        enemies_pool=preset.enemies_pool or [enemy],
    )
    try:
        eval_obs, _ = eval_env.reset(seed=77)
        action, _ = model.predict(eval_obs, deterministic=True, action_masks=eval_env.action_masks())
        assert 0 <= int(action) < eval_env.action_space.n
    finally:
        eval_env.close()


if __name__ == "__main__":
    run_tests()
