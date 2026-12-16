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
    console.print("[green][OK] Все механики предметов, брони и штрафа MAP проверены.[/green]")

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


if __name__ == "__main__":
    run_tests()
