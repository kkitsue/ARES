"""
tournament.py — Универсальный rule-agnostic движок кругового турнира (Round-Robin) для ARES.

Динамически извлекает участников из активного RulesPreset (archetypes, enemies_pool
или асимметричная пара player/enemy), наследует полную конфигурацию боя и объединение
всех ресурсных пулов, поддерживает асимметричное число навыков и экспортирует
тепловую карту matchup_matrix.png вместе с метаданными в tournament_report.json.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from rich.console import Console
from scipy.optimize import linprog

from ares.analytics import export_tournament_heatmap
from ares.ares_core import resolve_n_envs, train_agent
from ares.combat_env import CombatEnv
from ares.models import Actor, CombatConfig
from ares.rules_manager import REPORTS_DIR, RulesPreset

console = Console()


def collect_resource_keys(actors: list[Actor]) -> list[str]:
    """Возвращает отсортированное объединение всех ресурсных пулов участников турнира."""
    keys: set[str] = set()
    for actor in actors:
        keys.update(actor.resources.keys())
        keys.update(actor.max_resources.keys())
        for skill in actor.skills:
            keys.update(skill.resource_costs.keys())
        for item in getattr(actor, "inventory", []):
            keys.update(item.resource_costs.keys())
            keys.update(item.effect_skill.resource_costs.keys())
    if not keys:
        keys.add("mp")
    return sorted(keys)


def _actor_mechanics_signature(actor: Actor) -> str:
    """
    Формирует детерминированную сигнатуру характеристик и навыков актёра
    (без учёта имени и временных боевых счётчиков) для сравнения архетипов.
    """
    payload = actor.model_dump(exclude={"name", "cooldowns", "active_effects", "shield"})
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _actors_differ(a: Actor, b: Actor) -> bool:
    """Возвращает True, если два актёра различаются по статам, ресурсам или навыкам."""
    return _actor_mechanics_signature(a) != _actor_mechanics_signature(b)


def _prepare_participant(actor: Actor, fallback_skills: list[Any]) -> Actor:
    """Создаёт чистую глубокую копию участника турнира с применённой экипировкой и кулдаунами."""
    copy_actor = actor.model_copy(deep=True)
    if not copy_actor.skills and fallback_skills:
        copy_actor.skills = [s.model_copy(deep=True) for s in fallback_skills]
    copy_actor.apply_equipment()
    copy_actor.init_cooldowns()
    return copy_actor


def resolve_tournament_participants(preset: RulesPreset) -> list[Actor]:
    """
    Динамически определяет список участников кругового турнира для пресета:
      1. Если preset.archetypes содержит >= 2 записей — использует их все (K x K).
      2. Иначе, если preset.enemies_pool не пуст — формирует [preset.player] +
         уникальные записи из preset.enemies_pool.
      3. Иначе, если preset.player и preset.enemy различаются по статам или навыкам —
         строит пару [preset.player, preset.enemy] (2 x 2).
      4. Иначе выбрасывает ValueError с пояснением об отсутствии различимых архетипов.
    """
    # 1. Явный пул архетипов (приоритет)
    if len(preset.archetypes) >= 2:
        return [_prepare_participant(a, preset.skills) for a in preset.archetypes]

    # 2. Пул противников enemies_pool + игрок (с дедупликацией)
    if preset.enemies_pool:
        player = preset.build_player()
        participants: list[Actor] = [player]
        seen_keys: set[tuple[str, str]] = {(player.name, _actor_mechanics_signature(player))}

        for raw_enemy in preset.enemies_pool:
            candidate = _prepare_participant(raw_enemy, preset.skills)
            key = (candidate.name, _actor_mechanics_signature(candidate))
            if key not in seen_keys:
                seen_keys.add(key)
                participants.append(candidate)

        if len(participants) >= 2:
            return participants

    # 3. Асимметричная пара player vs enemy
    player = preset.build_player()
    enemy = preset.build_enemy()
    if _actors_differ(player, enemy):
        return [player, enemy]

    raise ValueError(
        f"Пресет «{preset.name}» содержит только один идентичный архетип "
        f"(игрок и враг совпадают по характеристикам и навыкам, а пулы archetypes/enemies_pool "
        f"не содержат различных классов). Для кругового турнира требуется минимум 2 разных архетипа."
    )


def compute_nash_equilibrium(
    archetype_names: list[str],
    win_matrix: list[list[float]],
) -> dict[str, Any]:
    """
    Вычисляет смешанное равновесие Нэша для симметричной антагонистической
    игры с нулевой суммой, построенной на основе турнирной матрицы Win Rate.

    Математическая постановка:
      - Антисимметричная матрица выплат: A_ij = 0.5 * (W_ij - W_ji).
      - Задача линейного программирования (HiGHS):
          max v  при ограничениях  A^T p - v * 1 >= 0,  sum(p_i) = 1,  p_i >= 0.
      - Численный шум (< 1e-4) обнуляется с последующей перенормировкой до 1.0.

    Args:
        archetype_names: Список названий архетипов (длина N).
        win_matrix: Квадратная матрица Win Rate N x N (в процентах 0..100 или долях 0..1).

    Returns:
        Словарь с полями:
          - equilibrium_shares: dict[str, float] (доли архетипов в %, сумма 100%).
          - game_value: float (цена игры v*).
          - dominant_meta: list[str] (архетипы с долей > 1%).
          - extinct_archetypes: list[str] (вытесненные архетипы с долей == 0%).
          - summary: str (читаемое резюме прогноза меты).
    """
    n = len(archetype_names)
    if n == 0:
        return {
            "equilibrium_shares": {},
            "game_value": 0.0,
            "dominant_meta": [],
            "extinct_archetypes": [],
            "summary": "Прогноз меты (Равновесие Нэша): нет участников.",
        }

    if n == 1:
        only = archetype_names[0]
        return {
            "equilibrium_shares": {only: 100.0},
            "game_value": 0.0,
            "dominant_meta": [only],
            "extinct_archetypes": [],
            "summary": f"Прогноз меты (Равновесие Нэша): {only} — 100.0%",
        }

    w = np.asarray(win_matrix, dtype=float)
    if w.shape != (n, n):
        raise ValueError(f"Ожидалась квадратная матрица {n}x{n}, получено {w.shape}")

    # Антисимметричная матрица выплат A_ij = 0.5 * (W_ij - W_ji)
    payoff = 0.5 * (w - w.T)

    # Переменные x = [p_0, ..., p_{n-1}, v]: минимизируем -v
    c = np.zeros(n + 1, dtype=float)
    c[-1] = -1.0

    # Ограничения -A^T p + v * 1 <= 0  <=>  A^T p - v * 1 >= 0
    a_ub = np.hstack([-payoff.T, np.ones((n, 1), dtype=float)])
    b_ub = np.zeros(n, dtype=float)

    # Ограничение нормировки sum(p_i) = 1
    a_eq = np.zeros((1, n + 1), dtype=float)
    a_eq[0, :n] = 1.0
    b_eq = np.array([1.0], dtype=float)

    bounds = [(0.0, 1.0)] * n + [(None, None)]
    res = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if res.success and res.x is not None:
        raw_p = np.asarray(res.x[:n], dtype=float)
        game_value = float(res.x[-1])
    else:
        raw_p = np.full(n, 1.0 / n, dtype=float)
        game_value = 0.0

    # Очистка численного шума (< 1e-4 -> 0.0) и перенормировка суммы до 1.0
    clean_p = np.where(raw_p < 1e-4, 0.0, raw_p)
    total_p = float(clean_p.sum())
    if total_p > 0.0:
        clean_p = clean_p / total_p
    else:
        clean_p = np.full(n, 1.0 / n, dtype=float)

    if abs(game_value) < 1e-6:
        game_value = 0.0

    equilibrium_shares: dict[str, float] = {
        name: round(float(prob) * 100.0, 2)
        for name, prob in zip(archetype_names, clean_p)
    }

    dominant_meta = [name for name, share in equilibrium_shares.items() if share > 1.0]
    extinct_archetypes = [name for name, share in equilibrium_shares.items() if share == 0.0]

    sorted_active = sorted(
        [(name, share) for name, share in equilibrium_shares.items() if share > 0.0],
        key=lambda item: item[1],
        reverse=True,
    )
    active_str = ", ".join(f"{name} — {share:.1f}%" for name, share in sorted_active)
    summary = f"Прогноз меты (Равновесие Нэша): {active_str}"
    if extinct_archetypes:
        summary += f"; вытеснены (0%): {', '.join(extinct_archetypes)}"

    return {
        "equilibrium_shares": equilibrium_shares,
        "game_value": round(game_value, 6),
        "dominant_meta": dominant_meta,
        "extinct_archetypes": extinct_archetypes,
        "summary": summary,
    }


def _evaluate_policy_matchup_with_ttk(
    model_a: Any,
    model_b: Any,
    actor_a: Actor,
    actor_b: Actor,
    config: CombatConfig,
    resource_keys: list[str],
    n_episodes: int,
) -> tuple[float, float]:
    """
    Оценивает Win Rate (%) и средний TTK (ходы) обученной политики model_a (actor_a)
    против обученной политики model_b (actor_b) через быстрый инференс на переиспользуемой среде.
    """
    env = CombatEnv(
        player=actor_a.model_copy(deep=True),
        enemy=actor_b.model_copy(deep=True),
        config=config.model_copy(deep=True),
        enemy_type="policy",
        enemy_model=model_b,
        enemies_pool=[actor_b.model_copy(deep=True)],
        resource_keys=resource_keys,
    )
    wins = 0
    total_turns = 0
    try:
        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = False
            reward = 0.0
            while not done:
                action, _ = model_a.predict(
                    obs,
                    deterministic=True,
                    action_masks=env.action_masks(),
                )
                obs, reward, terminated, truncated, _info = env.step(int(action))
                done = terminated or truncated
            total_turns += max(1, int(env.sim.turn))
            if reward > 0:
                wins += 1
    finally:
        env.close()

    count = max(1, n_episodes)
    return (wins / count) * 100.0, total_turns / count


def _evaluate_policy_matchup(
    model_a: Any,
    model_b: Any,
    actor_a: Actor,
    actor_b: Actor,
    config: CombatConfig,
    resource_keys: list[str],
    n_episodes: int,
) -> float:
    """
    Оценивает Win Rate (%) обученной политики model_a (actor_a) против
    обученной политики model_b (actor_b) через быстрый инференс на переиспользуемой среде.
    """
    wr, _ = _evaluate_policy_matchup_with_ttk(
        model_a=model_a,
        model_b=model_b,
        actor_a=actor_a,
        actor_b=actor_b,
        config=config,
        resource_keys=resource_keys,
        n_episodes=n_episodes,
    )
    return wr


def run_round_robin_tournament(
    preset_or_archetypes: RulesPreset | list[Actor],
    config: CombatConfig | None = None,
    n_episodes: int = 100,
    timesteps: int = 5000,
    reports_dir: str | None = None,
    export_artifacts: bool = True,
    n_envs: int | None = None,
) -> dict[str, Any]:
    """
    Проводит оптимизированный круговой турнир K x K между всеми парами архетипов:
      1. Обучает ровно K универсальных политик MaskablePPO (по одной на каждый архетип)
         против полного случайного пула всех участников (enemies_pool = participants).
      2. Оценивает все K x K парных матчей (включая зеркальные) через быстрый инференс
         обученных политик model_i против model_j с нативной поддержкой асимметричных
         наборов навыков, экипировки и расходников.

    Args:
        preset_or_archetypes: Активный RulesPreset (рекомендуется) или список Actor.
        config: CombatConfig (используется только при передаче списка Actor).
        n_episodes: Число эпизодов инференса для каждой пары (i, j).
        timesteps: Число шагов обучения универсальной политики на каждый архетип.
        reports_dir: Каталог для сохранения matchup_matrix.png и tournament_report.json.
        export_artifacts: Сохранять ли графический и JSON-отчёт турнира.

    Returns:
        Словарь с матрицей Win Rate, именами архетипов, мета-метриками и метаданными пресета.
    """
    if isinstance(preset_or_archetypes, RulesPreset):
        active_preset = preset_or_archetypes
        participants = resolve_tournament_participants(active_preset)
        combat_config = active_preset.combat_config.model_copy(deep=True)
        preset_name = active_preset.name
    else:
        raw_list = list(preset_or_archetypes)
        if len(raw_list) < 2:
            raise ValueError("Для кругового турнира требуется минимум 2 архетипа.")
        combat_config = (config or CombatConfig()).model_copy(deep=True)
        participants = [_prepare_participant(a, []) for a in raw_list]
        preset_name = "Custom Archetypes"

    all_resource_keys = collect_resource_keys(participants)
    n = len(participants)
    matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    ttk_matrix = [[0.0 for _ in range(n)] for _ in range(n)]

    # --- Фаза 1: Обучение K универсальных политик против полного пула участников ---
    eff_workers = resolve_n_envs(n_envs, timesteps)
    vec_label = f"SubprocVecEnv ×{eff_workers}" if eff_workers > 1 else "DummyVecEnv ×1"
    console.print(
        f"\n[bold cyan][ФАЗА 1/2] Обучение {n} универсальных политик MaskablePPO "
        f"({timesteps} шагов/класс, {vec_label} против пула из {n} архетипов)...[/bold cyan]"
    )
    trained_models: list[Any] = []
    for idx, participant in enumerate(participants, start=1):
        console.print(f"  [dim][{idx}/{n}][/dim] Обучение политики для [bold]{participant.name}[/bold]...")
        pool_preset = RulesPreset(
            name=f"{preset_name}::{participant.name}_pool",
            player=participant.model_copy(deep=True),
            enemy=participants[0].model_copy(deep=True),
            combat_config=combat_config.model_copy(deep=True),
            skills=[],
            enemies_pool=[p.model_copy(deep=True) for p in participants],
        )
        model = train_agent(
            preset=pool_preset,
            total_timesteps=timesteps,
            model_path=None,
            resource_keys=all_resource_keys,
            n_envs=n_envs,
        )
        trained_models.append(model)

    # --- Фаза 2: Быстрая инференс-оценка всех K x K пар (model_i vs model_j) ---
    console.print(
        f"\n[bold cyan][ФАЗА 2/2] Инференс-оценка матрицы {n}x{n} "
        f"({n * n} матчей × {n_episodes} эпизодов)...[/bold cyan]"
    )
    for i, p1 in enumerate(participants):
        row_scores: list[str] = []
        for j, p2 in enumerate(participants):
            wr, match_ttk = _evaluate_policy_matchup_with_ttk(
                model_a=trained_models[i],
                model_b=trained_models[j],
                actor_a=p1,
                actor_b=p2,
                config=combat_config,
                resource_keys=all_resource_keys,
                n_episodes=n_episodes,
            )
            matrix[i][j] = round(wr, 2)
            ttk_matrix[i][j] = round(match_ttk, 2)
            row_scores.append(f"{wr:.0f}%")
        console.print(f"  [green][OK][/green] {p1.name}: [{', '.join(row_scores)}]")

    # Вычисление мета-метрик: средние винрейты, средний TTK, дисперсия и энтропия меты
    avg_winrates = [sum(matrix[i]) / n for i in range(n)]
    global_avg = sum(avg_winrates) / n
    variance = sum((wr - global_avg) ** 2 for wr in avg_winrates) / n
    global_avg_ttk = round(float(np.mean(ttk_matrix)), 2) if ttk_matrix else 0.0

    total_wr = sum(avg_winrates)
    probs = [wr / (total_wr + 1e-9) for wr in avg_winrates]
    entropy = -sum(p * math.log2(p) if p > 0 else 0.0 for p in probs)

    archetype_names = [a.name for a in participants]
    nash_equilibrium = compute_nash_equilibrium(archetype_names, matrix)
    metadata: dict[str, Any] = {
        "preset_name": preset_name,
        "max_actions_per_turn": combat_config.max_actions_per_turn,
        "is_stochastic": combat_config.is_stochastic,
        "resource_pools": all_resource_keys,
        "evaluation_mode": "k_policies_inference",
        "trained_models_count": n,
        "meta_variance": round(variance, 4),
        "meta_entropy": round(entropy, 4),
        "avg_winrates": [round(w, 2) for w in avg_winrates],
        "avg_ttk": global_avg_ttk,
        "ttk_matrix": ttk_matrix,
        "nash_equilibrium": nash_equilibrium,
    }

    heatmap_path = ""
    if export_artifacts:
        target_reports_dir = reports_dir or str(REPORTS_DIR)
        heatmap_path = export_tournament_heatmap(
            matrix_data=matrix,
            archetype_names=archetype_names,
            reports_dir=target_reports_dir,
            metadata=metadata,
        )

    return {
        "preset_name": preset_name,
        "matrix": matrix,
        "ttk_matrix": ttk_matrix,
        "archetype_names": archetype_names,
        "meta_variance": variance,
        "meta_entropy": entropy,
        "avg_winrates": avg_winrates,
        "avg_ttk": global_avg_ttk,
        "nash_equilibrium": nash_equilibrium,
        "max_actions_per_turn": combat_config.max_actions_per_turn,
        "resource_pools": all_resource_keys,
        "heatmap_path": heatmap_path,
    }
