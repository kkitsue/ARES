"""
ares_core.py — Ядро системы ARES: обучение RL-агента, оценка и СППР-анализ.

Содержит три основных модуля:
  1. Обучение MaskablePPO с обёрткой ActionMasker.
  2. Оценка обученного агента против Random и Greedy базовых агентов.
  3. Генерация отчёта СППР с детекцией доминантных стратегий
     и рекомендациями по ребалансу.
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable
import networkx as nx

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from ares.combat_env import CombatEnv, build_vec_combat_env, extract_action_masks
from ares.models import (
    Actor,
    BalanceRecommendation,
    BalanceReport,
    BattleReplay,
    CombatConfig,
    StatRecommendation,
    SynergyLiftItem,
    default_config,
    default_enemy,
    default_player,
)


# ---------------------------------------------------------------------------
# Утилита: функция маски для ActionMasker
# ---------------------------------------------------------------------------

def _mask_fn(env: CombatEnv) -> np.ndarray:
    """
    Извлекает маску действий из среды для обёртки ActionMasker.

    Args:
        env: Экземпляр CombatEnv.

    Returns:
        Булев массив допустимых действий.
    """
    return env.action_masks()


# ---------------------------------------------------------------------------
# 1. Обучение агента
# ---------------------------------------------------------------------------

def resolve_n_envs(n_envs: int | None, total_timesteps: int) -> int:
    """
    Определяет число параллельных воркеров среды:
      - Если n_envs задан явно: max(1, n_envs).
      - Если n_envs is None: min(os.cpu_count() or 4, 8) при total_timesteps >= 1000,
        иначе 1 (для коротких smoke/unit-тестов без накладных расходов spawn).
    """
    if n_envs is not None:
        return max(1, int(n_envs))
    if total_timesteps < 1000:
        return 1
    return min(os.cpu_count() or 4, 8)


def train_agent(
    preset: "RulesPreset" | None = None,
    player: Actor | None = None,
    enemy: Actor | None = None,
    config: CombatConfig | None = None,
    total_timesteps: int = 20_000,
    model_path: str | None = "models/ares_agent",
    enemies_pool: list[Actor] | None = None,
    progress_callback: Callable[[int], None] | None = None,
    resource_keys: list[str] | None = None,
    n_envs: int | None = None,
    use_subproc: bool = True,
) -> MaskablePPO:
    """
    Обучает агента MaskablePPO с поддержкой векторизованного параллельного сбора
    опыта через SubprocVecEnv (Windows spawn) / DummyVecEnv.
    """
    allies_party: list[Actor] | None = None
    enemies_party: list[Actor] | None = None
    if preset:
        config = preset.combat_config
        if preset.is_party_preset():
            allies_party = preset.build_player_party()
            enemies_party = preset.build_enemy_party()
            player = allies_party[0]
            enemy = enemies_party[0]
            enemies_pool = enemies_party
        else:
            player = preset.build_player()
            enemy = preset.build_enemy()
            enemies_pool = getattr(preset, "enemies_pool", None) or [enemy]

    enemies_pool = enemies_pool or ([enemy] if enemy else [default_enemy()])
    effective_n_envs = resolve_n_envs(n_envs, total_timesteps)

    # Масштабируем n_steps и batch_size под число воркеров, чтобы не падать на малых шагах
    n_steps = max(64, min(256, max(1, total_timesteps // (2 * effective_n_envs))))
    batch_size = min(64, n_steps * effective_n_envs)

    vec_env = build_vec_combat_env(
        player=player or default_player(),
        enemy=enemy or default_enemy(),
        config=config or default_config(),
        enemy_type="random",
        enemies_pool=enemies_pool,
        resource_keys=resource_keys,
        allies=allies_party,
        enemies=enemies_party,
        n_envs=effective_n_envs,
        use_subproc=use_subproc,
    )

    try:
        model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            verbose=0,
            learning_rate=3e-4,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
        )

        # Обучение
        model.learn(total_timesteps=total_timesteps)

        # Сохраняем модель на диск, если указан путь
        if model_path:
            model_dir = Path(model_path).parent
            model_dir.mkdir(parents=True, exist_ok=True)
            model.save(model_path)
    finally:
        vec_env.close()

    return model


# ---------------------------------------------------------------------------
# 2. Оценка агента
# ---------------------------------------------------------------------------

def evaluate_agent(
    model: MaskablePPO,
    preset: "RulesPreset" | None = None,
    player: Actor | None = None,
    enemy: Actor | None = None,
    config: CombatConfig | None = None,
    n_episodes: int = 200,
    enemies_pool: list[Actor] | None = None,
    resource_keys: list[str] | None = None,
) -> dict[str, Any]:
    """
    Оценивает обученного агента.
    """
    allies_party: list[Actor] | None = None
    enemies_party: list[Actor] | None = None
    if preset:
        config = preset.combat_config
        if preset.is_party_preset():
            allies_party = preset.build_player_party()
            enemies_party = preset.build_enemy_party()
            player = allies_party[0]
            enemy = enemies_party[0]
        else:
            player = preset.build_player()
            enemy = preset.build_enemy()
            enemies_pool = getattr(preset, "enemies_pool", None) or [enemy]
    elif player is not None:
        player = player.model_copy(deep=True)
        player.apply_equipment()

    enemies_pool = enemies_pool or ([enemy] if enemy else [default_enemy()])
    is_party = bool(allies_party and len(allies_party) > 1) or bool(enemies_party and len(enemies_party) > 1)
    results: dict[str, Any] = {}

    for opponent_name in ["random", "greedy", "mirror"]:
        wins = 0
        total_turns: list[int] = []
        skill_counts: dict[int, int] = defaultdict(int)
        transition_counts: dict[tuple[str, str], int] = defaultdict(int)
        pair_episode_counts: dict[tuple[str, str], int] = defaultdict(int)
        pair_win_counts: dict[tuple[str, str], int] = defaultdict(int)
        replay_candidates: list[dict[str, Any]] = []
        total_actions = 0
        total_item_actions = 0
        skip_count = 0
        total_stun_turns_in_wins = 0
        total_turns_in_wins = 0

        # В командном режиме N×M mirror использует greedy-бот для отряда противников
        eff_opponent = "greedy" if (is_party and opponent_name == "mirror") else opponent_name
        enemy_model = model if (eff_opponent == "mirror") else None

        # Имена навыков и расходников для логирования (с учётом экипировки)
        eval_player_ref = (player or default_player()).model_copy(deep=True)
        eval_player_ref.apply_equipment()
        actual_skills = eval_player_ref.skills
        actual_items = list(getattr(eval_player_ref, "inventory", []))
        action_names = (
            [s.name for s in actual_skills]
            + [f"[ITEM] {it.name}" for it in actual_items]
            + ["Пропуск хода"]
        )

        # Статистика применения расходников по эпизодам
        if is_party and allies_party:
            all_party_items = []
            seen_item_names: set[str] = set()
            for member in allies_party:
                for it in member.inventory:
                    if it.name not in seen_item_names:
                        seen_item_names.add(it.name)
                        all_party_items.append(it)
            tracked_items = all_party_items
        else:
            tracked_items = actual_items

        item_use_counts: dict[str, int] = {it.name: 0 for it in tracked_items}
        item_battle_counts: dict[str, int] = {it.name: 0 for it in tracked_items}
        item_wins_with: dict[str, int] = {it.name: 0 for it in tracked_items}
        item_ttk_with: dict[str, int] = {it.name: 0 for it in tracked_items}
        item_wins_without: dict[str, int] = {it.name: 0 for it in tracked_items}
        item_battles_without: dict[str, int] = {it.name: 0 for it in tracked_items}
        item_ttk_without: dict[str, int] = {it.name: 0 for it in tracked_items}

        # Переиспользуем одну среду на все эпизоды оценки данного оппонента
        env = CombatEnv(
            player=player or default_player(),
            enemy=enemy or default_enemy(),
            config=config or default_config(),
            enemy_type=eff_opponent,
            enemy_model=enemy_model,
            enemies_pool=enemies_pool,
            resource_keys=resource_keys,
            allies=allies_party,
            enemies=enemies_party,
        )
        wrapped_env = ActionMasker(env, _mask_fn)

        try:
            for ep_idx in range(n_episodes):
                obs, _ = wrapped_env.reset()
                done = False
                truncated = False
                reward = 0.0
                enemy_stunned_turns = 0
                episode_actions: list[str] = []
                used_items_in_episode: set[str] = set()

                while not done:
                    # Агент выбирает действие с учётом маски
                    action, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())

                    obs, reward, terminated, truncated, info = wrapped_env.step(int(action))
                    done = terminated or truncated

                    if info.get("enemy_stunned_this_turn", False):
                        enemy_stunned_turns += 1

                    # Логируем действие (навык / расходник / перемещение / пропуск)
                    action_idx = int(action)
                    if env.is_party_mode:
                        if action_idx >= env.skip_action_idx:
                            episode_actions.append("Пропуск хода")
                            skip_count += 1
                        elif info.get("move"):
                            episode_actions.append(f"[MOVE] {info['move']}")
                            total_actions += 1
                        elif info.get("used_consumable"):
                            item_name = str(info["used_consumable"])
                            episode_actions.append(f"[ITEM] {item_name}")
                            item_use_counts[item_name] = item_use_counts.get(item_name, 0) + 1
                            used_items_in_episode.add(item_name)
                            total_item_actions += 1
                        else:
                            a_slot = info.get("action_slot")
                            ally_i = info.get("active_ally_idx", 0)
                            if a_slot is not None and ally_i < len(env.sim.allies):
                                ally_ref = env.sim.allies[ally_i]
                                if a_slot < len(ally_ref.skills):
                                    episode_actions.append(ally_ref.skills[a_slot].name)
                                skill_counts[a_slot] += 1
                                total_actions += 1
                    else:
                        if action_idx < len(action_names):
                            episode_actions.append(action_names[action_idx])

                        if action_idx < env.num_skills:
                            skill_counts[action_idx] += 1
                            total_actions += 1
                        elif action_idx < env.skip_action_idx:
                            item_name = info.get("used_consumable")
                            if item_name:
                                item_use_counts[item_name] = item_use_counts.get(item_name, 0) + 1
                                used_items_in_episode.add(item_name)
                                total_item_actions += 1
                        else:
                            skip_count += 1

                rounds_elapsed = max(1, env.sim.turn if truncated else env.sim.turn + 1)
                is_win = reward > 0
                outcome_str = "win" if is_win else ("draw" if truncated else "loss")

                # Сохраняем реплей-кандидат с полным протоколом бросков из CombatSimulator
                sim_steps = list(getattr(env.sim, "combat_log", []))
                if not sim_steps:
                    sim_steps = [f"[STEP] {act}" for act in episode_actions]
                replay_candidates.append({
                    "replay_id": f"{opponent_name}_ep{ep_idx + 1}",
                    "opponent_type": opponent_name,
                    "outcome": outcome_str,
                    "turns": rounds_elapsed,
                    "steps": sim_steps,
                })

                # Учитываем уникальные последовательные переходы эпизода (для расчёта Synergy Lift ΔWR)
                unique_pairs = {
                    (episode_actions[i], episode_actions[i + 1])
                    for i in range(len(episode_actions) - 1)
                    if episode_actions[i] != "Пропуск хода" and episode_actions[i + 1] != "Пропуск хода"
                }
                for pair in unique_pairs:
                    pair_episode_counts[pair] += 1
                    if is_win:
                        pair_win_counts[pair] += 1

                # Определяем результат
                if is_win:
                    wins += 1
                    total_stun_turns_in_wins += enemy_stunned_turns
                    total_turns_in_wins += rounds_elapsed

                    # Записываем переходы только для победных матчей
                    for i in range(len(episode_actions) - 1):
                        transition_counts[(episode_actions[i], episode_actions[i + 1])] += 1

                for item_name in item_use_counts:
                    if item_name in used_items_in_episode:
                        item_battle_counts[item_name] += 1
                        item_ttk_with[item_name] += rounds_elapsed
                        if is_win:
                            item_wins_with[item_name] += 1
                    else:
                        item_battles_without[item_name] += 1
                        item_ttk_without[item_name] += rounds_elapsed
                        if is_win:
                            item_wins_without[item_name] += 1

                total_turns.append(rounds_elapsed)
        finally:
            wrapped_env.close()

        # Считаем статистику использования навыков
        skill_usage: dict[int, float] = {}
        if total_actions > 0:
            for action_idx, count in skill_counts.items():
                skill_usage[action_idx] = count / total_actions

        # Считаем статистику использования расходников
        all_non_skip = max(1, total_actions + total_item_actions)
        consumable_stats: dict[str, dict[str, float | int]] = {}
        for item_name in item_use_counts:
            b_with = item_battle_counts[item_name]
            b_without = item_battles_without[item_name]
            consumable_stats[item_name] = {
                "battle_usage_rate": b_with / max(1, n_episodes),
                "action_share": item_use_counts[item_name] / all_non_skip,
                "battles_with": b_with,
                "wins_with": item_wins_with[item_name],
                "ttk_sum_with": item_ttk_with[item_name],
                "battles_without": b_without,
                "wins_without": item_wins_without[item_name],
                "ttk_sum_without": item_ttk_without[item_name],
            }

        stun_rate_in_wins = total_stun_turns_in_wins / total_turns_in_wins if total_turns_in_wins > 0 else 0.0

        results[opponent_name] = {
            "win_rate": wins / n_episodes * 100,
            "avg_ttk": np.mean(total_turns) if total_turns else 0.0,
            "skill_usage": skill_usage,
            "skip_rate": skip_count / max(1, total_actions + total_item_actions + skip_count),
            "consumable_stats": consumable_stats,
            "stun_rate_in_wins": stun_rate_in_wins,
            "transition_counts": dict(transition_counts),
            "total_episodes": n_episodes,
            "total_wins": wins,
            "pair_episode_counts": dict(pair_episode_counts),
            "pair_win_counts": dict(pair_win_counts),
            "replays": replay_candidates,
        }

    return results


# ---------------------------------------------------------------------------
# 4. Генерация отчёта СППР
# ---------------------------------------------------------------------------

def _default_actor_context() -> dict[str, int]:
    """Возвращает базовый контекст характеристик актёра для оценки дайсовых формул."""
    return {
        "attack_bonus": 3,
        "ac": 12,
        "save_bonus": 2,
        "hp": 100,
        "max_hp": 100,
        "mp": 50,
        "max_mp": 50,
        "attack": 0,
        "defense": 0,
    }


def _actor_to_context(actor: Actor) -> dict[str, int]:
    """Формирует словарь переменных актёра для расчёта матожидания формул."""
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
    for res_name, res_val in getattr(actor, "resources", {}).items():
        ctx.setdefault(res_name, int(res_val))
    return ctx


def _estimate_skill_expected_damage(skill: Any, actor_context: dict[str, int]) -> float:
    """
    Возвращает базовый ожидаемый урон навыка с учётом damage_formula,
    dice_pool параметров или плоского damage.
    """
    from ares.dice_engine import estimate_formula_expected_value

    formula = getattr(skill, "damage_formula", None)
    if formula:
        est = estimate_formula_expected_value(formula, actor_context)
        if est > 0:
            return est

    flat_dmg = getattr(skill, "damage", 0)
    if flat_dmg > 0:
        return float(flat_dmg)

    if getattr(skill, "resolution_type", None) == "dice_pool":
        params = getattr(skill, "resolution_params", {}) or {}
        pool_size = int(params.get("pool_size", 5))
        die_faces = int(params.get("die_faces", 10))
        thresh = int(params.get("success_threshold", 8))
        prob = max(0.0, (die_faces - thresh + 1) / max(1, die_faces))
        return pool_size * prob * float(params.get("damage_per_success", 5))

    return 0.0


def _get_primary_resource_cost(skill: Any) -> tuple[str, int]:
    """Определяет основной расходуемый ресурс навыка и его стоимость."""
    costs: dict[str, int] = getattr(skill, "resource_costs", None) or {}
    if "mp" in costs and costs["mp"] > 0:
        return "mp", costs["mp"]

    non_ap = [(k, v) for k, v in costs.items() if k not in ("action_points", "mp") and v > 0]
    if non_ap:
        non_ap.sort(key=lambda item: item[1], reverse=True)
        return non_ap[0]

    legacy_cost = getattr(skill, "cost", 0)
    if legacy_cost > 0:
        return "mp", legacy_cost

    if "action_points" in costs and costs["action_points"] > 0:
        return "action_points", costs["action_points"]

    return "mp", 0


def compute_synergy_lifts(
    eval_results: dict[str, Any],
    min_sample: int = 3,
) -> list[SynergyLiftItem]:
    """
    Вычисляет реальный прирост винрейта (Synergy Lift, ΔWR) для всех уникальных
    последовательных связок навыков prev_action -> curr_action.

    Поддерживает как агрегированные счётчики из evaluate_agent()
    (total_episodes, total_wins, pair_episode_counts, pair_win_counts),
    так и сырые траектории эпизодов episode_trajectories: list[tuple[list[str], bool]].
    """
    total_episodes = 0
    total_wins = 0
    agg_pair_ep: dict[tuple[str, str], int] = defaultdict(int)
    agg_pair_wins: dict[tuple[str, str], int] = defaultdict(int)

    def _ingest_trajectories(trajectories: list[tuple[list[str], bool]]) -> None:
        nonlocal total_episodes, total_wins
        for actions, won in trajectories:
            total_episodes += 1
            if won:
                total_wins += 1
            unique_pairs = {
                (actions[i], actions[i + 1])
                for i in range(len(actions) - 1)
                if actions[i] != "Пропуск хода" and actions[i + 1] != "Пропуск хода"
            }
            for pair in unique_pairs:
                agg_pair_ep[pair] += 1
                if won:
                    agg_pair_wins[pair] += 1

    if "episode_trajectories" in eval_results:
        _ingest_trajectories(eval_results["episode_trajectories"])

    for opp_key in ("random", "greedy", "mirror"):
        opp_res = eval_results.get(opp_key)
        if not isinstance(opp_res, dict):
            continue
        if "episode_trajectories" in opp_res:
            _ingest_trajectories(opp_res["episode_trajectories"])
        elif "total_episodes" in opp_res:
            total_episodes += int(opp_res.get("total_episodes", 0))
            total_wins += int(opp_res.get("total_wins", 0))
            for pair, cnt in opp_res.get("pair_episode_counts", {}).items():
                agg_pair_ep[pair] += int(cnt)
            for pair, w_cnt in opp_res.get("pair_win_counts", {}).items():
                agg_pair_wins[pair] += int(w_cnt)

    lifts: list[SynergyLiftItem] = []
    for (src, dst), sample_with in agg_pair_ep.items():
        sample_without = total_episodes - sample_with
        if sample_with < min_sample or sample_without < min_sample:
            continue
        wins_with = agg_pair_wins.get((src, dst), 0)
        wins_without = max(0, total_wins - wins_with)
        wr_with = (wins_with / sample_with) * 100.0
        wr_without = (wins_without / sample_without) * 100.0
        lift_wr = wr_with - wr_without
        lifts.append(
            SynergyLiftItem(
                source_skill=src,
                target_skill=dst,
                lift_wr=round(lift_wr, 2),
                wr_with=round(wr_with, 2),
                wr_without=round(wr_without, 2),
                sample_with=sample_with,
                sample_without=sample_without,
            )
        )

    lifts.sort(key=lambda item: item.lift_wr, reverse=True)
    return lifts


def generate_balance_report(
    eval_results: dict[str, Any],
    skills_list: list | None = None,
    dominance_threshold: float = 0.40,
    underuse_threshold: float = 0.05,
    actor_context: dict[str, int] | None = None,
    export_graph: bool = True,
    actor: Actor | None = None,
    reports_dir: str | Path | None = None,
) -> BalanceReport:
    """
    Генерирует отчёт СППР на основе результатов оценки.

    Алгоритм детекции дисбаланса (трёхуровневый):
      1. Макро-баланс [CRIT_IMBALANCE]:
         Если Avg Win Rate >= 85%, мета признаётся критически
         разбалансированной. Приоритет — нерфы, а не баффы.
      2. Детекция доминирующих навыков:
         a) [DOMINANT]: Pick Rate >= 40% при Avg Win Rate >= 80%.
         b) [EXPLOIT_ROTATION]: доминирующая группа навыков занимает >= 60-70%
            использования при низком Avg TTK.
      3. Недоиспользуемые навыки [LOW] — кандидаты на бафф;
         баффы замораживаются, пока активны доминанты.

    Рекомендации по ребалансу рассчитываются пропорционально ожидаемому урону
    (учитывая damage_formula через estimate_formula_expected_value) и основному
    ресурсному пулу навыка.

    Args:
        eval_results: Результаты evaluate_agent().
        skills_list: Список навыков (для получения имён и параметров).
        dominance_threshold: Порог Pick Rate для [DOMINANT] (по умолчанию 0.40).
        underuse_threshold: Порог Pick Rate для [LOW] (по умолчанию 0.05).
        actor_context: Контекст характеристик актёра для расчёта формул.

    Returns:
        Объект BalanceReport с метриками и рекомендациями.
    """
    from ares.models import default_skills
    skills = skills_list or default_skills()
    if actor is not None and actor_context is None:
        formula_ctx = _actor_to_context(actor)
    else:
        formula_ctx = actor_context if actor_context is not None else _default_actor_context()

    # Извлекаем метрики из результатов оценки
    random_res = eval_results.get("random", {})
    greedy_res = eval_results.get("greedy", {})
    mirror_res = eval_results.get("mirror", {})

    # Средний Win Rate по базовым оппонентам (random, greedy) для макро-оценки
    avg_win_rate = (
        random_res.get("win_rate", 0.0) + greedy_res.get("win_rate", 0.0)
    ) / 2

    # Средний TTK по базовым оппонентам
    avg_ttk = (
        float(random_res.get("avg_ttk", 0.0)) + float(greedy_res.get("avg_ttk", 0.0))
    ) / 2

    # Объединяем статистику использования навыков по ВСЕМ оппонентам
    combined_usage: dict[str, float] = {}
    raw_random = random_res.get("skill_usage", {})
    raw_greedy = greedy_res.get("skill_usage", {})
    raw_mirror = mirror_res.get("skill_usage", {})

    # Средний Stun Rate в победах
    avg_stun_rate = (
        random_res.get("stun_rate_in_wins", 0.0) + 
        greedy_res.get("stun_rate_in_wins", 0.0) + 
        mirror_res.get("stun_rate_in_wins", 0.0)
    ) / 3

    num_skills = len(skills)
    for i in range(num_skills):
        usage_r = raw_random.get(i, 0.0)
        usage_g = raw_greedy.get(i, 0.0)
        usage_m = raw_mirror.get(i, 0.0)
        # Среднее использование по трём типам оппонентов
        avg_usage = (usage_r + usage_g + usage_m) / 3
        combined_usage[skills[i].name] = round(avg_usage, 4)

    # Добавляем пропуск хода в статистику (без смешения с индексами расходников)
    skip_r = float(random_res.get("skip_rate", raw_random.get(num_skills, 0.0)))
    skip_g = float(greedy_res.get("skip_rate", raw_greedy.get(num_skills, 0.0)))
    skip_m = float(mirror_res.get("skip_rate", raw_mirror.get(num_skills, 0.0)))
    combined_usage["Пропуск хода"] = round((skip_r + skip_g + skip_m) / 3, 4)

    # ------------------------------------------------------------------
    # Шаг 1: Проверка макро-баланса [CRIT_IMBALANCE]
    # ------------------------------------------------------------------
    crit_imbalance: bool = avg_win_rate >= 85.0

    # ------------------------------------------------------------------
    # Шаг 2: Сортировка навыков по убыванию Pick Rate
    # ------------------------------------------------------------------
    skill_usages: list[tuple[str, float]] = [
        (skills[i].name, combined_usage.get(skills[i].name, 0.0))
        for i in range(num_skills)
    ]
    skill_usages.sort(key=lambda x: x[1], reverse=True)

    # ------------------------------------------------------------------
    # Шаг 3: Детекция эксплойт-ротации [EXPLOIT_ROTATION]
    # ------------------------------------------------------------------
    exploit_rotation_names: set[str] = set()
    if len(skill_usages) >= 3:
        top_3_sum = sum(usage for name, usage in skill_usages[:3])
        random_wr = random_res.get("win_rate", 0.0)
        if top_3_sum >= 0.60 and avg_ttk <= 4.5 and (random_wr >= 80.0 or avg_win_rate >= 60.0):
            for name, usage in skill_usages[:3]:
                if usage >= 0.15:
                    exploit_rotation_names.add(name)
    elif len(skill_usages) >= 2:
        top_2_sum = skill_usages[0][1] + skill_usages[1][1]
        if top_2_sum >= 0.70 and avg_ttk <= 5.0:
            for name, usage in skill_usages[:2]:
                if usage > 0.0:
                    exploit_rotation_names.add(name)

    # ------------------------------------------------------------------
    # Шаг 3.5: Детекция перма-стана [PERMA_STUN_EXPLOIT]
    # ------------------------------------------------------------------
    perma_stun_skills: set[str] = set()
    if avg_stun_rate > 0.40 and avg_win_rate >= 80.0:
        for skill in skills:
            if skill.applied_effect and skill.applied_effect.effect_type == "Оглушение":
                perma_stun_skills.add(skill.name)

    # ------------------------------------------------------------------
    # Шаг 4: Детекция доминирующих навыков [DOMINANT]
    # ------------------------------------------------------------------
    dominant: list[str] = []
    underused: list[str] = []

    for skill in skills:
        usage = combined_usage.get(skill.name, 0.0)

        if skill.name in exploit_rotation_names or skill.name in perma_stun_skills:
            if skill.name not in dominant:
                dominant.append(skill.name)
        elif avg_win_rate >= 80.0 and usage >= dominance_threshold:
            if skill.name not in dominant:
                dominant.append(skill.name)
        else:
            if usage < underuse_threshold:
                underused.append(skill.name)

    # ------------------------------------------------------------------
    # Шаг 6: Графовый анализ синергий (NetworkX)
    # ------------------------------------------------------------------
    G = nx.DiGraph()
    # Агрегируем переходы
    total_transitions: dict[tuple[str, str], int] = defaultdict(int)
    for res_dict in [random_res, greedy_res, mirror_res]:
        t_counts = res_dict.get("transition_counts", {})
        for (u, v), count in t_counts.items():
            total_transitions[(u, v)] += count

    # Строим граф, отфильтровывая переходы с весом <= 5
    for (u, v), count in total_transitions.items():
        if count > 5:
            G.add_edge(u, v, weight=count)

    # 1. Поиск замкнутых циклов
    synergy_cycles = []
    try:
        cycles = list(nx.simple_cycles(G))
        for cycle in cycles:
            if len(cycle) >= 2:
                # Находим минимальный вес ребра в цикле
                cycle_edges = [(cycle[i], cycle[(i+1)%len(cycle)]) for i in range(len(cycle))]
                min_weight = min(G[u][v]["weight"] for u, v in cycle_edges)
                
                # Добавляем первый узел в конец для замкнутости цепочки визуально
                full_cycle = cycle + [cycle[0]]
                synergy_cycles.append((full_cycle, min_weight))
        
        # Сортируем циклы по весу
        synergy_cycles.sort(key=lambda x: x[1], reverse=True)
    except nx.NetworkXNoCycle:
        pass

    # 2. Вычисление Betweenness Centrality
    key_synergy_nodes = []
    bc = {}
    if len(G.nodes) > 0:
        # Для centrality используем расстояние = 1/weight
        for u, v, d in G.edges(data=True):
            d["distance"] = 1.0 / d["weight"]
        
        bc = nx.betweenness_centrality(G, weight="distance")
        sorted_bc = sorted(bc.items(), key=lambda x: x[1], reverse=True)
        # Отбираем Топ-3 ненулевых узлов
        key_synergy_nodes = [(node, score) for node, score in sorted_bc if score > 0][:3]


    # ------------------------------------------------------------------
    # Шаг 5: Генерация рекомендаций
    # ------------------------------------------------------------------
    nerf_recs: list[BalanceRecommendation] = []
    buff_recs: list[BalanceRecommendation] = []

    # Собираем данные по графовым эксплойтам
    degenerate_loops = {}
    for cycle, min_weight in synergy_cycles:
        if min_weight >= 40:
            for skill_name in cycle:
                if skill_name not in degenerate_loops or min_weight > degenerate_loops[skill_name]:
                    degenerate_loops[skill_name] = min_weight

    high_centrality_nodes = {node: score for node, score in (bc.items() if len(G.nodes) > 0 else []) if score >= 0.40}

    # Объединяем все навыки, требующие нерфа
    skills_to_nerf = set(dominant) | set(degenerate_loops.keys()) | set(high_centrality_nodes.keys())

    for skill_name in skills_to_nerf:
        skill = next((s for s in skills if s.name == skill_name), None)
        if not skill:
            continue

        usage = combined_usage.get(skill_name, 0.0)
        expected_dmg = _estimate_skill_expected_damage(skill, formula_ctx)
        nerf_dmg_step = max(1, int(round(expected_dmg * 0.15))) if expected_dmg > 0 else 0

        # Аккумулируем дельты и причины
        damage_delta = 0
        cooldown_delta = 0
        cost_delta = 0
        effect_duration_delta = 0
        reasons = []

        if skill_name in dominant:
            is_exploit = skill_name in exploit_rotation_names
            is_perma_stun = skill_name in perma_stun_skills

            if nerf_dmg_step > 0:
                damage_delta = min(damage_delta, -nerf_dmg_step)

            if is_perma_stun:
                reasons.append(f"[PERMA_STUN_EXPLOIT] Агент удерживает врага в стане {avg_stun_rate*100:.1f}% времени.")
                cooldown_delta = max(cooldown_delta, 1)
                effect_duration_delta = min(effect_duration_delta, -1)
            elif is_exploit:
                reasons.append(f"[EXPLOIT_ROTATION] Навык входит в доминирующую ротацию. Pick Rate: {usage:.1%}, Avg WR: {avg_win_rate:.1f}%, Avg TTK: {avg_ttk:.1f} ходов.")
                cooldown_delta = max(cooldown_delta, 1)
                cost_delta = max(cost_delta, 3)
            else:
                reasons.append(f"[DOMINANT] Навык доминирует в мете. Pick Rate: {usage:.1%}, Avg WR: {avg_win_rate:.1f}%.")
                cooldown_delta = max(cooldown_delta, 1)

        if skill_name in degenerate_loops:
            weight = degenerate_loops[skill_name]
            reasons.append(f"[DEGENERATE_LOOP_EXPLOIT] Навык входит в критический замкнутый цикл (вес: {weight}). Рекомендовано увеличение КД и стоимости для предотвращения спам-лупа.")
            cooldown_delta = max(cooldown_delta, 1)
            cost_delta = max(cost_delta, 3)

        if skill_name in high_centrality_nodes:
            score = high_centrality_nodes[skill_name]
            reasons.append(f"[HIGH_CENTRALITY_CHOKEPOINT] Навык является доминирующим тактическим мостом (Betweenness: {score:.3f}). Рекомендован нерф кулдауна для диверсификации ротаций.")
            if nerf_dmg_step > 0:
                damage_delta = min(damage_delta, -nerf_dmg_step)
            cooldown_delta = max(cooldown_delta, 1)

        reason_str = " ".join(reasons)
        if crit_imbalance:
            reason_str = f"[CRIT_IMBALANCE] {reason_str}"

        nerf_recs.append(
            BalanceRecommendation(
                skill_name=skill_name,
                reason=reason_str,
                damage_delta=damage_delta,
                cooldown_delta=cooldown_delta,
                cost_delta=cost_delta,
                effect_duration_delta=effect_duration_delta,
            )
        )

    # --- Рекомендации [BUFF] для недоиспользуемых навыков ---
    # ВАЖНО: баффы допустимы только после устранения доминирующей ротации.
    top_3_sum = sum(usage for name, usage in skill_usages[:3]) if len(skill_usages) >= 3 else 0.0

    if avg_win_rate >= 75.0:
        buff_recs.append(
            BalanceRecommendation(
                skill_name="Система",
                reason="[BLOCKED: High Macro WinRate] Общий винрейт >= 75%. Генерация баффов заблокирована до устранения текущих доминантных стратегий.",
                damage_delta=0,
                cooldown_delta=0,
                cost_delta=0,
            )
        )
    elif top_3_sum >= 0.60:
        buff_recs.append(
            BalanceRecommendation(
                skill_name="Система",
                reason="[BLOCKED: Dominant Rotation Active] Баффы заморожены: обнаружена монополия ротации (Топ-3 занимают >60% действий).",
                damage_delta=0,
                cooldown_delta=0,
                cost_delta=0,
            )
        )
    else:
        for skill_name in underused:
            skill = next(s for s in skills if s.name == skill_name)
            usage = combined_usage.get(skill_name, 0.0)
            expected_dmg = _estimate_skill_expected_damage(skill, formula_ctx)
            primary_res, primary_cost = _get_primary_resource_cost(skill)

            cost_delta = -max(1, int(round(primary_cost * 0.20))) if primary_cost > 0 else 0
            is_auto = (getattr(skill, "delivery_type", "") == "auto" or getattr(skill, "resolution_type", "") == "auto")
            if expected_dmg > 0:
                damage_delta = max(1, int(round(expected_dmg * 0.10)))
            elif not is_auto:
                damage_delta = 1
            else:
                damage_delta = 0

            # Бафф замораживается пока активны доминанты
            if dominant:
                prefix = (
                    "[BUFF | ЗАМОРОЖЕНО: применять только после нерфа доминирующей ротации]"
                )
            else:
                prefix = "[BUFF]"

            reason = (
                f"{prefix} Навык «{skill_name}» не используется "
                f"(Pick Rate: {usage:.1%}). "
                f"Рекомендован бафф: урон +{damage_delta} ед."
            )
            if cost_delta < 0:
                reason += f", стоимость {cost_delta} {primary_res}."

            buff_recs.append(
                BalanceRecommendation(
                    skill_name=skill_name,
                    reason=reason,
                    damage_delta=damage_delta,
                    cooldown_delta=0,
                    cost_delta=cost_delta,
                )
            )

    # --- Анализ расходуемых предметов и детекция [BROKEN_CONSUMABLE] ---
    consumable_usage: dict[str, float] = {}
    broken_consumables: list[str] = []
    item_recs: list[BalanceRecommendation] = []

    all_item_names: set[str] = set()
    for res_dict in (random_res, greedy_res, mirror_res):
        all_item_names.update(res_dict.get("consumable_stats", {}).keys())

    for item_name in sorted(all_item_names):
        rates: list[float] = []
        action_shares: list[float] = []
        tot_b_with = 0
        tot_w_with = 0
        tot_ttk_with = 0
        tot_b_without = 0
        tot_w_without = 0
        tot_ttk_without = 0

        for res_dict in (random_res, greedy_res, mirror_res):
            c_stats = res_dict.get("consumable_stats", {}).get(item_name)
            if not c_stats:
                continue
            rates.append(float(c_stats.get("battle_usage_rate", 0.0)))
            action_shares.append(float(c_stats.get("action_share", 0.0)))
            tot_b_with += int(c_stats.get("battles_with", 0))
            tot_w_with += int(c_stats.get("wins_with", 0))
            tot_ttk_with += int(c_stats.get("ttk_sum_with", 0))
            tot_b_without += int(c_stats.get("battles_without", 0))
            tot_w_without += int(c_stats.get("wins_without", 0))
            tot_ttk_without += int(c_stats.get("ttk_sum_without", 0))

        avg_battle_rate = sum(rates) / len(rates) if rates else 0.0
        avg_action_share = sum(action_shares) / len(action_shares) if action_shares else 0.0

        consumable_usage[item_name] = round(avg_battle_rate, 4)
        combined_usage[f"[ITEM] {item_name}"] = round(avg_action_share, 4)

        if avg_battle_rate > 0.85:
            wr_shift = 0.0
            ttk_shift = 0.0
            if tot_b_with > 0 and tot_b_without > 0:
                wr_with = (tot_w_with / tot_b_with) * 100.0
                wr_without = (tot_w_without / tot_b_without) * 100.0
                wr_shift = abs(wr_with - wr_without)
                ttk_with = tot_ttk_with / tot_b_with
                ttk_without = tot_ttk_without / tot_b_without
                ttk_shift = abs(ttk_with - ttk_without)
                crit_shift = (wr_shift >= 20.0) or (ttk_shift >= 1.5)
            else:
                crit_shift = (avg_win_rate >= 75.0) or (avg_ttk <= 4.5) or (avg_ttk >= 15.0)

            if crit_shift:
                broken_consumables.append(item_name)
                shift_detail = (
                    f"ΔWR: {wr_shift:.1f}%, ΔTTK: {ttk_shift:.1f}"
                    if tot_b_without > 0
                    else f"Avg WR: {avg_win_rate:.1f}%, Avg TTK: {avg_ttk:.1f}"
                )
                item_recs.append(
                    BalanceRecommendation(
                        skill_name=f"[ITEM] {item_name}",
                        reason=(
                            f"[BROKEN_CONSUMABLE] Расходник «{item_name}» используется в "
                            f"{avg_battle_rate:.1%} боёв и критически смещает баланс ({shift_detail}). "
                            f"Рекомендовано уменьшить заряды, ослабить эффект или повысить ресурсную стоимость."
                        ),
                        damage_delta=0,
                        cooldown_delta=0,
                        cost_delta=1,
                    )
                )

    # --- Расчёт реального вклада связок (Synergy Lift ΔWR) ---
    synergy_lifts = compute_synergy_lifts(eval_results, min_sample=3)

    if avg_win_rate >= 65.0:
        skill_names_set = {s.name for s in skills}
        existing_nerfs = {rec.skill_name: rec for rec in nerf_recs}
        for lift_item in synergy_lifts:
            if lift_item.lift_wr < 15.0:
                continue
            target_name = (
                lift_item.target_skill
                if lift_item.target_skill in skill_names_set
                else (lift_item.source_skill if lift_item.source_skill in skill_names_set else None)
            )
            if target_name is None:
                continue
            lift_note = (
                f"[HIGH_SYNERGY_LIFT] Связка «{lift_item.source_skill} -> {lift_item.target_skill}» "
                f"даёт прирост винрейта ΔWR = +{lift_item.lift_wr:.1f}% "
                f"(WR с ней: {lift_item.wr_with:.1f}% vs без: {lift_item.wr_without:.1f}%)."
            )
            if target_name in existing_nerfs:
                if "[HIGH_SYNERGY_LIFT]" not in existing_nerfs[target_name].reason:
                    existing_nerfs[target_name].reason += f" {lift_note}"
            else:
                skill_obj = next((s for s in skills if s.name == target_name), None)
                exp_dmg = _estimate_skill_expected_damage(skill_obj, formula_ctx) if skill_obj else 0.0
                dmg_step = -max(1, int(round(exp_dmg * 0.10))) if exp_dmg > 0 else 0
                new_rec = BalanceRecommendation(
                    skill_name=target_name,
                    reason=f"{lift_note} Рекомендовано ослабление связки.",
                    damage_delta=dmg_step,
                    cooldown_delta=1,
                    cost_delta=0,
                )
                nerf_recs.append(new_rec)
                existing_nerfs[target_name] = new_rec

    # --- Анализ чувствительности и рекомендации по базовым статам бойца ---
    stat_recommendations: list[StatRecommendation] = []
    if actor is not None:
        a_name = actor.name
        cur_max_hp = float(actor.max_hp)
        cur_ac = float(getattr(actor, "ac", 10))
        cur_soak = float(getattr(actor, "armor_soak", 0))
        # Определяем текущую базовую регенерацию основного ресурса
        regen_map = getattr(actor, "resource_regen", {}) or {}
        non_ap_regens = [
            (k, v) for k, v in regen_map.items() if k not in ("action", "bonus_action", "reaction", "action_points")
        ]
        cur_regen = float(non_ap_regens[0][1]) if non_ap_regens else float(regen_map.get("mp", 0))

        has_single_op_skill = any(u >= dominance_threshold for _, u in skill_usages) or bool(perma_stun_skills)

        if avg_win_rate >= 70.0 and avg_ttk >= 16.0:
            # Избыточная танковость / затягивание боя
            hp_delta = -max(5.0, float(round(cur_max_hp * 0.10)))
            new_hp = max(10.0, cur_max_hp + hp_delta)
            actual_hp_delta = new_hp - cur_max_hp
            if actual_hp_delta < 0:
                stat_recommendations.append(
                    StatRecommendation(
                        actor_name=a_name,
                        stat_name="max_hp",
                        current_value=cur_max_hp,
                        delta=actual_hp_delta,
                        new_value=new_hp,
                        reason=(
                            f"[STAT_OVER_TANKY] Избыточная живучесть (Avg WR: {avg_win_rate:.1f}%, "
                            f"Avg TTK: {avg_ttk:.1f} ходов). Рекомендовано снижение max_hp на 10%."
                        ),
                    )
                )
            if cur_soak > 0:
                stat_recommendations.append(
                    StatRecommendation(
                        actor_name=a_name,
                        stat_name="armor_soak",
                        current_value=cur_soak,
                        delta=-1.0,
                        new_value=max(0.0, cur_soak - 1.0),
                        reason=(
                            f"[STAT_OVER_TANKY] Поглощение брони затягивает дуэль "
                            f"(Avg TTK: {avg_ttk:.1f}). Рекомендовано снижение armor_soak на -1."
                        ),
                    )
                )
            elif cur_ac > 8:
                stat_recommendations.append(
                    StatRecommendation(
                        actor_name=a_name,
                        stat_name="ac",
                        current_value=cur_ac,
                        delta=-1.0,
                        new_value=max(8.0, cur_ac - 1.0),
                        reason=(
                            f"[STAT_OVER_TANKY] Избыточный класс брони (AC {int(cur_ac)}) "
                            f"при Avg TTK {avg_ttk:.1f}. Рекомендовано снижение AC на -1."
                        ),
                    )
                )
        elif avg_win_rate >= 72.0 and avg_ttk < 16.0 and not has_single_op_skill:
            # Доминирующее шасси без одного явного имба-навыка
            hp_delta = -max(1.0, float(round(cur_max_hp * 0.08)))
            new_hp = max(10.0, cur_max_hp + hp_delta)
            actual_hp_delta = new_hp - cur_max_hp
            if actual_hp_delta < 0:
                stat_recommendations.append(
                    StatRecommendation(
                        actor_name=a_name,
                        stat_name="max_hp",
                        current_value=cur_max_hp,
                        delta=actual_hp_delta,
                        new_value=new_hp,
                        reason=(
                            f"[STAT_DOMINANT_CHASSIS] Завышенный винрейт шасси ({avg_win_rate:.1f}%) "
                            f"без одиночного имба-навыка. Рекомендовано снижение max_hp на 8%."
                        ),
                    )
                )
            if cur_ac > 8:
                stat_recommendations.append(
                    StatRecommendation(
                        actor_name=a_name,
                        stat_name="ac",
                        current_value=cur_ac,
                        delta=-1.0,
                        new_value=max(8.0, cur_ac - 1.0),
                        reason=(
                            f"[STAT_DOMINANT_CHASSIS] Высокий винрейт шасси ({avg_win_rate:.1f}%). "
                            f"Рекомендовано снижение AC на -1."
                        ),
                    )
                )
        elif avg_win_rate <= 30.0:
            # Недостаточная выживаемость / темп класса
            hp_delta = max(5.0, float(round(cur_max_hp * 0.12)))
            stat_recommendations.append(
                StatRecommendation(
                    actor_name=a_name,
                    stat_name="max_hp",
                    current_value=cur_max_hp,
                    delta=hp_delta,
                    new_value=cur_max_hp + hp_delta,
                    reason=(
                        f"[STAT_UNDERPOWERED_CHASSIS] Низкая выживаемость класса "
                        f"(Avg WR: {avg_win_rate:.1f}%). Рекомендовано повышение max_hp на 12%."
                    ),
                )
            )
            stat_recommendations.append(
                StatRecommendation(
                    actor_name=a_name,
                    stat_name="resource_regen",
                    current_value=cur_regen,
                    delta=1.0,
                    new_value=cur_regen + 1.0,
                    reason=(
                        f"[STAT_UNDERPOWERED_CHASSIS] Низкий темп класса (Avg WR: {avg_win_rate:.1f}%). "
                        f"Рекомендовано повышение базовой регенерации основного ресурса на +1."
                    ),
                )
            )

    # Нерфы и проблемные расходники первыми, баффы — вторыми
    recommendations = nerf_recs + item_recs + buff_recs

    # --- Отбор до 4 показательных реплеев боя (FASTEST_WIN, LONGEST_STALL, DEFEAT_SAMPLE, STANDARD_WIN) ---
    all_replays_raw: list[dict[str, Any]] = []
    for res_dict in (random_res, greedy_res, mirror_res):
        for r_entry in res_dict.get("replays", []):
            if isinstance(r_entry, BattleReplay):
                all_replays_raw.append(r_entry.model_dump())
            elif isinstance(r_entry, dict):
                all_replays_raw.append(r_entry)

    selected_replays: list[BattleReplay] = []
    used_ids: set[str] = set()

    def _pick_replay(candidates: list[dict[str, Any]], tag: str, key_fn: Callable[[dict[str, Any]], float], pick_max: bool = False) -> None:
        pool = [c for c in candidates if c.get("replay_id") not in used_ids]
        if not pool:
            return
        chosen = max(pool, key=key_fn) if pick_max else min(pool, key=key_fn)
        used_ids.add(str(chosen["replay_id"]))
        selected_replays.append(
            BattleReplay(
                replay_id=str(chosen["replay_id"]),
                opponent_type=str(chosen.get("opponent_type", "unknown")),
                outcome=chosen.get("outcome", "win"),  # type: ignore[arg-type]
                turns=int(chosen.get("turns", 1)),
                anomaly_tag=tag,
                steps=list(chosen.get("steps", [])),
            )
        )

    win_pool = [r for r in all_replays_raw if r.get("outcome") == "win"]
    loss_pool = [r for r in all_replays_raw if r.get("outcome") == "loss"]
    draw_pool = [r for r in all_replays_raw if r.get("outcome") == "draw"]

    if win_pool:
        _pick_replay(win_pool, "FASTEST_WIN", lambda r: float(r.get("turns", 999)))
    if all_replays_raw:
        _pick_replay(all_replays_raw, "LONGEST_STALL", lambda r: float(r.get("turns", 0)), pick_max=True)
    if loss_pool:
        _pick_replay(loss_pool, "DEFEAT_SAMPLE", lambda r: float(r.get("turns", 999)))
    elif draw_pool:
        _pick_replay(draw_pool, "DEFEAT_SAMPLE", lambda r: float(r.get("turns", 999)))
    if win_pool:
        med_turns = float(np.median([r.get("turns", 1) for r in win_pool]))
        _pick_replay(win_pool, "STANDARD_WIN", lambda r: abs(float(r.get("turns", 1)) - med_turns))

    # --- Экспорт графа синергий (PNG с подсветкой циклов + HTML) и тепловой карты переходов ---
    if export_graph and total_transitions:
        try:
            from ares.analytics import export_synergy_graph, export_transition_heatmap
            out_dir = Path(reports_dir) if reports_dir is not None else Path("reports")
            out_dir.mkdir(parents=True, exist_ok=True)
            skill_types_map = {
                s.name: (s.skill_type.value if hasattr(s.skill_type, "value") else str(s.skill_type))
                for s in skills
            }
            export_synergy_graph(
                total_transitions,
                reports_dir=str(out_dir),
                synergy_cycles=synergy_cycles,
                skill_types=skill_types_map,
            )
            export_transition_heatmap(total_transitions, path=str(out_dir / "transition_heatmap.png"))
        except Exception as e:
            print(f'[WARN] Не удалось экспортировать граф синергий/тепловую карту: {e}')

    return BalanceReport(
        win_rate_vs_random=round(random_res.get("win_rate", 0.0), 2),
        win_rate_vs_greedy=round(greedy_res.get("win_rate", 0.0), 2),
        win_rate_vs_mirror=round(mirror_res.get("win_rate", 0.0), 2),
        avg_ttk_vs_random=round(float(random_res.get("avg_ttk", 0.0)), 2),
        avg_ttk_vs_greedy=round(float(greedy_res.get("avg_ttk", 0.0)), 2),
        avg_ttk_vs_mirror=round(float(mirror_res.get("avg_ttk", 0.0)), 2),
        skill_usage=combined_usage,
        dominant_skills=dominant,
        underused_skills=underused,
        recommendations=recommendations,
        synergy_cycles=synergy_cycles,
        key_synergy_nodes=key_synergy_nodes,
        consumable_usage=consumable_usage,
        broken_consumables=broken_consumables,
        synergy_lifts=synergy_lifts,
        stat_recommendations=stat_recommendations,
        replays=selected_replays,
    )


# ---------------------------------------------------------------------------
# АВТОНОМНАЯ ОПТИМИЗАЦИЯ (Closed-Loop Rebalancing)
# ---------------------------------------------------------------------------

def run_closed_loop_optimization(
    preset: "RulesPreset",
    max_iterations: int = 5,
    target_win_rate_range: tuple[float, float] = (45.0, 55.0),
    timesteps: int = 10_000,
    n_episodes: int = 200,
    n_envs: int | None = None,
    reports_dir: str | Path | None = None,
) -> tuple["RulesPreset", list[dict]]:
    """
    Запускает автономный цикл оптимизации баланса (Обучение -> Оценка -> Ребаланс).

    Автоматически поддерживает как стандартные пресеты, так и многоархетипные
    пресеты (>= 2 архетипов в archetypes или enemies_pool): в макро-режиме каждый
    архетип оценивается против всего пула классов, а правки применяются к его
    доминирующим навыкам (включая damage_formula и кастомные ресурсы).
    Цикл завершается досрочно, если достигнуто состояние [EQUILIBRIUM_REACHED].
    """
    import time
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table

    from ares.analytics import calculate_entropy, export_convergence_history
    from ares.rules_manager import (
        REPORTS_DIR,
        RulesPreset,
        append_patch_changelog,
        apply_balance_recommendations,
        save_rules,
    )
    from ares.tournament import collect_resource_keys, resolve_tournament_participants

    console = Console()
    out_dir = Path(reports_dir) if reports_dir is not None else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    current_preset = preset.model_copy(deep=True)

    is_multi_archetype = (
        len(getattr(current_preset, "archetypes", [])) >= 2
        or (len(getattr(current_preset, "enemies_pool", [])) >= 2 and not current_preset.skills)
    )

    with Live(refresh_per_second=4, console=console) as live:
        for iteration in range(1, max_iterations + 1):

            def update_ui(status: str, wr: float = 0.0, dom: int = 0) -> None:
                mode_label = "Макро-режим (Архетипы)" if is_multi_archetype else "Базовый режим"
                table = Table(
                    title=f"Closed-Loop Оптимизация [{mode_label}] (Итерация {iteration}/{max_iterations})",
                    border_style="purple",
                )
                table.add_column("Метрика", style="cyan")
                table.add_column("Значение", style="magenta")
                table.add_row("Пресет", current_preset.name)
                table.add_row("Статус", status)
                table.add_row("Avg Win Rate", f"{wr:.1f}%")
                table.add_row("Доминантных навыков", str(dom))
                table.add_row("Целевой коридор WR", f"{target_win_rate_range[0]}% - {target_win_rate_range[1]}%")
                live.update(Panel(table, border_style="purple"))

            if is_multi_archetype:
                import math

                participants = resolve_tournament_participants(current_preset)
                all_resource_keys = collect_resource_keys(participants)
                k_count = len(participants)
                # Адаптивный бюджет на архетип для быстрого прогона крупных пулов (8+ классов)
                arch_timesteps = (
                    max(2000, int(timesteps / math.sqrt(k_count)))
                    if k_count > 2 and timesteps > 2000
                    else timesteps
                )
                arch_episodes = (
                    max(30, int(n_episodes / math.sqrt(k_count)))
                    if k_count > 2 and n_episodes > 40
                    else n_episodes
                )

                arch_reports: list[BalanceReport] = []
                agg_transitions: dict[tuple[str, str], int] = defaultdict(int)
                wr_r_list, wr_g_list, wr_m_list, ttk_list, ent_list = [], [], [], [], []
                per_arch_avg_wr: list[float] = []
                total_dom_count = 0

                # 1 универсальная политика на каждый архетип против всего пула классов
                for arch_idx, arch in enumerate(participants, start=1):
                    update_ui(
                        f"[{arch_idx}/{k_count}] Политика «{arch.name}» ({arch_timesteps} ш., {arch_episodes} эп.)..."
                    )
                    match_preset = RulesPreset(
                        name=f"{current_preset.name}::{arch.name}",
                        player=arch.model_copy(deep=True),
                        enemy=participants[0].model_copy(deep=True),
                        combat_config=current_preset.combat_config.model_copy(deep=True),
                        skills=[],
                        enemies_pool=[p.model_copy(deep=True) for p in participants],
                    )
                    model = train_agent(
                        preset=match_preset,
                        total_timesteps=arch_timesteps,
                        model_path=None,
                        resource_keys=all_resource_keys,
                        n_envs=n_envs,
                    )
                    eval_results = evaluate_agent(
                        model=model,
                        preset=match_preset,
                        n_episodes=arch_episodes,
                        resource_keys=all_resource_keys,
                    )
                    for opp_res in eval_results.values():
                        for edge, cnt in opp_res.get("transition_counts", {}).items():
                            agg_transitions[edge] += cnt

                    equipped_arch = arch.model_copy(deep=True)
                    equipped_arch.apply_equipment()
                    rep = generate_balance_report(
                        eval_results,
                        equipped_arch.skills,
                        actor_context=_actor_to_context(equipped_arch),
                        export_graph=False,
                        actor=equipped_arch,
                    )
                    arch_reports.append(rep)
                    wr_r_list.append(rep.win_rate_vs_random)
                    wr_g_list.append(rep.win_rate_vs_greedy)
                    wr_m_list.append(rep.win_rate_vs_mirror)
                    ttk_list.append(rep.avg_ttk_vs_random)
                    ent_list.append(calculate_entropy(rep.skill_usage))
                    per_arch_avg_wr.append(
                        (rep.win_rate_vs_random + rep.win_rate_vs_greedy + rep.win_rate_vs_mirror) / 3.0
                    )
                    total_dom_count += len(rep.dominant_skills)

                if agg_transitions:
                    try:
                        from ares.analytics import export_synergy_graph, export_transition_heatmap
                        all_cycles = [cyc for rep in arch_reports for cyc in rep.synergy_cycles]
                        all_skill_types: dict[str, str] = {}
                        for p in participants:
                            p_eq = p.model_copy(deep=True)
                            p_eq.apply_equipment()
                            for sk in p_eq.skills:
                                all_skill_types[sk.name] = (
                                    sk.skill_type.value if hasattr(sk.skill_type, "value") else str(sk.skill_type)
                                )
                        export_synergy_graph(
                            agg_transitions,
                            reports_dir=str(out_dir),
                            synergy_cycles=all_cycles,
                            skill_types=all_skill_types,
                        )
                        export_transition_heatmap(
                            agg_transitions,
                            path=str(out_dir / "transition_heatmap.png"),
                        )
                    except Exception:
                        pass

                wr_random = float(np.mean(wr_r_list))
                wr_greedy = float(np.mean(wr_g_list))
                wr_mirror = float(np.mean(wr_m_list))
                avg_ttk = float(np.mean(ttk_list))
                dom_skills_count = total_dom_count
                entropy = float(np.mean(ent_list))
                avg_wr = (wr_random + wr_greedy + wr_mirror) / 3.0

                metrics = {
                    "iteration": iteration,
                    "win_rate_random": round(wr_random, 2),
                    "win_rate_greedy": round(wr_greedy, 2),
                    "win_rate_mirror": round(wr_mirror, 2),
                    "avg_ttk": round(avg_ttk, 2),
                    "dominant_skills_count": dom_skills_count,
                    "entropy": round(entropy, 4),
                    "archetypes_evaluated": [a.name for a in participants],
                }
                history.append(metrics)

                update_ui("Проверка критериев сходимости...", avg_wr, dom_skills_count)
                min_wr, max_wr = target_win_rate_range
                all_balanced = all(min_wr <= a_wr <= max_wr for a_wr in per_arch_avg_wr)
                if all_balanced and dom_skills_count == 0:
                    update_ui("[EQUILIBRIUM_REACHED] Баланс архетипов достигнут!", avg_wr, dom_skills_count)
                    time.sleep(0.5)
                    break

                if iteration == max_iterations:
                    update_ui("Достигнут лимит итераций.", avg_wr, dom_skills_count)
                    time.sleep(0.5)
                    break

                update_ui("Применение правок по архетипам (Auto-Patching)...", avg_wr, dom_skills_count)
                iter_diffs: list[str] = []
                for rep in arch_reports:
                    current_preset, applied = apply_balance_recommendations(
                        preset=current_preset,
                        report=rep,
                        apply_frozen_buffs=False,
                    )
                    iter_diffs.extend(applied)
                if iter_diffs:
                    skill_ch = [d for d in iter_diffs if "[STAT]" not in d]
                    stat_ch = [d for d in iter_diffs if "[STAT]" in d]
                    append_patch_changelog(
                        preset_name=current_preset.name,
                        mode_label=f"Closed-Loop Макро (Итерация {iteration}/{max_iterations})",
                        skill_changes=skill_ch,
                        stat_changes=stat_ch,
                        metrics_summary=(
                            f"WR(R/G/M)={wr_random:.1f}%/{wr_greedy:.1f}%/{wr_mirror:.1f}%, "
                            f"Avg TTK={avg_ttk:.1f}, Доминантов={dom_skills_count}"
                        ),
                        changelog_path=out_dir / "changelog.md",
                    )
            else:
                update_ui(f"Обучение агента ({timesteps} шагов)...")

                model = train_agent(
                    preset=current_preset,
                    total_timesteps=timesteps,
                    n_envs=n_envs,
                )

                update_ui("Оценка против пула врагов...")
                eval_results = evaluate_agent(
                    model=model,
                    preset=current_preset,
                    n_episodes=n_episodes,
                )

                update_ui("Генерация отчета СППР...")
                skills_for_report = current_preset.skills or current_preset.player.skills
                equipped_player = current_preset.build_player()
                report = generate_balance_report(
                    eval_results,
                    skills_for_report,
                    actor_context=_actor_to_context(equipped_player),
                    actor=equipped_player,
                    reports_dir=out_dir,
                )

                wr_random = report.win_rate_vs_random
                wr_greedy = report.win_rate_vs_greedy
                wr_mirror = report.win_rate_vs_mirror
                avg_ttk = report.avg_ttk_vs_random
                dom_skills_count = len(report.dominant_skills)
                entropy = calculate_entropy(report.skill_usage)

                metrics = {
                    "iteration": iteration,
                    "win_rate_random": wr_random,
                    "win_rate_greedy": wr_greedy,
                    "win_rate_mirror": wr_mirror,
                    "avg_ttk": avg_ttk,
                    "dominant_skills_count": dom_skills_count,
                    "entropy": entropy,
                }
                history.append(metrics)

                avg_wr = (wr_random + wr_greedy + wr_mirror) / 3.0

                update_ui("Проверка критериев сходимости...", avg_wr, dom_skills_count)
                min_wr, max_wr = target_win_rate_range
                if min_wr <= avg_wr <= max_wr and dom_skills_count == 0:
                    update_ui("[EQUILIBRIUM_REACHED] Баланс достигнут!", avg_wr, dom_skills_count)
                    time.sleep(0.5)
                    break

                if iteration == max_iterations:
                    update_ui("Достигнут лимит итераций.", avg_wr, dom_skills_count)
                    time.sleep(0.5)
                    break

                update_ui("Применение правок (Auto-Patching)...", avg_wr, dom_skills_count)
                current_preset, applied_recs = apply_balance_recommendations(
                    preset=current_preset,
                    report=report,
                    apply_frozen_buffs=False,
                )
                if applied_recs:
                    skill_ch = [d for d in applied_recs if "[STAT]" not in d]
                    stat_ch = [d for d in applied_recs if "[STAT]" in d]
                    append_patch_changelog(
                        preset_name=current_preset.name,
                        mode_label=f"Closed-Loop (Итерация {iteration}/{max_iterations})",
                        skill_changes=skill_ch,
                        stat_changes=stat_ch,
                        metrics_summary=(
                            f"WR(R/G/M)={wr_random:.1f}%/{wr_greedy:.1f}%/{wr_mirror:.1f}%, "
                            f"Avg TTK={avg_ttk:.1f}, Доминантов={dom_skills_count}"
                        ),
                        changelog_path=out_dir / "changelog.md",
                    )

    # Экспорт истории сходимости и сохранение итогового пресета
    export_convergence_history(history, reports_dir=str(out_dir))
    save_rules(current_preset, out_dir / "optimized_rules.json")

    return current_preset, history
