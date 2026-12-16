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

from rich.console import Console

from ares.analytics import export_tournament_heatmap
from ares.ares_core import evaluate_agent, train_agent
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


def run_round_robin_tournament(
    preset_or_archetypes: RulesPreset | list[Actor],
    config: CombatConfig | None = None,
    n_episodes: int = 100,
    timesteps: int = 5000,
    reports_dir: str | None = None,
    export_artifacts: bool = True,
) -> dict[str, Any]:
    """
    Проводит круговой турнир K x K между всеми парами архетипов (включая зеркальные матчи)
    с полным наследованием правил активного RulesPreset (max_actions_per_turn, стохастика,
    объединение ресурсных пулов, асимметричные списки навыков).

    Args:
        preset_or_archetypes: Активный RulesPreset (рекомендуется) или список Actor.
        config: CombatConfig (используется только при передаче списка Actor).
        n_episodes: Число эпизодов оценки в каждом матче.
        timesteps: Число шагов обучения MaskablePPO на каждую пару A vs B.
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

    # Попарная оценка всех участников A vs B
    for i, p1 in enumerate(participants):
        for j, p2 in enumerate(participants):
            console.print(f"\n[cyan]Матч: {p1.name} (Агент) VS {p2.name} (Бот)[/cyan]")

            match_preset = RulesPreset(
                name=f"{preset_name}::{p1.name}_vs_{p2.name}",
                player=p1.model_copy(deep=True),
                enemy=p2.model_copy(deep=True),
                combat_config=combat_config.model_copy(deep=True),
                skills=[],
                enemies_pool=[p2.model_copy(deep=True)],
            )

            model = train_agent(
                preset=match_preset,
                total_timesteps=timesteps,
                model_path="models/tournament_agent",
                resource_keys=all_resource_keys,
            )

            eval_res = evaluate_agent(
                model=model,
                preset=match_preset,
                n_episodes=n_episodes,
                resource_keys=all_resource_keys,
            )

            wr = float(eval_res["greedy"]["win_rate"])
            matrix[i][j] = round(wr, 2)
            console.print(f"[green]Win Rate {p1.name}: {wr:.1f}%[/green]")

    # Вычисление мета-метрик: средние винрейты, дисперсия и энтропия меты
    avg_winrates = [sum(matrix[i]) / n for i in range(n)]
    global_avg = sum(avg_winrates) / n
    variance = sum((wr - global_avg) ** 2 for wr in avg_winrates) / n

    total_wr = sum(avg_winrates)
    probs = [wr / (total_wr + 1e-9) for wr in avg_winrates]
    entropy = -sum(p * math.log2(p) if p > 0 else 0.0 for p in probs)

    archetype_names = [a.name for a in participants]
    metadata: dict[str, Any] = {
        "preset_name": preset_name,
        "max_actions_per_turn": combat_config.max_actions_per_turn,
        "is_stochastic": combat_config.is_stochastic,
        "resource_pools": all_resource_keys,
        "meta_variance": round(variance, 4),
        "meta_entropy": round(entropy, 4),
        "avg_winrates": [round(w, 2) for w in avg_winrates],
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
        "archetype_names": archetype_names,
        "meta_variance": variance,
        "meta_entropy": entropy,
        "avg_winrates": avg_winrates,
        "max_actions_per_turn": combat_config.max_actions_per_turn,
        "resource_pools": all_resource_keys,
        "heatmap_path": heatmap_path,
    }
