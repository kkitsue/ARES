"""
run_vkr_benchmark.py — Пакетный кросс-системный бенчмарк ARES v0.4.0 для 3-й главы ВКР.

Последовательно формирует полный пакет экспериментальных артефактов в директории
`reports/vkr_benchmark/`:
  1. `dnd_8x8/`     — D&D 5e (8x8 турнир ДО -> Closed-Loop 4 ит. -> 8x8 турнир ПОСЛЕ)
  2. `pf2e_8x8/`    — Pathfinder 2e (8x8 турнир ДО -> Closed-Loop 4 ит. -> 8x8 турнир ПОСЛЕ, 3 ОД + MAP)
  3. `d100_8x8/`    — Dark Fantasy (8x8 турнир ДО -> Closed-Loop 4 ит. -> 8x8 турнир ПОСЛЕ, d100 vs Dice Pool)
  4. `party_3v3/`   — Тактический отрядный бой 3x3 (дистанции, угроза, реакции, Synergy Lift, реплеи)
  5. `scaling_benchmark.json` — Замер масштабирования DummyVecEnv (n_envs=1) vs SubprocVecEnv (n_envs=4)
  6. `summary_comparison.md`  — Единая сводка метрик до/после и таблицы для ВКР.
"""

from __future__ import annotations

import json
import multiprocessing
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sb3_contrib import MaskablePPO  # noqa: E402

from ares.ares_core import (  # noqa: E402
    _actor_to_context,
    evaluate_agent,
    generate_balance_report,
    run_closed_loop_optimization,
    train_agent,
)
from ares.combat_env import build_vec_combat_env  # noqa: E402
from ares.rules_manager import load_rules, save_rules  # noqa: E402
from ares.tournament import run_round_robin_tournament  # noqa: E402


VKR_ROOT = PROJECT_ROOT / "reports" / "vkr_benchmark"


def _log(msg: str) -> None:
    """Печатает сообщение с немедленным сбросом буфера."""
    print(msg, flush=True)


def _summarize_nash(tournament_res: dict[str, Any]) -> dict[str, Any]:
    """Извлекает компактную сводку равновесия Нэша и мета-метрик турнира."""
    names: list[str] = list(tournament_res.get("archetype_names", []))
    avg_wrs: list[float] = [round(float(x), 2) for x in tournament_res.get("avg_winrates", [])]
    nash: dict[str, Any] = dict(tournament_res.get("nash_equilibrium", {}))
    shares: dict[str, float] = {k: round(float(v), 2) for k, v in nash.get("equilibrium_shares", {}).items()}
    dominant = [name for name, pct in shares.items() if pct > 1.0]
    extinct = [name for name, pct in shares.items() if pct == 0.0]

    per_archetype = []
    for idx, name in enumerate(names):
        wr = avg_wrs[idx] if idx < len(avg_wrs) else 0.0
        share = shares.get(name, 0.0)
        per_archetype.append({"name": name, "avg_wr": wr, "nash_share": share})

    return {
        "meta_variance": round(float(tournament_res.get("meta_variance", 0.0)), 4),
        "meta_entropy": round(float(tournament_res.get("meta_entropy", 0.0)), 4),
        "avg_ttk": round(float(tournament_res.get("avg_ttk", 0.0)), 2),
        "nash_shares": shares,
        "game_value": round(float(nash.get("game_value", 0.0)), 4),
        "dominant_meta": dominant,
        "extinct_archetypes": extinct,
        "nash_summary": str(nash.get("summary", "")),
        "per_archetype": per_archetype,
        "matrix": tournament_res.get("matrix", []),
    }


def _d100_vs_pool_split(summary: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Вычисляет средние Win Rate и суммарные доли Нэша отдельно для d100 и Dice Pool."""
    d100_items = [row for row in summary["per_archetype"] if "(d100)" in row["name"]]
    pool_items = [row for row in summary["per_archetype"] if "(Pool)" in row["name"]]

    def _agg(items: list[dict[str, Any]]) -> dict[str, float]:
        if not items:
            return {"count": 0, "mean_wr": 0.0, "total_nash_share": 0.0}
        return {
            "count": len(items),
            "mean_wr": round(sum(i["avg_wr"] for i in items) / len(items), 2),
            "total_nash_share": round(sum(i["nash_share"] for i in items), 2),
        }

    return {"d100_under": _agg(d100_items), "dice_pool": _agg(pool_items)}


def _render_multi_archetype_md(payload: dict[str, Any]) -> str:
    """Формирует подробный Markdown-отчёт сравнения ДО и ПОСЛЕ для 8x8 эксперимента."""
    b = payload["before"]
    a = payload["after"]
    lines: list[str] = [
        f"# Эксперимент 8×8 — {payload['title']}",
        "",
        f"- **Пресет:** `{payload['preset_file']}` (`{payload['preset_name']}`)",
        f"- **Механики:** `max_actions_per_turn={payload['max_actions_per_turn']}`, "
        f"`enable_map={payload['enable_map']}`, ресурсы: `{', '.join(payload['resource_pools'])}`",
        f"- **Итераций Closed-Loop:** {len(payload['convergence_history'])}",
        "",
        "## Сравнение макро-метрик (ДО vs ПОСЛЕ)",
        "",
        "| Метрика | ДО патчей | ПОСЛЕ патчей | Изменение |",
        "|---------|-----------|--------------|-----------|",
        f"| Meta-Game Variance | {b['meta_variance']:.2f} | {a['meta_variance']:.2f} | "
        f"{a['meta_variance'] - b['meta_variance']:+.2f} |",
        f"| Meta-Game Entropy | {b['meta_entropy']:.4f} | {a['meta_entropy']:.4f} | "
        f"{a['meta_entropy'] - b['meta_entropy']:+.4f} |",
        f"| Avg TTK (ходов) | {b['avg_ttk']:.2f} | {a['avg_ttk']:.2f} | "
        f"{a['avg_ttk'] - b['avg_ttk']:+.2f} |",
        f"| Активных в Нэше (>1%) | {len(b['dominant_meta'])} / {len(b['per_archetype'])} | "
        f"{len(a['dominant_meta'])} / {len(a['per_archetype'])} | "
        f"{len(a['dominant_meta']) - len(b['dominant_meta']):+d} |",
        f"| Вытесненных классов (0%) | {len(b['extinct_archetypes'])} | "
        f"{len(a['extinct_archetypes'])} | "
        f"{len(a['extinct_archetypes']) - len(b['extinct_archetypes']):+d} |",
        "",
        f"**Равновесие Нэша ДО:** {b['nash_summary']}",
        "",
        f"**Равновесие Нэша ПОСЛЕ:** {a['nash_summary']}",
        "",
        "## Показатели архетипов (Win Rate и доля Нэша)",
        "",
        "| Архетип | WR ДО | Нэш ДО | WR ПОСЛЕ | Нэш ПОСЛЕ | ΔWR |",
        "|---------|-------|--------|----------|-----------|-----|",
    ]

    after_map = {row["name"]: row for row in a["per_archetype"]}
    for row_b in b["per_archetype"]:
        name = row_b["name"]
        row_a = after_map.get(name, {"avg_wr": 0.0, "nash_share": 0.0})
        lines.append(
            f"| {name} | {row_b['avg_wr']:.1f}% | {row_b['nash_share']:.1f}% | "
            f"{row_a['avg_wr']:.1f}% | {row_a['nash_share']:.1f}% | "
            f"{row_a['avg_wr'] - row_b['avg_wr']:+.1f}% |"
        )
    lines.append("")

    if "d100_vs_pool" in payload:
        split_b = payload["d100_vs_pool"]["before"]
        split_a = payload["d100_vs_pool"]["after"]
        lines.extend([
            "## Асимметрия подсистем `d100_under` vs `dice_pool`",
            "",
            "| Подсистема | Ср. WR ДО | Доля Нэша ДО | Ср. WR ПОСЛЕ | Доля Нэша ПОСЛЕ | ΔWR |",
            "|------------|-----------|--------------|--------------|-----------------|-----|",
            f"| d100_under (4 класса) | {split_b['d100_under']['mean_wr']:.1f}% | "
            f"{split_b['d100_under']['total_nash_share']:.1f}% | "
            f"{split_a['d100_under']['mean_wr']:.1f}% | "
            f"{split_a['d100_under']['total_nash_share']:.1f}% | "
            f"{split_a['d100_under']['mean_wr'] - split_b['d100_under']['mean_wr']:+.1f}% |",
            f"| dice_pool (4 класса) | {split_b['dice_pool']['mean_wr']:.1f}% | "
            f"{split_b['dice_pool']['total_nash_share']:.1f}% | "
            f"{split_a['dice_pool']['mean_wr']:.1f}% | "
            f"{split_a['dice_pool']['total_nash_share']:.1f}% | "
            f"{split_a['dice_pool']['mean_wr'] - split_b['dice_pool']['mean_wr']:+.1f}% |",
            "",
        ])

    if payload["convergence_history"]:
        lines.extend([
            "## Динамика итераций Closed-Loop",
            "",
            "| Итерация | WR Random | WR Greedy | WR Mirror | Avg TTK | Доминантов | Энтропия |",
            "|----------|-----------|-----------|-----------|---------|------------|----------|",
        ])
        for row in payload["convergence_history"]:
            lines.append(
                f"| {row['iteration']} | {row['win_rate_random']:.1f}% | "
                f"{row['win_rate_greedy']:.1f}% | {row['win_rate_mirror']:.1f}% | "
                f"{row['avg_ttk']:.1f} | {row['dominant_skills_count']} | {row['entropy']:.3f} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_multi_archetype_experiment(
    preset_filename: str,
    out_dir: Path,
    title: str,
    closed_loop_iterations: int = 4,
    closed_loop_timesteps: int = 12_000,
    closed_loop_episodes: int = 60,
    tournament_timesteps: int = 4_000,
    tournament_episodes: int = 50,
    n_envs: int = 4,
    track_d100_split: bool = False,
) -> dict[str, Any]:
    """
    Выполняет полный цикл эксперимента для 8-архетипного пресета:
      1) Турнир 8x8 ДО патчей (+ матрица и Нэш)
      2) Макро Closed-Loop оптимизация (+ графики, граф синергий и changelog.md)
      3) Турнир 8x8 ПОСЛЕ патчей (+ матрица и Нэш)
      4) Сохранение сводных report.json и report.md
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    changelog_file = out_dir / "changelog.md"
    if changelog_file.exists():
        changelog_file.unlink()

    t_start = time.perf_counter()
    preset = load_rules(preset_filename)
    _log(
        f"\n[ЭКСПЕРИМЕНТ: {title}] Пресет={preset_filename}, классов={len(preset.archetypes)}, "
        f"max_actions={preset.combat_config.max_actions_per_turn}, enable_map={preset.combat_config.enable_map}"
    )

    # 1. Турнир ДО патчей (n_envs=1 для 4000 шагов исключает накладные расходы 8x spawn)
    _log(f"  [1/3] Круговой турнир 8x8 ДО патчей (timesteps={tournament_timesteps}, eps={tournament_episodes})...")
    before_dir = out_dir / "before"
    tourn_before = run_round_robin_tournament(
        preset,
        n_episodes=tournament_episodes,
        timesteps=tournament_timesteps,
        reports_dir=str(before_dir),
        export_artifacts=True,
        n_envs=1,
    )
    if (before_dir / "matchup_matrix.png").exists():
        shutil.copyfile(before_dir / "matchup_matrix.png", out_dir / "matchup_matrix_before.png")

    # 2. Макро Closed-Loop оптимизация (n_envs=4 через SubprocVecEnv)
    _log(
        f"  [2/3] Closed-Loop оптимизация (max_iter={closed_loop_iterations}, "
        f"timesteps={closed_loop_timesteps}, n_envs={n_envs})..."
    )
    optimized_preset, history = run_closed_loop_optimization(
        preset=preset,
        max_iterations=closed_loop_iterations,
        target_win_rate_range=(45.0, 55.0),
        timesteps=closed_loop_timesteps,
        n_episodes=closed_loop_episodes,
        n_envs=n_envs,
        reports_dir=out_dir,
    )
    save_rules(optimized_preset, out_dir / "optimized_rules.json")

    if not changelog_file.exists():
        changelog_file.write_text(
            f"# Журнал патчей авто-ребаланса ARES (Changelog)\n\n"
            f"- **Пресет:** {preset.name}\n"
            f"- **Статус:** Критических перекосов, требующих правки, не зафиксировано "
            f"(или равновесие достигнуто на 1-й итерации).\n",
            encoding="utf-8",
        )

    # 3. Турнир ПОСЛЕ патчей
    _log(f"  [3/3] Круговой турнир 8x8 ПОСЛЕ патчей (timesteps={tournament_timesteps}, eps={tournament_episodes})...")
    after_dir = out_dir / "after"
    tourn_after = run_round_robin_tournament(
        optimized_preset,
        n_episodes=tournament_episodes,
        timesteps=tournament_timesteps,
        reports_dir=str(after_dir),
        export_artifacts=True,
        n_envs=1,
    )
    if (after_dir / "matchup_matrix.png").exists():
        shutil.copyfile(after_dir / "matchup_matrix.png", out_dir / "matchup_matrix.png")

    summary_before = _summarize_nash(tourn_before)
    summary_after = _summarize_nash(tourn_after)

    payload: dict[str, Any] = {
        "title": title,
        "preset_file": preset_filename,
        "preset_name": preset.name,
        "max_actions_per_turn": int(preset.combat_config.max_actions_per_turn),
        "enable_map": bool(preset.combat_config.enable_map),
        "resource_pools": list(tourn_before.get("resource_pools", [])),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "before": summary_before,
        "after": summary_after,
        "convergence_history": history,
    }
    if track_d100_split:
        payload["d100_vs_pool"] = {
            "before": _d100_vs_pool_split(summary_before),
            "after": _d100_vs_pool_split(summary_after),
        }

    (out_dir / "report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(_render_multi_archetype_md(payload), encoding="utf-8")
    _log(
        f"  [OK] {title}: Var {summary_before['meta_variance']:.2f} -> {summary_after['meta_variance']:.2f} | "
        f"Ent {summary_before['meta_entropy']:.3f} -> {summary_after['meta_entropy']:.3f} | "
        f"TTK {summary_before['avg_ttk']:.1f} -> {summary_after['avg_ttk']:.1f} "
        f"({payload['elapsed_sec']:.1f}s)"
    )
    return payload


def run_party_3v3_experiment(
    out_dir: Path,
    total_timesteps: int = 16_000,
    n_envs: int = 4,
    n_episodes: int = 100,
) -> dict[str, Any]:
    """
    Выполняет стресс-тест тактического отрядного боя 3x3 (party_tactical_3v3.json):
    обучение SubprocVecEnv, оценка (Random/Greedy/Mirror), отчёт СППР, граф, тепловая карта,
    Synergy Lift и сохранение реплеев боя.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    preset = load_rules("party_tactical_3v3.json")
    party = preset.build_player_party()
    leader = party[0]

    _log(
        f"\n[ЭКСПЕРИМЕНТ: Отрядный бой 3x3] Пресет=party_tactical_3v3.json, "
        f"timesteps={total_timesteps}, n_envs={n_envs}, episodes={n_episodes}"
    )
    model = train_agent(
        preset=preset,
        total_timesteps=total_timesteps,
        model_path=None,
        n_envs=n_envs,
        use_subproc=True,
    )
    eval_results = evaluate_agent(
        model=model,
        preset=preset,
        n_episodes=n_episodes,
    )
    report = generate_balance_report(
        eval_results=eval_results,
        skills_list=leader.skills,
        actor_context=_actor_to_context(leader),
        export_graph=True,
        actor=leader,
        reports_dir=out_dir,
    )

    report_json_path = out_dir / "report.json"
    report_json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    replays_data = [r.model_dump() for r in report.replays]
    (out_dir / "replays.json").write_text(
        json.dumps(replays_data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines: list[str] = [
        "# Отчёт СППР — Тактический отрядный бой 3×3",
        "",
        f"- **Пресет:** `{preset.name}` (`presets/party_tactical_3v3.json`)",
        f"- **Отряд игрока:** {', '.join(f'{a.name} ({a.role}, {a.zone.value})' for a in party)}",
        f"- **Отряд противников:** {', '.join(f'{e.name} ({e.role}, {e.zone.value})' for e in preset.build_enemy_party())}",
        "",
        "## Метрики баланса",
        "",
        "| Оппонент | Win Rate | Средний TTK |",
        "|----------|----------|-------------|",
        f"| vs Random | {report.win_rate_vs_random:.1f}% | {report.avg_ttk_vs_random:.1f} ходов |",
        f"| vs Greedy | {report.win_rate_vs_greedy:.1f}% | {report.avg_ttk_vs_greedy:.1f} ходов |",
        f"| vs Self-Play (Mirror fallback) | {report.win_rate_vs_mirror:.1f}% | {report.avg_ttk_vs_mirror:.1f} ходов |",
        "",
        "## Топ-5 синергий по реальному вкладу (Synergy Lift ΔWR)",
        "",
        "| Связка (A -> B) | ΔWR | WR с ней | WR без неё | Выборка (с / без) |",
        "|-----------------|-----|----------|------------|-------------------|",
    ]
    for item in report.synergy_lifts[:5]:
        lines.append(
            f"| {item.source_skill} -> {item.target_skill} | {item.lift_wr:+.1f}% | "
            f"{item.wr_with:.1f}% | {item.wr_without:.1f}% | {item.sample_with} / {item.sample_without} |"
        )
    if not report.synergy_lifts:
        lines.append("| (нет связок с достаточной выборкой) | — | — | — | — |")
    lines.append("")

    if report.synergy_cycles:
        lines.append("## Замкнутые циклы ротаций (NetworkX)")
        lines.append("")
        for chain, min_w in report.synergy_cycles:
            lines.append(f"- {' -> '.join(chain)} (мин. вес: {min_w})")
        lines.append("")

    if report.key_synergy_nodes:
        lines.append("## Ключевые тактические узлы (Betweenness Centrality)")
        lines.append("")
        for node_name, score in report.key_synergy_nodes:
            lines.append(f"- **{node_name}**: `{score:.3f}`")
        lines.append("")

    if report.recommendations:
        lines.append("## Рекомендации по навыкам")
        lines.append("")
        for rec in report.recommendations:
            lines.append(
                f"- **{rec.skill_name}** (dmg {rec.damage_delta:+d}, cd {rec.cooldown_delta:+d}, "
                f"cost {rec.cost_delta:+d}): {rec.reason}"
            )
        lines.append("")

    if report.stat_recommendations:
        lines.append("## Рекомендации по базовым характеристикам ([STAT])")
        lines.append("")
        for sr in report.stat_recommendations:
            lines.append(
                f"- **{sr.actor_name}.{sr.stat_name}**: {sr.current_value:.0f} -> {sr.new_value:.0f} "
                f"({sr.delta:+.0f}) — {sr.reason}"
            )
        lines.append("")

    if report.replays:
        lines.append("## Отобранные реплеи боёв")
        lines.append("")
        for rep in report.replays:
            lines.append(
                f"### [{rep.anomaly_tag}] {rep.replay_id} (vs {rep.opponent_type}, "
                f"{rep.outcome.upper()}, {rep.turns} ходов)"
            )
            lines.append("```text")
            lines.extend(rep.steps[:40])
            if len(rep.steps) > 40:
                lines.append(f"... (ещё {len(rep.steps) - 40} строк)")
            lines.append("```")
            lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    elapsed = round(time.perf_counter() - t_start, 2)
    _log(
        f"  [OK] Party 3x3: WR(R/G/M)={report.win_rate_vs_random:.1f}%/"
        f"{report.win_rate_vs_greedy:.1f}%/{report.win_rate_vs_mirror:.1f}%, "
        f"синергий={len(report.synergy_lifts)}, реплеев={len(report.replays)} ({elapsed:.1f}s)"
    )
    return {
        "preset_file": "party_tactical_3v3.json",
        "preset_name": preset.name,
        "elapsed_sec": elapsed,
        "report": report.model_dump(),
    }


def _bench_single_vec_mode(preset: Any, steps: int, n_envs: int, use_subproc: bool) -> dict[str, Any]:
    """Замеряет отдельно время инициализации среды и время цикла model.learn()."""
    t0 = time.perf_counter()
    vec_env = build_vec_combat_env(
        player=preset.build_player(),
        enemy=preset.build_enemy(),
        config=preset.combat_config,
        enemy_type="random",
        enemies_pool=[preset.build_enemy()],
        n_envs=n_envs,
        use_subproc=use_subproc,
    )
    spawn_sec = time.perf_counter() - t0
    cls_name = type(vec_env).__name__
    n_steps = max(64, min(256, max(1, steps // (2 * n_envs))))
    batch_size = min(64, n_steps * n_envs)
    try:
        t1 = time.perf_counter()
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
        model.learn(total_timesteps=steps)
        learn_sec = time.perf_counter() - t1
    finally:
        vec_env.close()

    total_sec = spawn_sec + learn_sec
    return {
        "vec_env_class": cls_name,
        "n_envs": n_envs,
        "use_subproc": use_subproc,
        "timesteps": steps,
        "spawn_sec": round(spawn_sec, 4),
        "learn_sec": round(learn_sec, 4),
        "total_sec": round(total_sec, 4),
        "steps_per_sec_learn": round(steps / max(1e-6, learn_sec), 2),
        "steps_per_sec_total": round(steps / max(1e-6, total_sec), 2),
    }


def run_scaling_benchmark(out_path: Path, total_timesteps: int = 20_000) -> dict[str, Any]:
    """Сравнивает DummyVecEnv (n_envs=1) и SubprocVecEnv (n_envs=4) на massive_rules.json."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preset = load_rules("massive_rules.json")
    _log(f"\n[ЭКСПЕРИМЕНТ: Масштабирование SubprocVecEnv] massive_rules.json @ {total_timesteps} steps")

    res_n1 = _bench_single_vec_mode(preset, total_timesteps, n_envs=1, use_subproc=False)
    _log(
        f"  DummyVecEnv x1 : spawn={res_n1['spawn_sec']:.2f}s | learn={res_n1['learn_sec']:.2f}s | "
        f"total={res_n1['total_sec']:.2f}s | sps={res_n1['steps_per_sec_learn']:.0f}"
    )

    res_n4 = _bench_single_vec_mode(preset, total_timesteps, n_envs=4, use_subproc=True)
    _log(
        f"  SubprocVecEnv x4: spawn={res_n4['spawn_sec']:.2f}s | learn={res_n4['learn_sec']:.2f}s | "
        f"total={res_n4['total_sec']:.2f}s | sps={res_n4['steps_per_sec_learn']:.0f}"
    )

    speedup_learn = round(res_n1["learn_sec"] / max(1e-6, res_n4["learn_sec"]), 3)
    speedup_total = round(res_n1["total_sec"] / max(1e-6, res_n4["total_sec"]), 3)

    payload = {
        "preset_file": "massive_rules.json",
        "total_timesteps": total_timesteps,
        "spawn_sec": res_n4["spawn_sec"],
        "learn_sec": res_n4["learn_sec"],
        "total_sec": res_n4["total_sec"],
        "speedup_learn": speedup_learn,
        "speedup_total": speedup_total,
        "dummy_n1": res_n1,
        "subproc_n4": res_n4,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"  [OK] Speedup (learn): {speedup_learn:.2f}x | Speedup (total): {speedup_total:.2f}x")
    return payload


def write_summary_comparison(
    out_path: Path,
    multi_results: list[dict[str, Any]],
    party_res: dict[str, Any],
    scaling_res: dict[str, Any],
) -> str:
    """Формирует единый сводный отчёт summary_comparison.md по всем 4 пресетам и масштабированию."""
    lines: list[str] = [
        "# Сводный кросс-системный бенчмарк ARES v0.4.0 (Глава 3 ВКР)",
        "",
        "## 1. Турниры 8×8 и макро-ребаланс Closed-Loop (ДО vs ПОСЛЕ)",
        "",
        "| Система (Пресет) | Variance ДО → ПОСЛЕ | Entropy ДО → ПОСЛЕ | Avg TTK ДО → ПОСЛЕ | Классов в Нэше (>1%) | Вытеснено (0%) |",
        "|------------------|---------------------|--------------------|--------------------|----------------------|----------------|",
    ]

    for item in multi_results:
        b = item["before"]
        a = item["after"]
        n_total = len(b["per_archetype"])
        lines.append(
            f"| {item['title']} | {b['meta_variance']:.2f} → {a['meta_variance']:.2f} | "
            f"{b['meta_entropy']:.3f} → {a['meta_entropy']:.3f} | "
            f"{b['avg_ttk']:.1f} → {a['avg_ttk']:.1f} | "
            f"{len(b['dominant_meta'])}/{n_total} → {len(a['dominant_meta'])}/{n_total} | "
            f"{len(b['extinct_archetypes'])} → {len(a['extinct_archetypes'])} |"
        )
    lines.append("")

    for item in multi_results:
        b = item["before"]
        a = item["after"]
        lines.extend([
            f"### {item['title']} (`{item['preset_file']}`)",
            "",
            f"- **Равновесие Нэша ДО:** {b['nash_summary']}",
            f"- **Равновесие Нэша ПОСЛЕ:** {a['nash_summary']}",
            "",
            "| Архетип | WR ДО | Доля Нэша ДО | WR ПОСЛЕ | Доля Нэша ПОСЛЕ | ΔWR |",
            "|---------|-------|--------------|----------|-----------------|-----|",
        ])
        after_map = {r["name"]: r for r in a["per_archetype"]}
        for rb in b["per_archetype"]:
            ra = after_map.get(rb["name"], {"avg_wr": 0.0, "nash_share": 0.0})
            lines.append(
                f"| {rb['name']} | {rb['avg_wr']:.1f}% | {rb['nash_share']:.1f}% | "
                f"{ra['avg_wr']:.1f}% | {ra['nash_share']:.1f}% | {ra['avg_wr'] - rb['avg_wr']:+.1f}% |"
            )
        lines.append("")

        if "d100_vs_pool" in item:
            sb = item["d100_vs_pool"]["before"]
            sa = item["d100_vs_pool"]["after"]
            lines.extend([
                "| Подсистема (d100 vs Pool) | Ср. WR ДО | Нэш ДО | Ср. WR ПОСЛЕ | Нэш ПОСЛЕ | ΔWR |",
                "|---------------------------|-----------|--------|--------------|----------|-----|",
                f"| d100_under (4 архетипа) | {sb['d100_under']['mean_wr']:.1f}% | "
                f"{sb['d100_under']['total_nash_share']:.1f}% | "
                f"{sa['d100_under']['mean_wr']:.1f}% | {sa['d100_under']['total_nash_share']:.1f}% | "
                f"{sa['d100_under']['mean_wr'] - sb['d100_under']['mean_wr']:+.1f}% |",
                f"| dice_pool (4 архетипа) | {sb['dice_pool']['mean_wr']:.1f}% | "
                f"{sb['dice_pool']['total_nash_share']:.1f}% | "
                f"{sa['dice_pool']['mean_wr']:.1f}% | {sa['dice_pool']['total_nash_share']:.1f}% | "
                f"{sa['dice_pool']['mean_wr'] - sb['dice_pool']['mean_wr']:+.1f}% |",
                "",
            ])

    rep = party_res["report"]
    lines.extend([
        "## 2. Тактический отрядный бой 3×3 (`presets/party_tactical_3v3.json`)",
        "",
        "| Режим оценки | Win Rate | Средний TTK |",
        "|--------------|----------|-------------|",
        f"| vs Random | {rep['win_rate_vs_random']:.1f}% | {rep['avg_ttk_vs_random']:.1f} ходов |",
        f"| vs Greedy | {rep['win_rate_vs_greedy']:.1f}% | {rep['avg_ttk_vs_greedy']:.1f} ходов |",
        f"| vs Self-Play (Mirror fallback) | {rep['win_rate_vs_mirror']:.1f}% | {rep['avg_ttk_vs_mirror']:.1f} ходов |",
        "",
        "**Топ-5 синергий (Synergy Lift ΔWR):**",
        "",
    ])
    for syn in rep.get("synergy_lifts", [])[:5]:
        lines.append(
            f"- `{syn['source_skill']} -> {syn['target_skill']}`: **ΔWR = {syn['lift_wr']:+.1f}%** "
            f"(WR с ней {syn['wr_with']:.1f}% vs без неё {syn['wr_without']:.1f}%, "
            f"выборка {syn['sample_with']}/{syn['sample_without']})"
        )
    if not rep.get("synergy_lifts"):
        lines.append("- Не обнаружено связок с минимальной выборкой >= 3.")
    lines.extend([
        "",
        f"- **Циклы NetworkX:** {len(rep.get('synergy_cycles', []))}",
        f"- **Рекомендации СППР (навыки / статы):** {len(rep.get('recommendations', []))} / "
        f"{len(rep.get('stat_recommendations', []))}",
        f"- **Сохранено реплеев боя:** {len(rep.get('replays', []))}",
        "",
    ])

    d1 = scaling_res["dummy_n1"]
    s4 = scaling_res["subproc_n4"]
    lines.extend([
        "## 3. Масштабирование векторного обучения (`presets/massive_rules.json`, 20 000 шагов)",
        "",
        "| Конфигурация | Инициализация (`spawn_sec`) | Цикл обучения (`learn_sec`) | Итого (`total_sec`) | Скорость (`learn`) | Ускорение |",
        "|--------------|-----------------------------|-----------------------------|---------------------|--------------------|-----------|",
        f"| DummyVecEnv (`n_envs=1`) | {d1['spawn_sec']:.2f} с | {d1['learn_sec']:.2f} с | "
        f"{d1['total_sec']:.2f} с | {d1['steps_per_sec_learn']:.0f} шагов/с | 1.00× |",
        f"| SubprocVecEnv (`n_envs=4`) | {s4['spawn_sec']:.2f} с | {s4['learn_sec']:.2f} с | "
        f"{s4['total_sec']:.2f} с | {s4['steps_per_sec_learn']:.0f} шагов/с | "
        f"**{scaling_res['speedup_learn']:.2f}×** (learn) / **{scaling_res['speedup_total']:.2f}×** (total) |",
        "",
        "## 4. Сгенерированные директории артефактов",
        "",
        "- `reports/vkr_benchmark/dnd_8x8/` — матрицы `matchup_matrix.png`, `matchup_matrix_before.png`, граф `synergy_graph.png/.html`, `transition_heatmap.png`, `convergence_history.png/.json`, `changelog.md`, `optimized_rules.json`, `report.md/.json`",
        "- `reports/vkr_benchmark/pf2e_8x8/` — аналогичный пакет для Pathfinder 2e Remaster (3 ОД + MAP)",
        "- `reports/vkr_benchmark/d100_8x8/` — аналогичный пакет для гибридного пресета `d100_under` vs `dice_pool`",
        "- `reports/vkr_benchmark/party_3v3/` — `report.md/.json`, `replays.json`, `synergy_graph.png/.html`, `transition_heatmap.png`",
        "- `reports/vkr_benchmark/scaling_benchmark.json` — профилирование `DummyVecEnv` vs `SubprocVecEnv`",
        "",
    ])

    text = "\n".join(lines)
    out_path.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    """Точка входа пакетного бенчмарка ВКР."""
    total_start = time.perf_counter()
    VKR_ROOT.mkdir(parents=True, exist_ok=True)
    _log(f"=== Запуск пакетного бенчмарка ARES v0.4.0 -> {VKR_ROOT} ===")

    dnd_res = run_multi_archetype_experiment(
        preset_filename="dnd_archetypes.json",
        out_dir=VKR_ROOT / "dnd_8x8",
        title="D&D 5e (8×8 архетипов, 5-й уровень)",
        closed_loop_iterations=4,
        closed_loop_timesteps=12_000,
        closed_loop_episodes=60,
        tournament_timesteps=4_000,
        tournament_episodes=50,
        n_envs=4,
        track_d100_split=False,
    )
    pf2e_res = run_multi_archetype_experiment(
        preset_filename="pf2e_3action_rules.json",
        out_dir=VKR_ROOT / "pf2e_8x8",
        title="Pathfinder 2e Remaster (8×8 архетипов, 3 ОД + MAP)",
        closed_loop_iterations=4,
        closed_loop_timesteps=12_000,
        closed_loop_episodes=60,
        tournament_timesteps=4_000,
        tournament_episodes=50,
        n_envs=4,
        track_d100_split=False,
    )
    d100_res = run_multi_archetype_experiment(
        preset_filename="d100_pool_rules.json",
        out_dir=VKR_ROOT / "d100_8x8",
        title="Dark Fantasy Hybrid (4 d100_under + 4 dice_pool)",
        closed_loop_iterations=4,
        closed_loop_timesteps=12_000,
        closed_loop_episodes=60,
        tournament_timesteps=4_000,
        tournament_episodes=50,
        n_envs=4,
        track_d100_split=True,
    )
    party_res = run_party_3v3_experiment(
        out_dir=VKR_ROOT / "party_3v3",
        total_timesteps=16_000,
        n_envs=4,
        n_episodes=100,
    )
    scaling_res = run_scaling_benchmark(
        out_path=VKR_ROOT / "scaling_benchmark.json",
        total_timesteps=20_000,
    )

    summary_path = VKR_ROOT / "summary_comparison.md"
    write_summary_comparison(
        out_path=summary_path,
        multi_results=[dnd_res, pf2e_res, d100_res],
        party_res=party_res,
        scaling_res=scaling_res,
    )
    _log(
        f"\n[DONE] Полный пакет артефактов ВКР сформирован за "
        f"{time.perf_counter() - total_start:.1f}s -> {summary_path}"
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
