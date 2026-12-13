"""
simulator.py — Универсальный пошаговый боевой движок 1v1 для ARES.

Обрабатывает кулдауны, затраты универсальных ресурсов (MP, ОД, выносливость,
воля и др.), расчёт урона по формулам костей (dice_engine), декларативные
стратегии разрешения действий (d20_over, saving_throw, d100_under, dice_pool,
auto), регенерацию ресурсов и условия завершения боя.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Optional

import numpy as np

from ares.dice_engine import roll_dice_pool, roll_formula
from ares.models import Actor, CombatConfig, Skill


class CombatSimulator:
    """
    Пошаговый боевой движок для 1v1 столкновения.

    Управляет двумя бойцами (player и enemy), отслеживает кулдауны,
    ресурсные пулы и номер текущего хода. Предоставляет интерфейс для среды
    Gymnasium: маска действий, применение действия, получение состояния.
    """

    def __init__(
        self,
        player: Actor,
        enemy: Actor,
        config: CombatConfig | None = None,
        seed: int | None = None,
    ) -> None:
        """
        Инициализация симулятора.

        Args:
            player: Шаблон актёра-игрока (будет скопирован при reset).
            enemy: Шаблон актёра-врага (будет скопирован при reset).
            config: Конфигурация боя (лимит ходов, реген маны, стохастизм).
            seed: Зерно генератора случайных чисел для воспроизводимости.
        """
        self._player_template = player
        self._enemy_template = enemy
        self.config = config or CombatConfig()
        self.rng = np.random.RandomState(seed)
        self.py_rng = random.Random(seed)

        self.player: Actor = None  # type: ignore[assignment]
        self.enemy: Actor = None   # type: ignore[assignment]
        self.turn: int = 0

        self.reset()

    def seed(self, seed_val: int) -> None:
        """Синхронно устанавливает зерно для numpy и random.Random."""
        self.rng.seed(seed_val)
        self.py_rng.seed(seed_val)

    # ------------------------------------------------------------------
    # Сброс состояния
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """
        Полный сброс боя в начальное состояние.

        Создаёт глубокие копии шаблонов бойцов, обнуляет кулдауны
        и счётчик ходов.
        """
        self.player = copy.deepcopy(self._player_template)
        self.enemy = copy.deepcopy(self._enemy_template)

        self.player.init_cooldowns()
        self.enemy.init_cooldowns()

        self.turn = 0

    # ------------------------------------------------------------------
    # Фаза начала хода (регенерация ресурсов, обработка DoT и STUN)
    # ------------------------------------------------------------------

    def start_turn_phase(self, actor: Actor) -> bool:
        """
        Фаза начала хода: восстанавливает ресурсы по actor.resource_regen,
        обрабатывает периодический урон (DoT) и проверяет оглушение.

        Args:
            actor: Боец, чей ход начинается.

        Returns:
            bool: True, если боец оглушён (должен пропустить ход).
        """
        for res_name, regen_val in actor.resource_regen.items():
            cur_val = actor.resources.get(res_name, 0)
            max_val = actor.max_resources.get(res_name, cur_val + regen_val)
            actor.resources[res_name] = min(max_val, max(0, cur_val + regen_val))

        if "mp" in actor.resources:
            actor.mp = actor.resources["mp"]

        is_stunned = False
        for effect in actor.active_effects:
            if effect.effect_type == "ДоТ (периодический урон)":
                actor.hp = max(0, actor.hp - effect.value)
            elif effect.effect_type == "Оглушение":
                is_stunned = True

        return is_stunned

    # ------------------------------------------------------------------
    # Маска действий
    # ------------------------------------------------------------------

    def get_valid_actions(self, actor: Actor) -> list[bool]:
        """
        Возвращает булев список валидных действий для указанного актёра.

        Если на бойце висит STUN, все навыки недоступны.
        В противном случае навык доступен, если хватает ВСЕХ требуемых ресурсов
        из skill.resource_costs и обнулён кулдаун.
        Последний элемент списка — пропуск / завершение хода (всегда доступен).
        """
        mask: list[bool] = []
        is_stunned = any(e.effect_type == "Оглушение" for e in actor.active_effects)

        for i, skill in enumerate(actor.skills):
            if is_stunned:
                mask.append(False)
                continue

            cooldown_ok = actor.cooldowns[i] == 0
            resources_ok = all(
                actor.resources.get(res_name, 0) >= cost_val
                for res_name, cost_val in skill.resource_costs.items()
            )
            if resources_ok and skill.cost > 0 and "mp" not in skill.resource_costs:
                resources_ok = actor.resources.get("mp", actor.mp) >= skill.cost

            mask.append(cooldown_ok and resources_ok)

        mask.append(True)
        return mask

    # ------------------------------------------------------------------
    # Вспомогательные методы расчёта урона и затрат ресурсов
    # ------------------------------------------------------------------

    def _deduct_resources(self, actor: Actor, skill: Skill) -> str:
        """Списывает все ресурсы по skill.resource_costs и возвращает строку для лога."""
        spent_parts: list[str] = []
        for res_name, cost_val in skill.resource_costs.items():
            if cost_val > 0:
                actor.resources[res_name] = max(0, actor.resources.get(res_name, 0) - cost_val)
                spent_parts.append(f"-{cost_val} {res_name}")

        if "mp" in actor.resources:
            actor.mp = actor.resources["mp"]
        elif skill.cost > 0:
            actor.mp = max(0, actor.mp - skill.cost)
            spent_parts.append(f"-{skill.cost} mp")

        if not spent_parts:
            return ""

        rem_parts = [f"{k}={v}" for k, v in actor.resources.items()]
        return f" | Затраты: {', '.join(spent_parts)} (остаток: {', '.join(rem_parts)})"

    def _build_formula_context(self, actor: Actor, effective_attack: int) -> dict[str, int]:
        """Собирает словарь параметров актёра для безопасной подстановки в формулы."""
        ctx: dict[str, int] = {
            "attack_bonus": int(getattr(actor, "attack_bonus", 3)),
            "ac": int(getattr(actor, "ac", 10)),
            "save_bonus": int(getattr(actor, "save_bonus", 2)),
            "hp": int(actor.hp),
            "max_hp": int(actor.max_hp),
            "mp": int(actor.mp),
            "max_mp": int(actor.max_mp),
            "attack": int(effective_attack),
            "defense": int(getattr(actor, "defense", 0)),
        }
        for res_name, res_val in actor.resources.items():
            ctx.setdefault(res_name, int(res_val))
        return ctx

    def _evaluate_damage_value(
        self,
        actor: Actor,
        skill: Skill,
        atk_buff: int,
        effective_attack: int,
        effective_defense: int,
        is_pool: bool = False,
        successes: int = 1,
    ) -> tuple[int, str]:
        """
        Вычисляет базовый урон (из damage_formula, параметров пула или плоского damage).
        """
        if is_pool:
            if successes <= 0:
                return 0, ""
            if skill.damage_formula:
                ctx = self._build_formula_context(actor, effective_attack)
                formula_val, breakdown = roll_formula(skill.damage_formula, ctx, self.py_rng)
                raw = formula_val * successes + atk_buff - effective_defense
                dmg = max(1, math.ceil(raw)) if (formula_val > 0 or atk_buff > 0) else 0
                return dmg, f"формула {breakdown} x {successes} усп."

            params = skill.resolution_params or {}
            dmg_per_success = int(params.get("damage_per_success", skill.damage if skill.damage > 0 else 5))
            if dmg_per_success <= 0 and atk_buff <= 0:
                return 0, ""
            raw = successes * dmg_per_success + atk_buff - effective_defense
            return max(1, math.ceil(raw)), f"({successes} x {dmg_per_success})"

        if skill.damage_formula:
            ctx = self._build_formula_context(actor, effective_attack)
            formula_val, breakdown = roll_formula(skill.damage_formula, ctx, self.py_rng)
            raw = formula_val + atk_buff - effective_defense
            dmg = max(1, math.ceil(raw)) if (formula_val > 0 or atk_buff > 0) else 0
            return dmg, breakdown

        if skill.damage <= 0:
            return 0, ""

        raw_damage = float(skill.damage + effective_attack - effective_defense)
        if self.config.is_stochastic:
            variance = self.rng.uniform(1.0 - skill.damage_variance, 1.0 + skill.damage_variance)
            raw_damage *= variance
        return max(1, math.ceil(raw_damage)), ""

    def _get_resolution_type(self, skill: Skill) -> str:
        """Возвращает нормализованный тип разрешения действия для навыка."""
        res_type = getattr(skill, "resolution_type", None)
        if res_type:
            return res_type
        delivery = getattr(skill, "delivery_type", "attack_roll")
        return "d20_over" if delivery == "attack_roll" else delivery

    def _resolve_d20_over(
        self,
        actor: Actor,
        target: Actor,
        skill: Skill,
        atk_buff: int,
        effective_attack: int,
        effective_defense: int,
        cost_log: str,
        verbose: bool,
    ) -> tuple[bool, bool, int]:
        """Разрешение атаки броском 1d20 + attack_bonus >= target.ac."""
        d20 = self.py_rng.randint(1, 20)
        atk_bonus = getattr(actor, "attack_bonus", 3)
        total_attack = d20 + atk_bonus
        target_ac = getattr(target, "ac", 10)

        if d20 == 1:
            if verbose:
                print(
                    f"[D20] {actor.name} применяет '{skill.name}' -> "
                    f"Натуральная 1! КРИТИЧЕСКИЙ ПРОМАХ!{cost_log}"
                )
            return False, False, 0

        if d20 == 20:
            dmg, breakdown = self._evaluate_damage_value(
                actor, skill, atk_buff, effective_attack, effective_defense
            )
            dmg *= 2
            if verbose:
                extra = f" {breakdown}" if breakdown else ""
                print(
                    f"[D20] {actor.name} применяет '{skill.name}' -> "
                    f"Натуральная 20! КРИТИЧЕСКОЕ ПОПАДАНИЕ! Урон удвоен ({dmg}){extra}{cost_log}"
                )
            return True, True, dmg

        if total_attack >= target_ac:
            dmg, breakdown = self._evaluate_damage_value(
                actor, skill, atk_buff, effective_attack, effective_defense
            )
            if verbose:
                extra = f" {breakdown}" if breakdown else ""
                print(
                    f"[D20] {actor.name} применяет '{skill.name}': "
                    f"{d20} + {atk_bonus} = {total_attack} vs AC {target_ac} -> "
                    f"ПОПАДАНИЕ ({dmg} урона){extra}{cost_log}"
                )
            return True, True, dmg

        if verbose:
            print(
                f"[D20] {actor.name} применяет '{skill.name}': "
                f"{d20} + {atk_bonus} = {total_attack} vs AC {target_ac} -> ПРОМАХ{cost_log}"
            )
        return False, False, 0

    def _resolve_saving_throw(
        self,
        actor: Actor,
        target: Actor,
        skill: Skill,
        atk_buff: int,
        effective_attack: int,
        effective_defense: int,
        cost_log: str,
        verbose: bool,
    ) -> tuple[bool, bool, int]:
        """Разрешение спасброском цели: 1d20 + save_bonus >= skill.dc."""
        dmg, breakdown = self._evaluate_damage_value(
            actor, skill, atk_buff, effective_attack, effective_defense
        )
        d20 = self.py_rng.randint(1, 20)
        save_bonus = getattr(target, "save_bonus", 2)
        total_save = d20 + save_bonus
        dc = getattr(skill, "dc", 13)
        extra = f" {breakdown}" if breakdown else ""

        if total_save >= dc:
            half = getattr(skill, "half_on_save", True)
            if half:
                final_dmg = max(1, dmg // 2) if dmg > 0 else 0
                outcome = f"УСПЕХ (Половинный урон: {final_dmg}, без эффектов)"
            else:
                final_dmg = 0
                outcome = "УСПЕХ (Уклонение, без эффектов)"
            if verbose:
                print(
                    f"[SAVE] {actor.name} применяет '{skill.name}'. "
                    f"Спасбросок {target.name}: {d20} + {save_bonus} = {total_save} vs DC {dc} -> "
                    f"{outcome}{extra}{cost_log}"
                )
            return True, False, final_dmg

        if verbose:
            print(
                f"[SAVE] {actor.name} применяет '{skill.name}'. "
                f"Спасбросок {target.name}: {d20} + {save_bonus} = {total_save} vs DC {dc} -> "
                f"ПРОВАЛ (Полный урон: {dmg} и эффекты){extra}{cost_log}"
            )
        return True, True, dmg

    def _resolve_d100_under(
        self,
        actor: Actor,
        skill: Skill,
        atk_buff: int,
        effective_attack: int,
        effective_defense: int,
        cost_log: str,
        verbose: bool,
    ) -> tuple[bool, bool, int]:
        """Разрешение процентным броском: 1d100 <= threshold (крит <= threshold//5, провал >= 96)."""
        roll = self.py_rng.randint(1, 100)
        params = skill.resolution_params or {}
        threshold = int(params.get("target_roll", 50 + getattr(actor, "attack_bonus", 3) * 5))
        crit_threshold = max(1, threshold // 5)

        if roll >= 96:
            if verbose:
                print(
                    f"[D100] {actor.name} применяет '{skill.name}': "
                    f"{roll} vs <= {threshold} -> КРИТИЧЕСКИЙ ПРОВАЛ (>= 96)!{cost_log}"
                )
            return False, False, 0

        if roll <= crit_threshold and roll <= threshold:
            dmg, breakdown = self._evaluate_damage_value(
                actor, skill, atk_buff, effective_attack, effective_defense
            )
            dmg = math.ceil(dmg * 1.5) if dmg > 0 else 0
            if verbose:
                extra = f" {breakdown}" if breakdown else ""
                print(
                    f"[D100] {actor.name} применяет '{skill.name}': "
                    f"{roll} <= {crit_threshold} (порог {threshold}) -> "
                    f"КРИТИЧЕСКИЙ УСПЕХ (1.5x урон: {dmg}){extra}{cost_log}"
                )
            return True, True, dmg

        if roll <= threshold:
            dmg, breakdown = self._evaluate_damage_value(
                actor, skill, atk_buff, effective_attack, effective_defense
            )
            if verbose:
                extra = f" {breakdown}" if breakdown else ""
                print(
                    f"[D100] {actor.name} применяет '{skill.name}': "
                    f"{roll} <= {threshold} -> УСПЕХ ({dmg} урона){extra}{cost_log}"
                )
            return True, True, dmg

        if verbose:
            print(
                f"[D100] {actor.name} применяет '{skill.name}': "
                f"{roll} > {threshold} -> ПРОМАХ{cost_log}"
            )
        return False, False, 0

    def _resolve_dice_pool(
        self,
        actor: Actor,
        skill: Skill,
        atk_buff: int,
        effective_attack: int,
        effective_defense: int,
        cost_log: str,
        verbose: bool,
    ) -> tuple[bool, bool, int]:
        """Разрешение пулом костей: бросок pool_size * d(die_faces) >= success_threshold."""
        params = skill.resolution_params or {}
        pool_size = int(params.get("pool_size", 5))
        die_faces = int(params.get("die_faces", 10))
        success_threshold = int(params.get("success_threshold", 8))

        successes, dice_rolls = roll_dice_pool(pool_size, die_faces, success_threshold, self.py_rng)
        if successes == 0:
            if verbose:
                print(
                    f"[POOL] {actor.name} применяет '{skill.name}': "
                    f"{pool_size}d{die_faces} >= {success_threshold} -> {dice_rolls} "
                    f"(успехов: 0) -> ПРОВАЛ{cost_log}"
                )
            return False, False, 0

        dmg, breakdown = self._evaluate_damage_value(
            actor,
            skill,
            atk_buff,
            effective_attack,
            effective_defense,
            is_pool=True,
            successes=successes,
        )
        if verbose:
            extra = f" {breakdown}" if breakdown else ""
            print(
                f"[POOL] {actor.name} применяет '{skill.name}': "
                f"{pool_size}d{die_faces} >= {success_threshold} -> {dice_rolls} "
                f"(успехов: {successes}) -> УСПЕХ ({dmg} урона){extra}{cost_log}"
            )
        return True, True, dmg

    def _resolve_auto(
        self,
        actor: Actor,
        skill: Skill,
        atk_buff: int,
        effective_attack: int,
        effective_defense: int,
        cost_log: str,
        verbose: bool,
    ) -> tuple[bool, bool, int]:
        """Гарантированное применение без бросков попадания."""
        dmg, breakdown = self._evaluate_damage_value(
            actor, skill, atk_buff, effective_attack, effective_defense
        )
        if verbose:
            extra = f" {breakdown}" if breakdown else ""
            print(
                f"[AUTO] {actor.name} применяет '{skill.name}' -> "
                f"Авто-применение ({dmg} урона){extra}{cost_log}"
            )
        return True, True, dmg

    # ------------------------------------------------------------------
    # Выполнение действия
    # ------------------------------------------------------------------

    def execute_action(
        self,
        actor: Actor,
        target: Actor,
        action_idx: int,
        verbose: bool = False,
    ) -> int:
        """
        Применяет действие актёра к цели по декларативной стратегии resolution_type.
        """
        num_skills = len(actor.skills)

        if action_idx >= num_skills:
            if verbose:
                print(f"[TURN] {actor.name} завершает / пропускает ход.")
            return 0

        skill = actor.skills[action_idx]
        cost_log = self._deduct_resources(actor, skill)

        atk_buff = sum(e.value for e in actor.active_effects if e.effect_type == "Усиление атаки")
        def_debuff = sum(e.value for e in target.active_effects if e.effect_type == "Срез брони")

        effective_attack = actor.attack + atk_buff
        effective_defense = max(0, target.defense - def_debuff)

        if not self.config.is_stochastic:
            hit_success, apply_effects, final_damage = self._resolve_auto(
                actor, skill, atk_buff, effective_attack, effective_defense, cost_log, verbose
            )
        else:
            res_type = self._get_resolution_type(skill)
            if res_type == "d20_over":
                hit_success, apply_effects, final_damage = self._resolve_d20_over(
                    actor, target, skill, atk_buff, effective_attack, effective_defense, cost_log, verbose
                )
            elif res_type == "saving_throw":
                hit_success, apply_effects, final_damage = self._resolve_saving_throw(
                    actor, target, skill, atk_buff, effective_attack, effective_defense, cost_log, verbose
                )
            elif res_type == "d100_under":
                hit_success, apply_effects, final_damage = self._resolve_d100_under(
                    actor, skill, atk_buff, effective_attack, effective_defense, cost_log, verbose
                )
            elif res_type == "dice_pool":
                hit_success, apply_effects, final_damage = self._resolve_dice_pool(
                    actor, skill, atk_buff, effective_attack, effective_defense, cost_log, verbose
                )
            else:
                hit_success, apply_effects, final_damage = self._resolve_auto(
                    actor, skill, atk_buff, effective_attack, effective_defense, cost_log, verbose
                )

        # Поглощение урона щитом
        if hit_success and final_damage > 0:
            if target.shield > 0:
                if target.shield >= final_damage:
                    target.shield -= final_damage
                    final_damage = 0
                else:
                    final_damage -= target.shield
                    target.shield = 0

            target.hp = max(0, target.hp - final_damage)

        # Наложение статус-эффекта
        if hit_success and apply_effects and skill.applied_effect is not None:
            effect_target = actor if skill.target_self else target
            existing = next(
                (e for e in effect_target.active_effects if e.name == skill.applied_effect.name),
                None,
            )
            if existing:
                existing.duration = max(existing.duration, skill.applied_effect.duration)
            else:
                effect_copy = copy.deepcopy(skill.applied_effect)
                effect_target.active_effects.append(effect_copy)

            if skill.applied_effect.effect_type == "Щит":
                effect_target.shield = skill.applied_effect.value

        if skill.cooldown > 0:
            actor.cooldowns[action_idx] = skill.cooldown

        return final_damage

    # ------------------------------------------------------------------
    # Обновление кулдаунов и регенерация маны
    # ------------------------------------------------------------------

    def tick_cooldowns(self, actor: Actor) -> None:
        """Уменьшает все активные кулдауны актёра на 1."""
        for i in range(len(actor.cooldowns)):
            if actor.cooldowns[i] > 0:
                actor.cooldowns[i] -= 1

    def regen_mp(self, actor: Actor) -> None:
        """
        Восстанавливает ману для обратной совместимости со старыми пресетами.
        Если 'mp' уже задан в actor.resource_regen, повторная регенерация пропускается.
        """
        if "mp" in actor.resource_regen:
            return
        if "mp" in actor.resources:
            max_mp = actor.max_resources.get("mp", actor.max_mp)
            actor.resources["mp"] = min(max_mp, actor.resources["mp"] + self.config.mp_regen)
            actor.mp = actor.resources["mp"]
        elif actor.max_mp > 0:
            actor.mp = min(actor.max_mp, actor.mp + self.config.mp_regen)

    # ------------------------------------------------------------------
    # Фаза конца хода
    # ------------------------------------------------------------------

    def end_turn_phase(self, actor: Actor) -> None:
        """
        Фаза конца хода: декремент длительностей эффектов, удаление истёкших,
        сброс прочности щита при истечении срока.
        """
        active = []
        for effect in actor.active_effects:
            effect.duration -= 1
            if effect.duration > 0:
                active.append(effect)
            else:
                if effect.effect_type == "Щит":
                    actor.shield = 0
        actor.active_effects = active

    # ------------------------------------------------------------------
    # Проверка завершения боя
    # ------------------------------------------------------------------

    def is_battle_over(self) -> bool:
        """Проверяет, завершился ли бой."""
        if self.player.hp <= 0:
            return True
        if self.enemy.hp <= 0:
            return True
        if self.turn >= self.config.max_turns:
            return True
        return False

    def get_winner(self) -> Optional[str]:
        """Определяет победителя после завершения боя."""
        if self.enemy.hp <= 0:
            return "player"
        if self.player.hp <= 0:
            return "enemy"
        return None

    # ------------------------------------------------------------------
    # Вектор состояния (для среды Gymnasium)
    # ------------------------------------------------------------------

    def _normalize_resources(self, actor: Actor) -> dict[str, float]:
        """Возвращает нормализованные в [0, 1] значения всех ресурсов актёра."""
        normalized: dict[str, float] = {}
        all_keys = set(actor.resources.keys()) | set(actor.max_resources.keys())
        for res_name in all_keys:
            cur_val = actor.resources.get(res_name, 0)
            max_val = actor.max_resources.get(res_name, cur_val)
            normalized[res_name] = 0.0 if max_val <= 0 else min(1.0, max(0.0, cur_val / max_val))
        return normalized

    def get_state(self) -> dict:
        """
        Возвращает словарь с текущим состоянием боя для формирования
        вектора наблюдений в среде Gymnasium.

        Все значения нормализованы в диапазон [0, 1].
        """
        p_hp = min(1.0, max(0.0, self.player.hp / max(1, self.player.max_hp)))
        p_mp = 0.0 if self.player.max_mp <= 0 else min(1.0, max(0.0, self.player.mp / self.player.max_mp))
        e_hp = min(1.0, max(0.0, self.enemy.hp / max(1, self.enemy.max_hp)))
        e_mp = 0.0 if self.enemy.max_mp <= 0 else min(1.0, max(0.0, self.enemy.mp / self.enemy.max_mp))

        player_cds: list[float] = []
        for i, skill in enumerate(self.player.skills):
            max_cd = max(1, skill.cooldown)
            current_cd = self.player.cooldowns[i] / max_cd if skill.cooldown > 0 else 0.0
            player_cds.append(current_cd)

        enemy_cds: list[float] = []
        for i, skill in enumerate(self.enemy.skills):
            max_cd = max(1, skill.cooldown)
            current_cd = self.enemy.cooldowns[i] / max_cd if skill.cooldown > 0 else 0.0
            enemy_cds.append(current_cd)

        p_stunned = 1.0 if any(e.effect_type == "Оглушение" for e in self.player.active_effects) else 0.0
        p_shield = min(self.player.shield / max(1, self.player.max_hp), 1.0)
        p_dot_turns = 0.0
        for e in self.player.active_effects:
            if e.effect_type == "ДоТ (периодический урон)":
                p_dot_turns = min(e.duration / 10.0, 1.0)
                break

        e_stunned = 1.0 if any(e.effect_type == "Оглушение" for e in self.enemy.active_effects) else 0.0
        e_shield = min(self.enemy.shield / max(1, self.enemy.max_hp), 1.0)
        e_dot_turns = 0.0
        for e in self.enemy.active_effects:
            if e.effect_type == "ДоТ (периодический урон)":
                e_dot_turns = min(e.duration / 10.0, 1.0)
                break

        p_ac = min(getattr(self.player, "ac", 10) / 30.0, 1.0)
        p_save = min(max(getattr(self.player, "save_bonus", 2) + 10, 0) / 30.0, 1.0)
        e_ac = min(getattr(self.enemy, "ac", 10) / 30.0, 1.0)
        e_save = min(max(getattr(self.enemy, "save_bonus", 2) + 10, 0) / 30.0, 1.0)

        return {
            "player_hp": p_hp,
            "player_mp": p_mp,
            "enemy_hp": e_hp,
            "enemy_mp": e_mp,
            "player_resources": self._normalize_resources(self.player),
            "enemy_resources": self._normalize_resources(self.enemy),
            "player_ac": p_ac,
            "player_save_bonus": p_save,
            "enemy_ac": e_ac,
            "enemy_save_bonus": e_save,
            "player_cooldowns": player_cds,
            "enemy_cooldowns": enemy_cds,
            "player_stunned": p_stunned,
            "player_shield": p_shield,
            "player_dot_turns": p_dot_turns,
            "enemy_stunned": e_stunned,
            "enemy_shield": e_shield,
            "enemy_dot_turns": e_dot_turns,
        }
