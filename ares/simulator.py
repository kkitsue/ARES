"""
simulator.py — Универсальный пошаговый боевой движок 1v1 и N×M для ARES.

Поддерживает:
  - Одиночные (1v1) и отрядные (N×M) столкновения с полной обратной совместимостью.
  - Тактические зоны дистанции (MELEE / MID / RANGED) и маневры перемещения (advance / retreat).
  - Броски d20 с преимуществом (advantage) и помехой (disadvantage), взаимным гашением
    и штрафом дальнобойных атак в ближнем бою (ranged_in_melee_penalty).
  - Реакции вне хода: on_enemy_spell (Контрзаклинание), on_enemy_retreat (Атака по возможности),
    on_hit_taken (Щит +AC до начала хода).
  - Область действия (single_enemy, all_enemies, single_ally, all_allies, self),
    лечение союзников (heal_formula), агро-систему (threat / TAUNT), MAP и armor_soak.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Literal, Optional

import numpy as np

from ares.dice_engine import (
    estimate_formula_expected_value,
    roll_d20,
    roll_dice_pool,
    roll_formula,
)
from ares.models import (
    Actor,
    CombatConfig,
    EffectType,
    RangeZone,
    Skill,
    SkillType,
    default_enemy,
    default_player,
    zone_distance,
)


class CombatSimulator:
    """
    Пошаговый боевой движок для 1v1 и командных N×M столкновений.

    В режиме 1v1 атрибуты self.player и self.enemy указывают на self.allies[0]
    и self.enemies[0], полностью сохраняя обратную совместимость со всеми модулями.
    """

    def __init__(
        self,
        player: Actor | None = None,
        enemy: Actor | None = None,
        config: CombatConfig | None = None,
        seed: int | None = None,
        allies: list[Actor] | None = None,
        enemies: list[Actor] | None = None,
    ) -> None:
        """
        Инициализация симулятора.

        Args:
            player: Шаблон актёра-игрока (для 1v1; игнорируется при передаче allies).
            enemy: Шаблон актёра-врага (для 1v1; игнорируется при передаче enemies).
            config: Конфигурация боя.
            seed: Зерно генератора случайных чисел.
            allies: Список шаблонов отряда игрока (для режима N×M).
            enemies: Список шаблонов отряда противников (для режима N×M).
        """
        self._allies_template: list[Actor] = (
            list(allies) if allies else [player or default_player()]
        )
        self._enemies_template: list[Actor] = (
            list(enemies) if enemies else [enemy or default_enemy()]
        )
        self.config = config or CombatConfig()
        self.rng = np.random.RandomState(seed)
        self.py_rng = random.Random(seed)

        self.allies: list[Actor] = []
        self.enemies: list[Actor] = []
        self.player: Actor = None  # type: ignore[assignment]
        self.enemy: Actor = None   # type: ignore[assignment]
        self.turn: int = 0
        self._attacks_this_turn: dict[int, int] = {}
        self._temp_ac_bonus: dict[int, int] = {}
        self._disengaged: set[int] = set()
        self.combat_log: list[str] = []

        self.reset()

    @property
    def _player_template(self) -> Actor:
        return self._allies_template[0]

    @_player_template.setter
    def _player_template(self, actor: Actor) -> None:
        self._allies_template[0] = actor

    @property
    def _enemy_template(self) -> Actor:
        return self._enemies_template[0]

    @_enemy_template.setter
    def _enemy_template(self, actor: Actor) -> None:
        self._enemies_template[0] = actor

    @property
    def player_attacks_this_turn(self) -> int:
        return self._attacks_this_turn.get(id(self.player), 0)

    @player_attacks_this_turn.setter
    def player_attacks_this_turn(self, value: int) -> None:
        self._attacks_this_turn[id(self.player)] = value

    @property
    def enemy_attacks_this_turn(self) -> int:
        return self._attacks_this_turn.get(id(self.enemy), 0)

    @enemy_attacks_this_turn.setter
    def enemy_attacks_this_turn(self, value: int) -> None:
        self._attacks_this_turn[id(self.enemy)] = value

    def seed(self, seed_val: int) -> None:
        """Синхронно устанавливает зерно для numpy и random.Random."""
        self.rng.seed(seed_val)
        self.py_rng.seed(seed_val)

    def _log(self, message: str, verbose: bool) -> None:
        """Сохраняет запись в combat_log и печатает её при verbose=True."""
        self.combat_log.append(message)
        if verbose:
            print(message)

    # ------------------------------------------------------------------
    # Сброс состояния
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """
        Полный сброс боя в начальное состояние.

        Создаёт глубокие копии всех бойцов (сохраняя их стартовые зоны),
        применяет экипировку, инициализирует кулдауны, сбрасывает угрозу,
        временные бонусы AC, счётчики MAP и журнал боя.
        """
        self.allies = [copy.deepcopy(a) for a in self._allies_template]
        self.enemies = [copy.deepcopy(e) for e in self._enemies_template]

        for actor in self.allies + self.enemies:
            actor.apply_equipment()
            actor.init_cooldowns()
            actor.threat = 0

        self.player = self.allies[0]
        self.enemy = self.enemies[0]
        self.turn = 0
        self._attacks_this_turn = {id(a): 0 for a in self.allies + self.enemies}
        self._temp_ac_bonus = {id(a): 0 for a in self.allies + self.enemies}
        self._disengaged = set()
        self.combat_log = []

    # ------------------------------------------------------------------
    # Вспомогательные методы отрядов, дистанции и MAP
    # ------------------------------------------------------------------

    def _is_ally(self, actor: Actor) -> bool:
        return any(a is actor for a in self.allies)

    def _get_same_side(self, actor: Actor) -> list[Actor]:
        return self.allies if self._is_ally(actor) else self.enemies

    def _get_opposing_side(self, actor: Actor) -> list[Actor]:
        return self.enemies if self._is_ally(actor) else self.allies

    @staticmethod
    def get_distance(actor_a: Actor, actor_b: Actor) -> int:
        """Возвращает тактическую дистанцию между двумя бойцами: abs(z1 - z2)."""
        return zone_distance(actor_a.zone, actor_b.zone)

    def is_in_range(self, actor: Actor, target: Actor, skill: Skill) -> bool:
        """Проверяет, попадает ли цель в диапазон min_range..max_range навыка."""
        if skill.target_scope == "self" or skill.target_self:
            return True
        dist = self.get_distance(actor, target)
        return skill.min_range.rank <= dist <= skill.max_range.rank

    def _get_attacks_this_turn(self, actor: Actor) -> int:
        return self._attacks_this_turn.get(id(actor), 0)

    def _set_attacks_this_turn(self, actor: Actor, value: int) -> None:
        self._attacks_this_turn[id(actor)] = value

    def get_effective_ac(self, actor: Actor) -> int:
        """Возвращает текущий AC бойца с учётом временного бонуса от реакций (например, Щит)."""
        return int(getattr(actor, "ac", 10)) + self._temp_ac_bonus.get(id(actor), 0)

    def get_map_penalty(self, actor: Actor, skill: Skill) -> int:
        """
        Вычисляет штраф множественной атаки (Multiple Attack Penalty, PF2e) для навыка.
        При enable_map=True и наличии тега 'attack':
          - 1-я атака в ходе:  0
          - 2-я атака в ходе: -5 (или -4 при наличии тега 'agile')
          - 3-я и далее:     -10 (или -8 при наличии тега 'agile')
        """
        if not getattr(self.config, "enable_map", False):
            return 0
        tags = getattr(skill, "tags", []) or []
        if "attack" not in tags:
            return 0
        attacks_done = self._get_attacks_this_turn(actor)
        if attacks_done <= 0:
            return 0
        is_agile = "agile" in tags
        if attacks_done == 1:
            return -4 if is_agile else -5
        return -8 if is_agile else -10

    # ------------------------------------------------------------------
    # Позиционирование и тактические маневры перемещения
    # ------------------------------------------------------------------

    def _get_move_cost(self, actor: Actor) -> tuple[str | None, int]:
        """Определяет ресурс, расходуемый на перемещение (1 action / 1 action_points / 1 stamina)."""
        keys = set(actor.resources.keys()) | set(actor.max_resources.keys())
        if "action_points" in keys:
            return "action_points", 1
        if "action" in keys:
            return "action", 1
        if "stamina" in keys:
            return "stamina", 1
        return None, 0

    def can_move(self, actor: Actor, direction: Literal["advance", "retreat"]) -> bool:
        """Проверяет, может ли боец сменить зону в заданном направлении."""
        if actor.hp <= 0:
            return False
        if any(e.effect_type == EffectType.STUN for e in actor.active_effects):
            return False
        if direction == "advance" and actor.zone == RangeZone.MELEE:
            return False
        if direction == "retreat" and actor.zone == RangeZone.RANGED:
            return False
        res_name, cost = self._get_move_cost(actor)
        if res_name is not None and cost > 0:
            if actor.resources.get(res_name, 0) < cost:
                return False
        return True

    def execute_move(
        self,
        actor: Actor,
        direction: Literal["advance", "retreat"],
        disengage: bool = False,
        verbose: bool = False,
    ) -> bool:
        """
        Сдвигает тактическую зону бойца на 1 шаг (RANGED <-> MID <-> MELEE)
        за 1 action / 1 action_points / 1 stamina.

        При отступлении ('retreat') из зоны MELEE без защитного отхода (disengage)
        проверяет реакции 'on_enemy_retreat' (Атака по возможности) у врагов в MELEE.
        """
        if not self.can_move(actor, direction):
            return False

        res_name, cost = self._get_move_cost(actor)
        cost_str = ""
        if res_name is not None and cost > 0:
            actor.resources[res_name] = max(0, actor.resources.get(res_name, 0) - cost)
            cost_str = f" (-{cost} {res_name})"

        old_zone = actor.zone

        # Проверка Атаки по возможности при выходе из MELEE без защитного отхода
        if (
            direction == "retreat"
            and old_zone == RangeZone.MELEE
            and not disengage
            and id(actor) not in self._disengaged
        ):
            self._trigger_retreat_reactions(actor, verbose=verbose)
            if actor.hp <= 0:
                self._log(
                    f"[MOVE] {actor.name} повержен атакой по возможности при попытке отступить.",
                    verbose,
                )
                return False

        if direction == "advance":
            new_zone = RangeZone.MID if old_zone == RangeZone.RANGED else RangeZone.MELEE
        else:
            new_zone = RangeZone.MID if old_zone == RangeZone.MELEE else RangeZone.RANGED

        actor.zone = new_zone
        dir_label = "сближается" if direction == "advance" else "отступает"
        self._log(
            f"[MOVE] {actor.name} {dir_label}: {old_zone.value} -> {new_zone.value}{cost_str}.",
            verbose,
        )
        return True

    # ------------------------------------------------------------------
    # Фаза начала хода (регенерация ресурсов и reaction, сброс MAP, DoT/STUN)
    # ------------------------------------------------------------------

    def start_turn_phase(self, actor: Actor) -> bool:
        """
        Фаза начала хода: сбрасывает счётчик атак MAP и временный бонус AC от реакций,
        восстанавливает ресурсы по actor.resource_regen (и reaction до 1),
        обрабатывает DoT и проверяет оглушение.
        """
        self._set_attacks_this_turn(actor, 0)
        self._temp_ac_bonus[id(actor)] = 0
        self._disengaged.discard(id(actor))

        for res_name, regen_val in actor.resource_regen.items():
            cur_val = actor.resources.get(res_name, 0)
            max_val = actor.max_resources.get(res_name, cur_val + regen_val)
            actor.resources[res_name] = min(max_val, max(0, cur_val + regen_val))

        # Ресурс реакции автоматически восстанавливается до 1 в начале хода владельца
        if (
            "reaction" in actor.resources
            or "reaction" in actor.max_resources
            or any(s.is_reaction for s in actor.skills)
        ):
            max_react = max(1, actor.max_resources.get("reaction", 1))
            actor.max_resources.setdefault("reaction", max_react)
            actor.resources["reaction"] = max_react

        if "mp" in actor.resources:
            actor.mp = actor.resources["mp"]

        is_stunned = False
        for effect in actor.active_effects:
            if effect.effect_type == EffectType.DOT:
                actor.hp = max(0, actor.hp - effect.value)
            elif effect.effect_type == EffectType.STUN:
                is_stunned = True

        return is_stunned

    # ------------------------------------------------------------------
    # Проверка доступности и маски действий
    # ------------------------------------------------------------------

    def _can_afford_skill(
        self,
        actor: Actor,
        skill: Skill,
        override_costs: dict[str, int] | None = None,
    ) -> bool:
        costs = override_costs if override_costs is not None else skill.resource_costs
        resources_ok = all(
            actor.resources.get(res_name, 0) >= cost_val
            for res_name, cost_val in costs.items()
        )
        if resources_ok and override_costs is None and skill.cost > 0 and "mp" not in costs:
            resources_ok = actor.resources.get("mp", actor.mp) >= skill.cost
        return resources_ok

    def _has_valid_target_in_range(
        self,
        actor: Actor,
        skill: Skill,
        explicit_target: Actor | None = None,
    ) -> bool:
        scope = skill.target_scope
        if scope == "self" or skill.target_self:
            return True

        if explicit_target is not None:
            return explicit_target.hp > 0 and self.is_in_range(actor, explicit_target, skill)

        if scope in ("single_enemy", "all_enemies"):
            candidates = [e for e in self._get_opposing_side(actor) if e.hp > 0]
        else:
            candidates = [a for a in self._get_same_side(actor) if a.hp > 0]

        return any(self.is_in_range(actor, cand, skill) for cand in candidates)

    def get_valid_actions(self, actor: Actor, target: Actor | None = None) -> list[bool]:
        """
        Возвращает булев список валидных действий для указанного актёра (формат 1v1):
          - [0 .. len(skills)-1]: боевые навыки (не реакции, КД == 0, ресурсы, дистанция, без STUN).
          - [len(skills) .. len(skills)+len(inventory)-1]: расходники (quantity > 0, ресурсы, дистанция).
          - последний элемент: пропуск / завершение хода (всегда True).
        """
        mask: list[bool] = []
        is_stunned = any(e.effect_type == EffectType.STUN for e in actor.active_effects)

        for i, skill in enumerate(actor.skills):
            if is_stunned or skill.is_reaction:
                mask.append(False)
                continue

            cooldown_ok = actor.cooldowns[i] == 0
            resources_ok = self._can_afford_skill(actor, skill)
            range_ok = self._has_valid_target_in_range(actor, skill, explicit_target=target)
            mask.append(cooldown_ok and resources_ok and range_ok)

        for item in actor.inventory:
            if is_stunned or item.quantity <= 0:
                mask.append(False)
                continue

            eff_costs = {**item.effect_skill.resource_costs, **item.resource_costs}
            resources_ok = self._can_afford_skill(actor, item.effect_skill, override_costs=eff_costs)
            range_ok = self._has_valid_target_in_range(actor, item.effect_skill, explicit_target=target)
            mask.append(resources_ok and range_ok)

        mask.append(True)
        return mask

    # ------------------------------------------------------------------
    # Реакции вне хода (on_enemy_spell, on_enemy_retreat, on_hit_taken)
    # ------------------------------------------------------------------

    def _find_reaction(
        self,
        candidates: list[Actor],
        trigger: Literal["on_enemy_spell", "on_enemy_retreat", "on_hit_taken"],
        subject: Actor,
        require_melee_reactor: bool = False,
    ) -> tuple[Actor, int, Skill] | None:
        for reactor in candidates:
            if reactor.hp <= 0:
                continue
            if require_melee_reactor and reactor.zone != RangeZone.MELEE:
                continue
            if any(e.effect_type == EffectType.STUN for e in reactor.active_effects):
                continue
            if reactor.resources.get("reaction", 0) < 1:
                continue

            for idx, skill in enumerate(reactor.skills):
                if not skill.is_reaction or skill.reaction_trigger != trigger:
                    continue
                if reactor.cooldowns[idx] > 0:
                    continue
                costs = {**skill.resource_costs, "reaction": max(1, skill.resource_costs.get("reaction", 1))}
                if not self._can_afford_skill(reactor, skill, override_costs=costs):
                    continue
                if trigger != "on_hit_taken" and not self.is_in_range(reactor, subject, skill):
                    continue
                return reactor, idx, skill
        return None

    def _spend_reaction(self, reactor: Actor, skill_idx: int, skill: Skill) -> str:
        costs = {**skill.resource_costs, "reaction": max(1, skill.resource_costs.get("reaction", 1))}
        cost_log = self._deduct_resources(reactor, skill, override_costs=costs)
        if skill.cooldown > 0:
            reactor.cooldowns[skill_idx] = skill.cooldown
        return cost_log

    def _trigger_spell_counter_reaction(
        self,
        caster: Actor,
        primary_target: Actor,
        spell_skill: Skill,
        verbose: bool,
    ) -> bool:
        """Проверяет срабатывание реакции on_enemy_spell (например, Контрзаклинание)."""
        opponents = self._get_opposing_side(caster)
        ordered = [primary_target] + [e for e in opponents if e is not primary_target] if primary_target in opponents else list(opponents)
        found = self._find_reaction(ordered, "on_enemy_spell", caster)
        if found is None:
            return False

        reactor, r_idx, r_skill = found
        cost_log = self._spend_reaction(reactor, r_idx, r_skill)
        self._log(
            f"[REACTION] {reactor.name} применяет '{r_skill.name}' -> "
            f"заклинание '{spell_skill.name}' ({caster.name}) ОТМЕНЕНО!{cost_log}",
            verbose,
        )
        return True

    def _trigger_retreat_reactions(self, retreating_actor: Actor, verbose: bool) -> int:
        """Проверяет и выполняет реакции on_enemy_retreat (Атака по возможности) в зоне MELEE."""
        opponents = self._get_opposing_side(retreating_actor)
        total_opp_dmg = 0

        for reactor in opponents:
            if retreating_actor.hp <= 0:
                break
            found = self._find_reaction([reactor], "on_enemy_retreat", retreating_actor, require_melee_reactor=True)
            if found is None:
                continue

            _, r_idx, r_skill = found
            cost_log = self._spend_reaction(reactor, r_idx, r_skill)

            atk_buff = sum(e.value for e in reactor.active_effects if e.effect_type == EffectType.BUFF_ATTACK)
            def_debuff = sum(e.value for e in retreating_actor.active_effects if e.effect_type == EffectType.DEBUFF_DEFENSE)
            eff_atk = reactor.attack + atk_buff
            eff_def = max(0, retreating_actor.defense - def_debuff)

            if not self.config.is_stochastic or self._get_resolution_type(r_skill) == "auto":
                hit, apply_eff, dmg = self._resolve_auto(
                    reactor, r_skill, atk_buff, eff_atk, eff_def, cost_log, verbose=False
                )
            else:
                hit, apply_eff, dmg = self._resolve_d20_over(
                    reactor,
                    retreating_actor,
                    r_skill,
                    atk_buff,
                    eff_atk,
                    eff_def,
                    cost_log,
                    verbose=verbose,
                    allow_hit_reaction=True,
                )

            dealt = 0
            if hit and dmg > 0:
                dealt = self._apply_damage_to_target(retreating_actor, r_skill, dmg, verbose=verbose)
                total_opp_dmg += dealt
                reactor.threat += int(round(dealt * r_skill.threat_modifier))

            if hit and apply_eff and r_skill.applied_effect is not None:
                self._apply_status_effect(reactor, retreating_actor, r_skill)

            self._log(
                f"[REACTION] {reactor.name} совершает '{r_skill.name}' по отступающему "
                f"{retreating_actor.name} -> {'ПОПАДАНИЕ' if hit else 'ПРОМАХ'} ({dealt} урона).{cost_log}",
                verbose,
            )

        return total_opp_dmg

    def _try_hit_taken_reaction(
        self,
        attacker: Actor,
        target: Actor,
        total_attack: int,
        base_ac: int,
        verbose: bool,
    ) -> tuple[bool, int]:
        """
        Проверяет реакцию on_hit_taken (например, заклинание Щит +5 AC до начала хода).
        Возвращает (атака_отражена, новый_AC).
        """
        found = self._find_reaction([target], "on_hit_taken", attacker)
        if found is None:
            return False, base_ac

        reactor, r_idx, r_skill = found
        ac_bonus = int(r_skill.resolution_params.get("ac_bonus", 5))
        cost_log = self._spend_reaction(reactor, r_idx, r_skill)
        self._temp_ac_bonus[id(target)] = self._temp_ac_bonus.get(id(target), 0) + ac_bonus

        if r_skill.applied_effect is not None:
            self._apply_status_effect(target, target, r_skill)

        new_ac = base_ac + ac_bonus
        blocked = total_attack < new_ac
        outcome = "АТАКА ОТРАЖЕНА!" if blocked else "защита повышена, но удар проходит."
        self._log(
            f"[REACTION] {target.name} применяет '{r_skill.name}' "
            f"(+{ac_bonus} AC -> AC {new_ac}) -> {outcome}{cost_log}",
            verbose,
        )
        return blocked, new_ac

    # ------------------------------------------------------------------
    # Преимущество / Помеха (d20 mode)
    # ------------------------------------------------------------------

    def determine_d20_mode(
        self,
        actor: Actor,
        target: Actor,
        skill: Skill,
        consume: bool = False,
    ) -> Literal["normal", "advantage", "disadvantage"]:
        """
        Определяет режим броска d20:
          - Преимущество: наличие ADVANTAGE_NEXT у атакующего (снимается после броска при consume=True).
          - Помеха: наличие DISADVANTAGE_NEXT у цели/атакующего или срабатывание ranged_in_melee_penalty
            (когда и кастер, и цель находятся в зоне MELEE).
          - Если присутствуют и преимущество, и помеха — они взаимно гасятся в 'normal'.
        """
        has_adv = any(e.effect_type == EffectType.ADVANTAGE_NEXT for e in actor.active_effects)
        has_dis_target = any(e.effect_type == EffectType.DISADVANTAGE_NEXT for e in target.active_effects)
        has_dis_actor = any(e.effect_type == EffectType.DISADVANTAGE_NEXT for e in actor.active_effects)
        ranged_melee = bool(
            skill.ranged_in_melee_penalty
            and actor.zone == RangeZone.MELEE
            and target.zone == RangeZone.MELEE
        )
        has_dis = has_dis_target or has_dis_actor or ranged_melee

        if consume:
            if has_adv:
                actor.active_effects = [
                    e for e in actor.active_effects if e.effect_type != EffectType.ADVANTAGE_NEXT
                ]
            if has_dis_actor:
                actor.active_effects = [
                    e for e in actor.active_effects if e.effect_type != EffectType.DISADVANTAGE_NEXT
                ]

        if has_adv and has_dis:
            return "normal"
        if has_adv:
            return "advantage"
        if has_dis:
            return "disadvantage"
        return "normal"

    # ------------------------------------------------------------------
    # Вспомогательные методы расчёта урона, лечения, эффектов и затрат ресурсов
    # ------------------------------------------------------------------

    def _deduct_resources(
        self,
        actor: Actor,
        skill: Skill,
        override_costs: dict[str, int] | None = None,
    ) -> str:
        """Списывает все ресурсы по resource_costs и возвращает строку для лога."""
        costs = override_costs if override_costs is not None else skill.resource_costs
        spent_parts: list[str] = []
        for res_name, cost_val in costs.items():
            if cost_val > 0:
                actor.resources[res_name] = max(0, actor.resources.get(res_name, 0) - cost_val)
                spent_parts.append(f"-{cost_val} {res_name}")

        if "mp" in actor.resources:
            actor.mp = actor.resources["mp"]
        elif override_costs is None and skill.cost > 0:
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
            "ac": int(self.get_effective_ac(actor)),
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
        """Вычисляет базовый урон (из damage_formula, параметров пула или плоского damage)."""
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
        map_penalty: int = 0,
        allow_hit_reaction: bool = True,
    ) -> tuple[bool, bool, int]:
        """Разрешение атаки броском d20 (с adv/disadv) + attack_bonus + map_penalty >= target.ac."""
        mode = self.determine_d20_mode(actor, target, skill, consume=True)
        d20, d20_str = roll_d20(mode, self.py_rng)
        atk_bonus = getattr(actor, "attack_bonus", 3)
        total_attack = d20 + atk_bonus + map_penalty
        target_ac = self.get_effective_ac(target)
        map_str = f" (MAP {map_penalty})" if map_penalty != 0 else ""

        if d20 == 1:
            self._log(
                f"[D20] {actor.name} применяет '{skill.name}' {d20_str}{map_str} -> "
                f"Натуральная 1! КРИТИЧЕСКИЙ ПРОМАХ!{cost_log}",
                verbose,
            )
            return False, False, 0

        if d20 == 20:
            dmg, breakdown = self._evaluate_damage_value(
                actor, skill, atk_buff, effective_attack, effective_defense
            )
            dmg *= 2
            extra = f" {breakdown}" if breakdown else ""
            self._log(
                f"[D20] {actor.name} применяет '{skill.name}' {d20_str}{map_str} -> "
                f"Натуральная 20! КРИТИЧЕСКОЕ ПОПАДАНИЕ! Урон удвоен ({dmg}){extra}{cost_log}",
                verbose,
            )
            return True, True, dmg

        if total_attack >= target_ac:
            if allow_hit_reaction:
                blocked, target_ac = self._try_hit_taken_reaction(
                    actor, target, total_attack, target_ac, verbose=verbose
                )
                if blocked:
                    return False, False, 0

            dmg, breakdown = self._evaluate_damage_value(
                actor, skill, atk_buff, effective_attack, effective_defense
            )
            extra = f" {breakdown}" if breakdown else ""
            self._log(
                f"[D20] {actor.name} применяет '{skill.name}' {d20_str}: "
                f"{d20} + {atk_bonus}{map_str} = {total_attack} vs AC {target_ac} -> "
                f"ПОПАДАНИЕ ({dmg} урона){extra}{cost_log}",
                verbose,
            )
            return True, True, dmg

        self._log(
            f"[D20] {actor.name} применяет '{skill.name}' {d20_str}: "
            f"{d20} + {atk_bonus}{map_str} = {total_attack} vs AC {target_ac} -> ПРОМАХ{cost_log}",
            verbose,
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
        d20, _ = roll_d20("normal", self.py_rng)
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
            self._log(
                f"[SAVE] {actor.name} применяет '{skill.name}'. "
                f"Спасбросок {target.name}: {d20} + {save_bonus} = {total_save} vs DC {dc} -> "
                f"{outcome}{extra}{cost_log}",
                verbose,
            )
            return True, False, final_dmg

        self._log(
            f"[SAVE] {actor.name} применяет '{skill.name}'. "
            f"Спасбросок {target.name}: {d20} + {save_bonus} = {total_save} vs DC {dc} -> "
            f"ПРОВАЛ (Полный урон: {dmg} и эффекты){extra}{cost_log}",
            verbose,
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
            self._log(
                f"[D100] {actor.name} применяет '{skill.name}': "
                f"{roll} vs <= {threshold} -> КРИТИЧЕСКИЙ ПРОВАЛ (>= 96)!{cost_log}",
                verbose,
            )
            return False, False, 0

        if roll <= crit_threshold and roll <= threshold:
            dmg, breakdown = self._evaluate_damage_value(
                actor, skill, atk_buff, effective_attack, effective_defense
            )
            dmg = math.ceil(dmg * 1.5) if dmg > 0 else 0
            extra = f" {breakdown}" if breakdown else ""
            self._log(
                f"[D100] {actor.name} применяет '{skill.name}': "
                f"{roll} <= {crit_threshold} (порог {threshold}) -> "
                f"КРИТИЧЕСКИЙ УСПЕХ (1.5x урон: {dmg}){extra}{cost_log}",
                verbose,
            )
            return True, True, dmg

        if roll <= threshold:
            dmg, breakdown = self._evaluate_damage_value(
                actor, skill, atk_buff, effective_attack, effective_defense
            )
            extra = f" {breakdown}" if breakdown else ""
            self._log(
                f"[D100] {actor.name} применяет '{skill.name}': "
                f"{roll} <= {threshold} -> УСПЕХ ({dmg} урона){extra}{cost_log}",
                verbose,
            )
            return True, True, dmg

        self._log(
            f"[D100] {actor.name} применяет '{skill.name}': "
            f"{roll} > {threshold} -> ПРОМАХ{cost_log}",
            verbose,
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
            self._log(
                f"[POOL] {actor.name} применяет '{skill.name}': "
                f"{pool_size}d{die_faces} >= {success_threshold} -> {dice_rolls} "
                f"(успехов: 0) -> ПРОВАЛ{cost_log}",
                verbose,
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
        extra = f" {breakdown}" if breakdown else ""
        self._log(
            f"[POOL] {actor.name} применяет '{skill.name}': "
            f"{pool_size}d{die_faces} >= {success_threshold} -> {dice_rolls} "
            f"(успехов: {successes}) -> УСПЕХ ({dmg} урона){extra}{cost_log}",
            verbose,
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
        extra = f" {breakdown}" if breakdown else ""
        self._log(
            f"[AUTO] {actor.name} применяет '{skill.name}' -> "
            f"Авто-применение ({dmg} урона){extra}{cost_log}",
            verbose,
        )
        return True, True, dmg

    def _apply_damage_to_target(
        self,
        target: Actor,
        skill: Skill,
        raw_damage: int,
        verbose: bool,
    ) -> int:
        """Применяет armor_soak (для физ. урона), щит и вычитает HP у цели."""
        dmg = raw_damage
        is_physical = skill.skill_type == SkillType.PHYSICAL or skill.skill_type == "Физ."
        soak = int(getattr(target, "armor_soak", 0))
        if is_physical and soak > 0:
            absorbed = min(dmg, soak)
            dmg = max(0, dmg - soak)
            if absorbed > 0:
                self._log(
                    f"  [SOAK] Броня {target.name} поглощает {absorbed} физ. урона (проходит {dmg}).",
                    verbose,
                )

        if dmg > 0 and target.shield > 0:
            if target.shield >= dmg:
                target.shield -= dmg
                dmg = 0
            else:
                dmg -= target.shield
                target.shield = 0

        if dmg > 0:
            target.hp = max(0, target.hp - dmg)

        return dmg

    def _apply_status_effect(self, actor: Actor, target: Actor, skill: Skill) -> None:
        """Накладывает статус-эффект навыка на цель или на себя, обновляя щит и угрозу."""
        if skill.applied_effect is None:
            return
        effect_target = actor if (skill.target_self or skill.target_scope == "self") else target
        existing = next(
            (e for e in effect_target.active_effects if e.name == skill.applied_effect.name),
            None,
        )
        if existing:
            existing.duration = max(existing.duration, skill.applied_effect.duration)
        else:
            effect_target.active_effects.append(copy.deepcopy(skill.applied_effect))

        if skill.applied_effect.effect_type == EffectType.SHIELD:
            effect_target.shield = skill.applied_effect.value
        elif skill.applied_effect.effect_type == EffectType.TAUNT:
            actor.threat += max(20, skill.applied_effect.value)

    # ------------------------------------------------------------------
    # Выполнение действия (с поддержкой AoE, лечения союзников, реакций и агро)
    # ------------------------------------------------------------------

    def _resolve_targets(self, actor: Actor, primary_target: Actor, skill: Skill) -> list[Actor]:
        scope = skill.target_scope
        if scope == "self" or skill.target_self:
            return [actor]
        if scope == "all_enemies":
            opponents = [e for e in self._get_opposing_side(actor) if e.hp > 0]
            in_rng = [e for e in opponents if self.is_in_range(actor, e, skill)]
            return in_rng if in_rng else opponents
        if scope == "all_allies":
            allies = [a for a in self._get_same_side(actor) if a.hp > 0]
            in_rng = [a for a in allies if self.is_in_range(actor, a, skill)]
            return in_rng if in_rng else allies
        if scope == "single_ally":
            if primary_target.hp > 0 and primary_target in self._get_same_side(actor):
                return [primary_target]
            return [actor]
        return [primary_target] if primary_target.hp > 0 else []

    def execute_action(
        self,
        actor: Actor,
        target: Actor,
        action_idx: int,
        verbose: bool = False,
    ) -> int:
        """
        Применяет боевой навык или расходный предмет по декларативной стратегии
        с учётом дистанции, adv/disadv, реакций вне хода, AoE, MAP, armor_soak,
        heal_formula, щитов, статус-эффектов и угрозы (threat).
        """
        num_skills = len(actor.skills)
        num_items = len(actor.inventory)

        if action_idx >= num_skills + num_items:
            self._log(f"[TURN] {actor.name} завершает / пропускает ход.", verbose)
            return 0

        used_item = None
        if action_idx < num_skills:
            skill = actor.skills[action_idx]
            cost_log = self._deduct_resources(actor, skill)
        else:
            used_item = actor.inventory[action_idx - num_skills]
            if used_item.quantity <= 0:
                self._log(f"[ITEM] У {actor.name} закончился расходник '{used_item.name}'.", verbose)
                return 0
            used_item.quantity -= 1
            skill = used_item.effect_skill
            eff_costs = {**skill.resource_costs, **used_item.resource_costs}
            cost_log = (
                f" [ITEM: {used_item.name}, ост. {used_item.quantity}/{used_item.max_quantity}]"
                + self._deduct_resources(actor, skill, override_costs=eff_costs)
            )

        if "disengage" in (skill.tags or []):
            self._disengaged.add(id(actor))

        # Проверка реакции 'on_enemy_spell' (например, Контрзаклинание)
        if not skill.is_reaction and "spell" in (skill.tags or []):
            if self._trigger_spell_counter_reaction(actor, target, skill, verbose=verbose):
                if used_item is None and skill.cooldown > 0:
                    actor.cooldowns[action_idx] = skill.cooldown
                return 0

        # Вычисление и инкремент Multiple Attack Penalty (MAP) для атак
        map_penalty = self.get_map_penalty(actor, skill)
        if getattr(self.config, "enable_map", False) and "attack" in (skill.tags or []):
            self._set_attacks_this_turn(actor, self._get_attacks_this_turn(actor) + 1)

        targets = self._resolve_targets(actor, target, skill)
        atk_buff = sum(e.value for e in actor.active_effects if e.effect_type == EffectType.BUFF_ATTACK)
        effective_attack = actor.attack + atk_buff

        total_damage_dealt = 0
        total_healed = 0
        is_friendly_scope = skill.target_scope in ("self", "single_ally", "all_allies") or skill.target_self

        for idx_t, t_actor in enumerate(targets):
            if t_actor.hp <= 0:
                continue
            cur_cost_log = cost_log if idx_t == 0 else ""
            def_debuff = sum(e.value for e in t_actor.active_effects if e.effect_type == EffectType.DEBUFF_DEFENSE)
            effective_defense = max(0, t_actor.defense - def_debuff)

            if not self.config.is_stochastic or is_friendly_scope:
                hit_success, apply_effects, rolled_damage = self._resolve_auto(
                    actor, skill, atk_buff, effective_attack, effective_defense, cur_cost_log, verbose
                )
            else:
                res_type = self._get_resolution_type(skill)
                if res_type == "d20_over":
                    hit_success, apply_effects, rolled_damage = self._resolve_d20_over(
                        actor,
                        t_actor,
                        skill,
                        atk_buff,
                        effective_attack,
                        effective_defense,
                        cur_cost_log,
                        verbose,
                        map_penalty=map_penalty,
                    )
                elif res_type == "saving_throw":
                    hit_success, apply_effects, rolled_damage = self._resolve_saving_throw(
                        actor, t_actor, skill, atk_buff, effective_attack, effective_defense, cur_cost_log, verbose
                    )
                elif res_type == "d100_under":
                    hit_success, apply_effects, rolled_damage = self._resolve_d100_under(
                        actor, skill, atk_buff, effective_attack, effective_defense, cur_cost_log, verbose
                    )
                elif res_type == "dice_pool":
                    hit_success, apply_effects, rolled_damage = self._resolve_dice_pool(
                        actor, skill, atk_buff, effective_attack, effective_defense, cur_cost_log, verbose
                    )
                else:
                    hit_success, apply_effects, rolled_damage = self._resolve_auto(
                        actor, skill, atk_buff, effective_attack, effective_defense, cur_cost_log, verbose
                    )

            # Урон по врагу (союзников не раним лечащими/баффающими навыками)
            if hit_success and rolled_damage > 0 and not is_friendly_scope:
                dealt = self._apply_damage_to_target(t_actor, skill, rolled_damage, verbose=verbose)
                total_damage_dealt += dealt

            # Лечение HP по формуле heal_formula (на себя или союзников)
            heal_formula = getattr(skill, "heal_formula", None)
            if hit_success and heal_formula:
                heal_target = t_actor if skill.target_scope in ("single_ally", "all_allies") else actor
                ctx = self._build_formula_context(actor, effective_attack)
                if self.config.is_stochastic:
                    heal_val, heal_breakdown = roll_formula(heal_formula, ctx, self.py_rng)
                else:
                    heal_val = max(1, int(round(estimate_formula_expected_value(heal_formula, ctx))))
                    heal_breakdown = f"[{heal_formula} ~ {heal_val}]"
                heal_val = max(0, heal_val)
                old_hp = heal_target.hp
                heal_target.hp = min(heal_target.max_hp, heal_target.hp + heal_val)
                healed = heal_target.hp - old_hp
                total_healed += healed
                self._log(
                    f"  [HEAL] {actor.name} восстанавливает {heal_target.name} {healed} HP "
                    f"{heal_breakdown} (HP: {heal_target.hp}/{heal_target.max_hp}).",
                    verbose,
                )

            # Наложение статус-эффекта
            if hit_success and apply_effects and skill.applied_effect is not None:
                self._apply_status_effect(actor, t_actor, skill)

        # Обновление угрозы (агро)
        threat_delta = int(round((total_damage_dealt + total_healed) * getattr(skill, "threat_modifier", 1.0)))
        if threat_delta > 0:
            actor.threat += threat_delta

        if used_item is None and skill.cooldown > 0:
            actor.cooldowns[action_idx] = skill.cooldown

        return total_damage_dealt

    # ------------------------------------------------------------------
    # Агро-ориентированный выбор цели для ИИ-ботов (random / greedy)
    # ------------------------------------------------------------------

    def select_bot_target(
        self,
        actor: Actor,
        skill: Skill,
        candidates: list[Actor],
        mode: str = "greedy",
    ) -> Actor | None:
        """
        Выбирает цель для ИИ-бота с учётом дистанции, угрозы (threat),
        эффекта TAUNT, роли (tank) и оставшегося HP.
        """
        valid = [c for c in candidates if c.hp > 0 and self.is_in_range(actor, c, skill)]
        if not valid:
            return None

        if skill.target_scope in ("single_ally", "all_allies"):
            # Целитель лечит наиболее раненого союзника
            return min(valid, key=lambda a: a.hp / max(1, a.max_hp))

        if mode == "random":
            weights: list[float] = []
            for c in valid:
                has_taunt = any(e.effect_type == EffectType.TAUNT for e in c.active_effects)
                dist_bonus = max(0.5, 3.0 - self.get_distance(actor, c))
                w = (1.0 + c.threat * 0.5 + (50.0 if has_taunt else 0.0)) * dist_bonus
                weights.append(w)
            return self.py_rng.choices(valid, weights=weights, k=1)[0]

        def _aggro_score(cand: Actor) -> float:
            has_taunt = any(e.effect_type == EffectType.TAUNT for e in cand.active_effects)
            hp_missing_pct = 1.0 - (cand.hp / max(1, cand.max_hp))
            dist_pen = self.get_distance(actor, cand) * 2.0
            role_bonus = 3.0 if cand.role == "tank" else 0.0
            return (
                (1000.0 if has_taunt else 0.0)
                + cand.threat * 2.0
                + role_bonus
                + hp_missing_pct * 10.0
                - dist_pen
            )

        return max(valid, key=_aggro_score)

    # ------------------------------------------------------------------
    # Обновление кулдаунов, регенерация маны и конец хода
    # ------------------------------------------------------------------

    def tick_cooldowns(self, actor: Actor) -> None:
        """Уменьшает все активные кулдауны актёра на 1."""
        for i in range(len(actor.cooldowns)):
            if actor.cooldowns[i] > 0:
                actor.cooldowns[i] -= 1

    def regen_mp(self, actor: Actor) -> None:
        """Восстанавливает ману для обратной совместимости со старыми пресетами."""
        if "mp" in actor.resource_regen:
            return
        if "mp" in actor.resources:
            max_mp = actor.max_resources.get("mp", actor.max_mp)
            actor.resources["mp"] = min(max_mp, actor.resources["mp"] + self.config.mp_regen)
            actor.mp = actor.resources["mp"]
        elif actor.max_mp > 0:
            actor.mp = min(actor.max_mp, actor.mp + self.config.mp_regen)

    def end_turn_phase(self, actor: Actor) -> None:
        """Фаза конца хода: декремент длительностей эффектов, удаление истёкших, сброс щита."""
        active = []
        for effect in actor.active_effects:
            effect.duration -= 1
            if effect.duration > 0:
                active.append(effect)
            else:
                if effect.effect_type == EffectType.SHIELD:
                    actor.shield = 0
        actor.active_effects = active

    # ------------------------------------------------------------------
    # Проверка завершения боя (поддерживает 1v1 и N×M)
    # ------------------------------------------------------------------

    def is_battle_over(self) -> bool:
        """Проверяет, завершился ли бой (уничтожен один из отрядов или достигнут max_turns)."""
        allies_alive = any(a.hp > 0 for a in self.allies)
        enemies_alive = any(e.hp > 0 for e in self.enemies)
        if not allies_alive or not enemies_alive:
            return True
        if self.turn >= self.config.max_turns:
            return True
        return False

    def get_winner(self) -> Optional[str]:
        """Определяет победителя: 'player' (отряд игрока), 'enemy' (отряд врагов) или None."""
        allies_alive = any(a.hp > 0 for a in self.allies)
        enemies_alive = any(e.hp > 0 for e in self.enemies)
        if not enemies_alive and allies_alive:
            return "player"
        if not allies_alive:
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

    def get_actor_features(self, actor: Actor) -> list[float]:
        """Возвращает 9 нормализованных тактических признаков бойца для отрядного наблюдения."""
        hp_norm = min(1.0, max(0.0, actor.hp / max(1, actor.max_hp)))
        shield_norm = min(1.0, max(0.0, actor.shield / max(1, actor.max_hp)))
        zone_norm = actor.zone.rank / 2.0  # MELEE=0.0, MID=0.5, RANGED=1.0
        ac_norm = min(1.0, max(0.0, self.get_effective_ac(actor) / 30.0))
        stunned = 1.0 if any(e.effect_type == EffectType.STUN for e in actor.active_effects) else 0.0
        dot_turns = 0.0
        for e in actor.active_effects:
            if e.effect_type == EffectType.DOT:
                dot_turns = min(e.duration / 10.0, 1.0)
                break
        has_adv = 1.0 if any(e.effect_type == EffectType.ADVANTAGE_NEXT for e in actor.active_effects) else 0.0
        has_dis = 1.0 if any(e.effect_type == EffectType.DISADVANTAGE_NEXT for e in actor.active_effects) else 0.0
        taunt_or_threat = (
            1.0
            if any(e.effect_type == EffectType.TAUNT for e in actor.active_effects)
            else min(1.0, actor.threat / 100.0)
        )
        return [
            hp_norm,
            shield_norm,
            zone_norm,
            ac_norm,
            stunned,
            dot_turns,
            has_adv,
            has_dis,
            taunt_or_threat,
        ]

    def get_state(self) -> dict:
        """
        Возвращает словарь с текущим состоянием боя для формирования
        вектора наблюдений в среде Gymnasium (1v1 и N×M).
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

        p_stunned = 1.0 if any(e.effect_type == EffectType.STUN for e in self.player.active_effects) else 0.0
        p_shield = min(self.player.shield / max(1, self.player.max_hp), 1.0)
        p_dot_turns = 0.0
        for e in self.player.active_effects:
            if e.effect_type == EffectType.DOT:
                p_dot_turns = min(e.duration / 10.0, 1.0)
                break

        e_stunned = 1.0 if any(e.effect_type == EffectType.STUN for e in self.enemy.active_effects) else 0.0
        e_shield = min(self.enemy.shield / max(1, self.enemy.max_hp), 1.0)
        e_dot_turns = 0.0
        for e in self.enemy.active_effects:
            if e.effect_type == EffectType.DOT:
                e_dot_turns = min(e.duration / 10.0, 1.0)
                break

        p_ac = min(self.get_effective_ac(self.player) / 30.0, 1.0)
        p_save = min(max(getattr(self.player, "save_bonus", 2) + 10, 0) / 30.0, 1.0)
        e_ac = min(self.get_effective_ac(self.enemy) / 30.0, 1.0)
        e_save = min(max(getattr(self.enemy, "save_bonus", 2) + 10, 0) / 30.0, 1.0)

        player_inv = [
            min(1.0, max(0.0, item.quantity / max(1, item.max_quantity)))
            for item in self.player.inventory
        ]
        enemy_inv = [
            min(1.0, max(0.0, item.quantity / max(1, item.max_quantity)))
            for item in self.enemy.inventory
        ]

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
            "player_inventory": player_inv,
            "enemy_inventory": enemy_inv,
            "player_stunned": p_stunned,
            "player_shield": p_shield,
            "player_dot_turns": p_dot_turns,
            "enemy_stunned": e_stunned,
            "enemy_shield": e_shield,
            "enemy_dot_turns": e_dot_turns,
            "allies_features": [self.get_actor_features(a) for a in self.allies],
            "enemies_features": [self.get_actor_features(e) for e in self.enemies],
        }
