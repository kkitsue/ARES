"""
combat_env.py — Универсальная среда Gymnasium с поддержкой Action Masking для ARES.

Поддерживает два полностью совместимых режима:
  1. Режим 1v1 (len(allies) == 1 and len(enemies) == 1):
     - Пространство действий Discrete(len(skills) + len(inventory) + 1) без изменений.
     - Совместим со всеми существующими пресетами, турниром K-политик и тестами.
  2. Командный режим N×M (len(allies) > 1 or len(enemies) > 1):
     - Включает 2 системных действия перемещения (Advance, Retreat) в пул действий.
     - Пространство действий Discrete(total_action_slots * max_targets + 1),
       кодирующее пару [Action_Slot x Target_Slot] + End Turn.
     - Маскирование с учётом target_scope, дистанции min_range..max_range, живых целей и ресурсов.
     - Вектор наблюдений содержит HP, щиты, зоны (0.0/0.5/1.0) и статусы всех бойцов N + M.
"""

from __future__ import annotations

import random
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ares.dice_engine import estimate_formula_expected_value
from ares.models import (
    Actor,
    CombatConfig,
    ConsumableItem,
    EffectType,
    Skill,
    default_config,
    default_enemy,
    default_player,
)
from ares.simulator import CombatSimulator


class CombatEnv(gym.Env):
    """
    Gymnasium-среда для пошагового RPG-боя 1v1 и N×M.

    Поддерживает однодейственную (D&D, d100) и многодейственную (Pathfinder 3-AP)
    экономику, пассивную экипировку, боевые расходники, зоны дистанции и реакции вне хода.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        player: Actor | None = None,
        enemy: Actor | None = None,
        config: CombatConfig | None = None,
        render_mode: str | None = None,
        enemy_type: str = "random",
        enemy_model: Any | None = None,
        enemies_pool: list[Actor] | None = None,
        resource_keys: list[str] | None = None,
        allies: list[Actor] | None = None,
        enemies: list[Actor] | None = None,
    ) -> None:
        """
        Инициализация среды.

        Args:
            player: Шаблон актёра-игрока (для 1v1).
            enemy: Шаблон актёра-врага (для 1v1).
            config: Конфигурация боя.
            render_mode: Режим отрисовки.
            enemy_type: Тип поведения врага ("random", "greedy", "mirror", "policy").
            enemy_model: Обученная модель для режимов "mirror" и "policy".
            enemies_pool: Пул врагов для случайной выборки при сбросе эпизода (1v1).
            resource_keys: Опциональный глобальный список ключей ресурсов.
            allies: Отряд игрока (для командного режима N×M).
            enemies: Отряд противников (для командного режима N×M).
        """
        super().__init__()

        self.render_mode = render_mode
        self.enemy_type = enemy_type
        self.enemy_model = enemy_model
        self._config = config or default_config()

        raw_allies = list(allies) if allies else [player or default_player()]
        raw_enemies = list(enemies) if enemies else [enemy or default_enemy()]

        self._allies_template: list[Actor] = []
        for a in raw_allies:
            a_copy = a.model_copy(deep=True)
            a_copy.apply_equipment()
            self._allies_template.append(a_copy)

        self._enemies_template: list[Actor] = []
        for e in raw_enemies:
            e_copy = e.model_copy(deep=True)
            e_copy.apply_equipment()
            self._enemies_template.append(e_copy)

        self._player_template = self._allies_template[0]
        self._enemy_template = self._enemies_template[0]
        self.is_party_mode: bool = len(self._allies_template) > 1 or len(self._enemies_template) > 1

        raw_pool = enemies_pool if enemies_pool else [self._enemy_template]
        self.enemies_pool: list[Actor] = []
        for pool_actor in raw_pool:
            actor_copy = pool_actor.model_copy(deep=True)
            actor_copy.apply_equipment()
            self.enemies_pool.append(actor_copy)

        self.sim = CombatSimulator(
            config=self._config,
            allies=self._allies_template,
            enemies=self._enemies_template,
        )

        self.actions_taken_this_turn: int = 0
        self.active_ally_idx: int = 0

        # Динамический сбор всех уникальных ключей ресурсов
        discovered_keys = set(self._discover_resource_keys())
        if resource_keys:
            discovered_keys.update(resource_keys)
        self.resource_keys = sorted(discovered_keys)

        if not self.is_party_mode:
            # --- 1v1 режим (100% обратная совместимость) ---
            self.num_skills = len(self._player_template.skills)
            self.num_items = len(self._player_template.inventory)
            self.skip_action_idx = self.num_skills + self.num_items
            self.obs_size = 6 + 2 * len(self.resource_keys) + self.num_skills + self.num_items + 6 + 1
            self.action_space = spaces.Discrete(self.num_skills + self.num_items + 1)
        else:
            # --- Командный режим N×M ---
            self.n_allies = len(self._allies_template)
            self.n_enemies = len(self._enemies_template)
            self.max_ally_skills = max(len(a.skills) for a in self._allies_template)
            self.max_ally_items = max(len(a.inventory) for a in self._allies_template)
            self.num_skills = self.max_ally_skills
            self.num_items = self.max_ally_items

            # 2 системных слота перемещения: Advance и Retreat
            self.move_advance_slot = self.max_ally_skills + self.max_ally_items
            self.move_retreat_slot = self.move_advance_slot + 1
            self.total_action_slots = self.max_ally_skills + self.max_ally_items + 2
            self.max_targets = max(self.n_allies, self.n_enemies)
            self.skip_action_idx = self.total_action_slots * self.max_targets

            # Размер вектора наблюдений N×M:
            #   n_allies (one-hot активного союзника)
            # + R (ресурсы активного союзника)
            # + max_ally_skills (КД) + max_ally_items (заряды расходников)
            # + 9 * (n_allies + n_enemies) (HP, щит, зона 0/0.5/1, AC, статусы всех бойцов)
            # + 1 (прогресс действий за ход)
            self.obs_size = (
                self.n_allies
                + len(self.resource_keys)
                + self.max_ally_skills
                + self.max_ally_items
                + 9 * (self.n_allies + self.n_enemies)
                + 1
            )
            self.action_space = spaces.Discrete(self.skip_action_idx + 1)

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.obs_size,),
            dtype=np.float32,
        )

    def _discover_resource_keys(self) -> list[str]:
        """Собирает детерминированный отсортированный список всех типов ресурсов в пресете."""
        keys: set[str] = set()
        actors_to_scan = (
            [*self._allies_template, *self._enemies_template]
            if self.is_party_mode
            else [*self._allies_template, *self._enemies_template, *self.enemies_pool]
        )
        for actor in actors_to_scan:
            keys.update(actor.resources.keys())
            keys.update(actor.max_resources.keys())
            for skill in actor.skills:
                keys.update(skill.resource_costs.keys())
            for item in actor.inventory:
                keys.update(item.resource_costs.keys())
                keys.update(item.effect_skill.resource_costs.keys())
        if not keys:
            keys.add("mp")
        return sorted(keys)

    # ------------------------------------------------------------------
    # Формирование вектора наблюдений
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        """Формирует нормализованный вектор наблюдений из текущего состояния боя."""
        if self.is_party_mode:
            return self._get_party_obs()

        state = self.sim.get_state()
        p_res = state["player_resources"]
        e_res = state["enemy_resources"]
        max_actions = max(1, getattr(self._config, "max_actions_per_turn", 1))
        turn_progress = min(1.0, self.actions_taken_this_turn / max_actions)

        player_cds = list(state["player_cooldowns"][: self.num_skills])
        while len(player_cds) < self.num_skills:
            player_cds.append(0.0)

        player_inv = list(state.get("player_inventory", [])[: self.num_items])
        while len(player_inv) < self.num_items:
            player_inv.append(0.0)

        obs = [
            state["player_hp"],
            state["player_ac"],
            state["player_save_bonus"],
        ]
        obs.extend(p_res.get(k, 0.0) for k in self.resource_keys)
        obs.extend([
            state["enemy_hp"],
            state["enemy_ac"],
            state["enemy_save_bonus"],
        ])
        obs.extend(e_res.get(k, 0.0) for k in self.resource_keys)
        obs.extend(player_cds)
        obs.extend(player_inv)
        obs.extend([
            state["player_stunned"],
            state["player_shield"],
            state["player_dot_turns"],
            state["enemy_stunned"],
            state["enemy_shield"],
            state["enemy_dot_turns"],
            turn_progress,
        ])
        return np.clip(np.array(obs, dtype=np.float32), 0.0, 1.0)

    def _get_party_obs(self) -> np.ndarray:
        """Формирует нормализованный вектор наблюдений для командного режима N×M."""
        active_idx = min(max(0, self.active_ally_idx), self.n_allies - 1)
        active = self.sim.allies[active_idx]
        max_actions = max(1, getattr(self._config, "max_actions_per_turn", 1))
        turn_progress = min(1.0, self.actions_taken_this_turn / max_actions)

        # One-hot активного союзника
        obs: list[float] = [1.0 if i == active_idx else 0.0 for i in range(self.n_allies)]

        # Нормализованные ресурсы активного союзника
        active_res = self.sim._normalize_resources(active)
        obs.extend(active_res.get(k, 0.0) for k in self.resource_keys)

        # Кулдауны навыков активного союзника
        cds: list[float] = []
        for i, skill in enumerate(active.skills[: self.max_ally_skills]):
            max_cd = max(1, skill.cooldown)
            cds.append(active.cooldowns[i] / max_cd if skill.cooldown > 0 else 0.0)
        while len(cds) < self.max_ally_skills:
            cds.append(0.0)
        obs.extend(cds)

        # Нормализованные заряды расходников активного союзника
        inv: list[float] = [
            min(1.0, max(0.0, it.quantity / max(1, it.max_quantity)))
            for it in active.inventory[: self.max_ally_items]
        ]
        while len(inv) < self.max_ally_items:
            inv.append(0.0)
        obs.extend(inv)

        # Признаки всех союзников и всех врагов (HP, щит, зона 0.0/0.5/1.0, AC, статусы)
        for ally in self.sim.allies:
            obs.extend(self.sim.get_actor_features(ally))
        for foe in self.sim.enemies:
            obs.extend(self.sim.get_actor_features(foe))

        obs.append(turn_progress)
        return np.clip(np.array(obs, dtype=np.float32), 0.0, 1.0)

    def _get_enemy_obs(self, enemy_actions_taken: int = 0) -> np.ndarray:
        """Формирует нормализованный вектор наблюдений от лица врага (для Mirror режима 1v1)."""
        state = self.sim.get_state()
        p_res = state["player_resources"]
        e_res = state["enemy_resources"]
        max_actions = max(1, getattr(self._config, "max_actions_per_turn", 1))
        turn_progress = min(1.0, enemy_actions_taken / max_actions)

        enemy_cds = list(state["enemy_cooldowns"][: self.num_skills])
        while len(enemy_cds) < self.num_skills:
            enemy_cds.append(0.0)

        enemy_inv = list(state.get("enemy_inventory", [])[: self.num_items])
        while len(enemy_inv) < self.num_items:
            enemy_inv.append(0.0)

        obs = [
            state["enemy_hp"],
            state["enemy_ac"],
            state["enemy_save_bonus"],
        ]
        obs.extend(e_res.get(k, 0.0) for k in self.resource_keys)
        obs.extend([
            state["player_hp"],
            state["player_ac"],
            state["player_save_bonus"],
        ])
        obs.extend(p_res.get(k, 0.0) for k in self.resource_keys)
        obs.extend(enemy_cds)
        obs.extend(enemy_inv)
        obs.extend([
            state["enemy_stunned"],
            state["enemy_shield"],
            state["enemy_dot_turns"],
            state["player_stunned"],
            state["player_shield"],
            state["player_dot_turns"],
            turn_progress,
        ])
        return np.clip(np.array(obs, dtype=np.float32), 0.0, 1.0)

    def _get_enemy_obs_native(self, enemy_actions_taken: int = 0) -> np.ndarray:
        """
        Формирует нативный вектор наблюдений от лица врага с его собственным числом
        навыков и расходников (для режима policy: инференс отдельной модели оппонента).
        """
        state = self.sim.get_state()
        p_res = state["player_resources"]
        e_res = state["enemy_resources"]
        max_actions = max(1, getattr(self._config, "max_actions_per_turn", 1))
        turn_progress = min(1.0, enemy_actions_taken / max_actions)

        enemy_cds = list(state["enemy_cooldowns"])
        enemy_inv = list(state.get("enemy_inventory", []))

        obs = [
            state["enemy_hp"],
            state["enemy_ac"],
            state["enemy_save_bonus"],
        ]
        obs.extend(e_res.get(k, 0.0) for k in self.resource_keys)
        obs.extend([
            state["player_hp"],
            state["player_ac"],
            state["player_save_bonus"],
        ])
        obs.extend(p_res.get(k, 0.0) for k in self.resource_keys)
        obs.extend(enemy_cds)
        obs.extend(enemy_inv)
        obs.extend([
            state["enemy_stunned"],
            state["enemy_shield"],
            state["enemy_dot_turns"],
            state["player_stunned"],
            state["player_shield"],
            state["player_dot_turns"],
            turn_progress,
        ])
        return np.clip(np.array(obs, dtype=np.float32), 0.0, 1.0)

    # ------------------------------------------------------------------
    # Маска действий для MaskablePPO (1v1 и N×M)
    # ------------------------------------------------------------------

    def _fill_target_mask_for_skill(
        self,
        mask: list[bool],
        actor: Actor,
        skill: Skill,
        action_slot: int,
    ) -> None:
        """Заполняет допустимые пары (action_slot, target_slot) с учётом target_scope и дистанции."""
        base = action_slot * self.max_targets
        scope = skill.target_scope

        if scope == "self" or skill.target_self:
            mask[base] = True
            return

        if scope == "all_enemies":
            if any(e.hp > 0 and self.sim.is_in_range(actor, e, skill) for e in self.sim.enemies):
                mask[base] = True
            return

        if scope == "all_allies":
            if any(a.hp > 0 and self.sim.is_in_range(actor, a, skill) for a in self.sim.allies):
                mask[base] = True
            return

        if scope == "single_enemy":
            for t_idx, foe in enumerate(self.sim.enemies):
                if foe.hp > 0 and self.sim.is_in_range(actor, foe, skill):
                    mask[base + t_idx] = True
            return

        if scope == "single_ally":
            for t_idx, ally in enumerate(self.sim.allies):
                if ally.hp > 0 and self.sim.is_in_range(actor, ally, skill):
                    mask[base + t_idx] = True

    def action_masks(self) -> np.ndarray:
        """Возвращает булев массив допустимых действий для активного бойца."""
        if not self.is_party_mode:
            mask = self.sim.get_valid_actions(self.sim.player)
            return np.array(mask, dtype=bool)

        mask = [False] * (self.skip_action_idx + 1)
        mask[self.skip_action_idx] = True  # End Turn всегда доступен

        if self.active_ally_idx >= len(self.sim.allies):
            return np.array(mask, dtype=bool)

        actor = self.sim.allies[self.active_ally_idx]
        if actor.hp <= 0 or any(e.effect_type == EffectType.STUN for e in actor.active_effects):
            return np.array(mask, dtype=bool)

        # 1. Навыки активного бойца
        for s_idx, skill in enumerate(actor.skills):
            if skill.is_reaction:
                continue
            if actor.cooldowns[s_idx] > 0:
                continue
            if not self.sim._can_afford_skill(actor, skill):
                continue
            self._fill_target_mask_for_skill(mask, actor, skill, s_idx)

        # 2. Боевые расходники активного бойца
        for i_idx, item in enumerate(actor.inventory):
            if item.quantity <= 0:
                continue
            eff_costs = {**item.effect_skill.resource_costs, **item.resource_costs}
            if not self.sim._can_afford_skill(actor, item.effect_skill, override_costs=eff_costs):
                continue
            self._fill_target_mask_for_skill(mask, actor, item.effect_skill, self.max_ally_skills + i_idx)

        # 3. Системные действия перемещения (только target_slot == 0)
        if self.sim.can_move(actor, "advance"):
            mask[self.move_advance_slot * self.max_targets] = True
        if self.sim.can_move(actor, "retreat"):
            mask[self.move_retreat_slot * self.max_targets] = True

        return np.array(mask, dtype=bool)

    # ------------------------------------------------------------------
    # Оценка урона навыков и ход противника (1v1 и N×M)
    # ------------------------------------------------------------------

    def _estimate_skill_damage(self, actor: Actor, skill: Skill, allies_party: list[Actor] | None = None) -> float:
        """Возвращает ожидаемую ценность навыка (урон / AoE / лечение) для Greedy-бота."""
        val = 0.0
        if skill.damage_formula:
            ctx = self.sim._build_formula_context(actor, actor.attack)
            est = estimate_formula_expected_value(skill.damage_formula, ctx)
            if est > 0:
                val = est
        elif skill.damage > 0:
            val = float(skill.damage)
        elif getattr(skill, "resolution_type", None) == "dice_pool":
            params = skill.resolution_params or {}
            pool_size = int(params.get("pool_size", 5))
            die_faces = int(params.get("die_faces", 10))
            thresh = int(params.get("success_threshold", 8))
            prob = max(0.0, (die_faces - thresh + 1) / max(1, die_faces))
            val = pool_size * prob * float(params.get("damage_per_success", 5))

        if val > 0 and skill.target_scope == "all_enemies":
            opponents = self.sim._get_opposing_side(actor)
            alive_in_rng = sum(1 for o in opponents if o.hp > 0 and self.sim.is_in_range(actor, o, skill))
            val *= max(1, alive_in_rng)

        if val > 0:
            return val

        if getattr(skill, "heal_formula", None):
            targets_to_check = allies_party if (allies_party and skill.target_scope in ("single_ally", "all_allies")) else [actor]
            needs_heal = any(0 < t.hp < t.max_hp * 0.65 for t in targets_to_check)
            if needs_heal:
                ctx = self.sim._build_formula_context(actor, actor.attack)
                return estimate_formula_expected_value(skill.heal_formula, ctx) * 1.4

        return 0.0

    def _estimate_consumable_value(self, actor: Actor, item: ConsumableItem) -> float:
        """Оценивает приоритет применения расходника для Greedy-бота."""
        skill = item.effect_skill
        base_val = self._estimate_skill_damage(actor, skill, allies_party=self.sim._get_same_side(actor))
        if base_val > 0:
            return base_val
        if skill.applied_effect is not None:
            return 6.0
        return 0.0

    def _select_enemy_action(self, enemy_mask: list[bool], step_idx: int) -> int:
        """Выбирает индекс действия для противника в режиме 1v1."""
        enemy_num_skills = len(self.sim.enemy.skills)
        enemy_num_items = len(self.sim.enemy.inventory)
        enemy_skip_idx = enemy_num_skills + enemy_num_items
        valid_indices = [i for i, v in enumerate(enemy_mask) if v]

        if self.enemy_type == "greedy":
            best_action = enemy_skip_idx
            best_score = -1.0
            for i, is_valid in enumerate(enemy_mask):
                if not is_valid or i >= enemy_skip_idx:
                    continue
                if i < enemy_num_skills:
                    score = self._estimate_skill_damage(self.sim.enemy, self.sim.enemy.skills[i])
                else:
                    score = self._estimate_consumable_value(
                        self.sim.enemy, self.sim.enemy.inventory[i - enemy_num_skills]
                    )
                if score > best_score:
                    best_score = score
                    best_action = i
            return best_action

        if self.enemy_type == "policy" and self.enemy_model is not None:
            enemy_obs = self._get_enemy_obs_native(enemy_actions_taken=step_idx)
            enemy_action, _ = self.enemy_model.predict(
                enemy_obs,
                deterministic=True,
                action_masks=np.array(enemy_mask, dtype=bool),
            )
            chosen = int(enemy_action)
            return chosen if 0 <= chosen <= enemy_skip_idx else enemy_skip_idx

        if self.enemy_type == "mirror" and self.enemy_model is not None:
            enemy_obs = self._get_enemy_obs(enemy_actions_taken=step_idx)
            enemy_skill_flags = enemy_mask[:enemy_num_skills]
            enemy_item_flags = enemy_mask[enemy_num_skills:enemy_skip_idx]

            mirror_skills = list(enemy_skill_flags[: self.num_skills])
            while len(mirror_skills) < self.num_skills:
                mirror_skills.append(False)

            mirror_items = list(enemy_item_flags[: self.num_items])
            while len(mirror_items) < self.num_items:
                mirror_items.append(False)

            mirror_mask = mirror_skills + mirror_items + [True]
            enemy_action, _ = self.enemy_model.predict(
                enemy_obs,
                deterministic=True,
                action_masks=np.array(mirror_mask, dtype=bool),
            )
            chosen = int(enemy_action)
            if chosen < self.num_skills:
                return chosen if chosen < enemy_num_skills else enemy_skip_idx
            if chosen < self.skip_action_idx:
                item_offset = chosen - self.num_skills
                return (enemy_num_skills + item_offset) if item_offset < enemy_num_items else enemy_skip_idx
            return enemy_skip_idx

        return int(self.np_random.choice(valid_indices))

    def _enemy_turn(self) -> tuple[float, int, bool]:
        """Ход одиночного противника в режиме 1v1."""
        is_stunned = self.sim.start_turn_phase(self.sim.enemy)
        enemy_num_skills = len(self.sim.enemy.skills)
        enemy_num_items = len(self.sim.enemy.inventory)
        enemy_skip_idx = enemy_num_skills + enemy_num_items

        if self.sim.enemy.hp <= 0 or is_stunned:
            return 0, enemy_skip_idx, is_stunned

        max_actions = max(1, getattr(self._config, "max_actions_per_turn", 1))
        total_damage = 0
        last_action = enemy_skip_idx

        for step_idx in range(max_actions):
            enemy_mask = self.sim.get_valid_actions(self.sim.enemy)
            if not any(enemy_mask[:enemy_skip_idx]):
                break

            enemy_action = self._select_enemy_action(enemy_mask, step_idx)
            last_action = int(enemy_action)

            if enemy_action >= enemy_skip_idx:
                break

            dmg = self.sim.execute_action(
                self.sim.enemy, self.sim.player, int(enemy_action)
            )
            total_damage += dmg

            if self.sim.player.hp <= 0:
                break

        return total_damage, last_action, is_stunned

    def _enemy_party_turn(self) -> float:
        """Выполняет ходы всех живых врагов отряда с учётом дистанции, агро (threat) и TAUNT."""
        total_damage = 0.0
        max_actions = max(1, getattr(self._config, "max_actions_per_turn", 1))
        bot_mode = "greedy" if self.enemy_type == "greedy" else "random"

        for foe in self.sim.enemies:
            if foe.hp <= 0:
                continue
            if not any(a.hp > 0 for a in self.sim.allies):
                break

            is_stunned = self.sim.start_turn_phase(foe)
            if foe.hp <= 0 or is_stunned:
                self.sim.end_turn_phase(foe)
                self.sim.tick_cooldowns(foe)
                self.sim.regen_mp(foe)
                continue

            num_skills = len(foe.skills)
            num_items = len(foe.inventory)
            skip_idx = num_skills + num_items

            for _ in range(max_actions):
                if not any(a.hp > 0 for a in self.sim.allies) or foe.hp <= 0:
                    break

                valid_mask = self.sim.get_valid_actions(foe)
                usable = [i for i in range(skip_idx) if valid_mask[i]]

                # Если врагу нечем достать цели на текущей дистанции — пробуем сблизиться
                if not usable:
                    if self.sim.can_move(foe, "advance"):
                        self.sim.execute_move(foe, "advance")
                        continue
                    break

                if bot_mode == "greedy":
                    best_idx = usable[0]
                    best_score = -1.0
                    for idx in usable:
                        if idx < num_skills:
                            score = self._estimate_skill_damage(foe, foe.skills[idx], allies_party=self.sim.enemies)
                        else:
                            score = self._estimate_consumable_value(foe, foe.inventory[idx - num_skills])
                        if score > best_score:
                            best_score = score
                            best_idx = idx
                    chosen_idx = best_idx
                else:
                    chosen_idx = int(self.np_random.choice(usable))

                skill = foe.skills[chosen_idx] if chosen_idx < num_skills else foe.inventory[chosen_idx - num_skills].effect_skill
                if skill.target_scope == "self" or skill.target_self:
                    target_actor = foe
                elif skill.target_scope in ("single_ally", "all_allies"):
                    target_actor = self.sim.select_bot_target(foe, skill, self.sim.enemies, mode=bot_mode) or foe
                else:
                    target_actor = self.sim.select_bot_target(foe, skill, self.sim.allies, mode=bot_mode)
                    if target_actor is None:
                        break

                dmg = self.sim.execute_action(foe, target_actor, chosen_idx)
                total_damage += dmg

            self.sim.end_turn_phase(foe)
            self.sim.tick_cooldowns(foe)
            self.sim.regen_mp(foe)

        return total_damage

    # ------------------------------------------------------------------
    # Вспомогательные методы смены активного союзника (N×M)
    # ------------------------------------------------------------------

    def _start_next_alive_ally(self, start_from: int) -> bool:
        """
        Ищет следующего живого союзника начиная с start_from и запускает его start_turn_phase.
        Возвращает True, если найден живой союзник для хода; False, если раунд союзников завершён.
        """
        idx = start_from
        while idx < self.n_allies:
            ally = self.sim.allies[idx]
            if ally.hp > 0:
                self.sim.start_turn_phase(ally)
                if ally.hp <= 0:
                    # Погиб от DoT в начале хода — закрываем его ход и переходим дальше
                    self.sim.end_turn_phase(ally)
                    self.sim.tick_cooldowns(ally)
                    self.sim.regen_mp(ally)
                    idx += 1
                    continue
                self.active_ally_idx = idx
                self.actions_taken_this_turn = 0
                return True
            idx += 1
        return False

    # ------------------------------------------------------------------
    # Сброс среды
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Сбрасывает среду в начальное состояние (1v1 или отрядный бой N×M)."""
        super().reset(seed=seed, options=options)

        self.actions_taken_this_turn = 0
        self.active_ally_idx = 0

        if not self.is_party_mode:
            self.sim._enemy_template = random.choice(self.enemies_pool).model_copy(deep=True)

        seed_val = int(self.np_random.integers(0, 2**32 - 1))
        self.sim.seed(seed_val)
        self.sim.reset()

        info: dict[str, Any] = {}
        if not self.is_party_mode:
            if self._config.is_stochastic and self.np_random.random() < 0.5:
                dmg, act, _stunned = self._enemy_turn()
                info["initiative"] = "enemy"
                info["first_enemy_action"] = act
                info["first_enemy_damage"] = dmg

                self.sim.end_turn_phase(self.sim.enemy)
                self.sim.tick_cooldowns(self.sim.enemy)
                self.sim.regen_mp(self.sim.enemy)
            else:
                info["initiative"] = "player"
        else:
            info["initiative"] = "player_party"
            self._start_next_alive_ally(0)

        return self._get_obs(), info

    # ------------------------------------------------------------------
    # Шаг среды (1v1 и N×M)
    # ------------------------------------------------------------------

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Выполняет действие игрока (1v1) или активного бойца отряда (N×M)."""
        if self.is_party_mode:
            return self._step_party(int(action))

        reward = 0.0
        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        max_actions = max(1, getattr(self._config, "max_actions_per_turn", 1))

        # --- 1. Фаза начала хода игрока (только на первом действии в ходе) ---
        if self.actions_taken_this_turn == 0:
            p_stunned = self.sim.start_turn_phase(self.sim.player)
            info["player_stunned_this_turn"] = p_stunned

            if self.sim.player.hp <= 0:
                self.actions_taken_this_turn = 0
                return self._get_obs(), -1.0, True, False, info

            if p_stunned:
                action = self.skip_action_idx
        else:
            info["player_stunned_this_turn"] = False

        # --- 2. Выполнение действия игрока (навык или расходник) ---
        action_int = int(action)
        is_skip = action_int >= self.skip_action_idx
        if self.num_skills <= action_int < self.skip_action_idx:
            info["used_consumable"] = self.sim.player.inventory[action_int - self.num_skills].name

        player_damage = self.sim.execute_action(
            self.sim.player, self.sim.enemy, action_int
        )
        info["player_action"] = action_int
        info["player_damage"] = player_damage

        if not is_skip:
            self.actions_taken_this_turn += 1

        # --- 3. Проверка: враг повержен? ---
        if self.sim.enemy.hp <= 0:
            self.actions_taken_this_turn = 0
            info["turn_continued"] = False
            return self._get_obs(), 1.0, True, False, info

        # --- 4. Проверка продолжения хода игрока (многодейственная экономика) ---
        mask_after = self.action_masks()
        has_valid_action = bool(np.any(mask_after[: self.skip_action_idx]))
        if (not is_skip) and (self.actions_taken_this_turn < max_actions) and has_valid_action:
            info["turn_continued"] = True
            return self._get_obs(), 0.0, False, False, info

        # --- 5. Передача хода врагу ---
        self.actions_taken_this_turn = 0
        info["turn_continued"] = False

        enemy_damage, enemy_action, e_stunned = self._enemy_turn()
        info["enemy_action"] = enemy_action
        info["enemy_damage"] = enemy_damage
        info["enemy_stunned_this_turn"] = e_stunned

        # --- 6. Проверка: враг погиб от DoT или игрок повержен? ---
        if self.sim.enemy.hp <= 0:
            return self._get_obs(), 1.0, True, False, info

        if self.sim.player.hp <= 0:
            return self._get_obs(), -1.0, True, False, info

        # --- 7. Оба живы — штраф за затягивание раунда ---
        reward = -0.01

        # --- 8. Конец раунда ---
        self.sim.end_turn_phase(self.sim.player)
        self.sim.end_turn_phase(self.sim.enemy)

        self.sim.tick_cooldowns(self.sim.player)
        self.sim.tick_cooldowns(self.sim.enemy)
        self.sim.regen_mp(self.sim.player)
        self.sim.regen_mp(self.sim.enemy)

        self.sim.turn += 1

        if self.sim.turn >= self.sim.config.max_turns:
            truncated = True
            reward = -0.5

        return self._get_obs(), reward, terminated, truncated, info

    def _step_party(
        self, action_int: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Выполняет шаг активного бойца отряда игрока в командном режиме N×M."""
        info: dict[str, Any] = {"active_ally_idx": self.active_ally_idx}
        max_actions = max(1, getattr(self._config, "max_actions_per_turn", 1))
        actor = self.sim.allies[self.active_ally_idx]

        is_skip = action_int >= self.skip_action_idx or actor.hp <= 0
        if not is_skip:
            action_slot = action_int // self.max_targets
            target_slot = action_int % self.max_targets
            info["action_slot"] = action_slot
            info["target_slot"] = target_slot

            if action_slot == self.move_advance_slot:
                self.sim.execute_move(actor, "advance")
                info["move"] = "advance"
            elif action_slot == self.move_retreat_slot:
                self.sim.execute_move(actor, "retreat")
                info["move"] = "retreat"
            elif action_slot < len(actor.skills):
                skill = actor.skills[action_slot]
                target_actor = self._decode_party_target(actor, skill, target_slot)
                dmg = self.sim.execute_action(actor, target_actor, action_slot)
                info["player_damage"] = dmg
            elif action_slot >= self.max_ally_skills:
                item_idx = action_slot - self.max_ally_skills
                if item_idx < len(actor.inventory):
                    item = actor.inventory[item_idx]
                    info["used_consumable"] = item.name
                    target_actor = self._decode_party_target(actor, item.effect_skill, target_slot)
                    dmg = self.sim.execute_action(actor, target_actor, len(actor.skills) + item_idx)
                    info["player_damage"] = dmg

            self.actions_taken_this_turn += 1

        # Проверка победы/поражения после действия
        if not any(e.hp > 0 for e in self.sim.enemies):
            return self._get_obs(), 1.0, True, False, info
        if not any(a.hp > 0 for a in self.sim.allies):
            return self._get_obs(), -1.0, True, False, info

        # Может ли текущий союзник сделать ещё действие в своём ходе?
        mask_after = self.action_masks()
        has_valid_action = bool(np.any(mask_after[: self.skip_action_idx]))
        if (not is_skip) and actor.hp > 0 and (self.actions_taken_this_turn < max_actions) and has_valid_action:
            info["turn_continued"] = True
            return self._get_obs(), 0.0, False, False, info

        # Завершение хода текущего союзника
        self.sim.end_turn_phase(actor)
        self.sim.tick_cooldowns(actor)
        self.sim.regen_mp(actor)
        self.actions_taken_this_turn = 0
        info["turn_continued"] = False

        # Переход к следующему живому союзнику в этом раунде
        if self._start_next_alive_ally(self.active_ally_idx + 1):
            return self._get_obs(), 0.0, False, False, info

        if not any(a.hp > 0 for a in self.sim.allies):
            return self._get_obs(), -1.0, True, False, info

        # Все союзники походили -> ход отряда противников
        enemy_dmg = self._enemy_party_turn()
        info["enemy_party_damage"] = enemy_dmg

        if not any(e.hp > 0 for e in self.sim.enemies):
            return self._get_obs(), 1.0, True, False, info
        if not any(a.hp > 0 for a in self.sim.allies):
            return self._get_obs(), -1.0, True, False, info

        self.sim.turn += 1
        if self.sim.turn >= self.sim.config.max_turns:
            return self._get_obs(), -0.5, False, True, info

        # Начало нового раунда союзников
        if not self._start_next_alive_ally(0):
            return self._get_obs(), -1.0, True, False, info

        return self._get_obs(), -0.01, False, False, info

    def _decode_party_target(self, actor: Actor, skill: Skill, target_slot: int) -> Actor:
        """Преобразует индекс target_slot в конкретную цель с учётом target_scope."""
        scope = skill.target_scope
        if scope == "self" or skill.target_self:
            return actor
        if scope in ("single_ally", "all_allies"):
            if 0 <= target_slot < len(self.sim.allies) and self.sim.allies[target_slot].hp > 0:
                return self.sim.allies[target_slot]
            return actor
        if 0 <= target_slot < len(self.sim.enemies) and self.sim.enemies[target_slot].hp > 0:
            return self.sim.enemies[target_slot]
        alive_enemy = next((e for e in self.sim.enemies if e.hp > 0), self.sim.enemies[0])
        return alive_enemy


# ---------------------------------------------------------------------------
# Сериализуемая фабрика среды и векторизация (SubprocVecEnv / DummyVecEnv)
# ---------------------------------------------------------------------------

def extract_action_masks(env: gym.Env) -> np.ndarray:
    """
    Извлекает булеву маску допустимых действий из базовой среды.
    Объявлена на верхнем уровне модуля без замыканий для совместимости с pickle (Windows spawn).
    """
    return env.unwrapped.action_masks()  # type: ignore[attr-defined]


class CombatEnvFactory:
    """
    Picklable-фабрика экземпляров CombatEnv, обёрнутых в ActionMasker,
    для параллельных воркеров SubprocVecEnv на Windows (spawn) и Linux/macOS.
    """

    def __init__(
        self,
        player: Actor | None = None,
        enemy: Actor | None = None,
        config: CombatConfig | None = None,
        enemy_type: str = "random",
        enemies_pool: list[Actor] | None = None,
        resource_keys: list[str] | None = None,
        allies: list[Actor] | None = None,
        enemies: list[Actor] | None = None,
        rank: int = 0,
        base_seed: int = 42,
    ) -> None:
        self.player_data = player.model_dump(mode="python") if player is not None else None
        self.enemy_data = enemy.model_dump(mode="python") if enemy is not None else None
        self.config_data = config.model_dump(mode="python") if config is not None else None
        self.enemy_type = enemy_type
        self.enemies_pool_data = (
            [a.model_dump(mode="python") for a in enemies_pool] if enemies_pool else None
        )
        self.resource_keys = list(resource_keys) if resource_keys is not None else None
        self.allies_data = [a.model_dump(mode="python") for a in allies] if allies else None
        self.enemies_data = [e.model_dump(mode="python") for e in enemies] if enemies else None
        self.rank = int(rank)
        self.base_seed = int(base_seed)

    def __call__(self) -> gym.Env:
        """Создаёт и инициализирует изолированный экземпляр CombatEnv с уникальным зерном."""
        from sb3_contrib.common.wrappers import ActionMasker

        worker_seed = self.base_seed + self.rank
        random.seed(worker_seed)
        np.random.seed(worker_seed)

        player = Actor.model_validate(self.player_data) if self.player_data is not None else None
        enemy = Actor.model_validate(self.enemy_data) if self.enemy_data is not None else None
        config = CombatConfig.model_validate(self.config_data) if self.config_data is not None else None
        enemies_pool = (
            [Actor.model_validate(d) for d in self.enemies_pool_data]
            if self.enemies_pool_data
            else None
        )
        allies = [Actor.model_validate(d) for d in self.allies_data] if self.allies_data else None
        enemies = [Actor.model_validate(d) for d in self.enemies_data] if self.enemies_data else None

        env = CombatEnv(
            player=player,
            enemy=enemy,
            config=config,
            enemy_type=self.enemy_type,
            enemies_pool=enemies_pool,
            resource_keys=self.resource_keys,
            allies=allies,
            enemies=enemies,
        )
        env.reset(seed=worker_seed)
        return ActionMasker(env, extract_action_masks)


def build_vec_combat_env(
    player: Actor | None = None,
    enemy: Actor | None = None,
    config: CombatConfig | None = None,
    enemy_type: str = "random",
    enemies_pool: list[Actor] | None = None,
    resource_keys: list[str] | None = None,
    allies: list[Actor] | None = None,
    enemies: list[Actor] | None = None,
    n_envs: int = 1,
    use_subproc: bool = True,
    base_seed: int = 42,
) -> Any:
    """
    Создаёт векторизованную среду обучения для MaskablePPO:
      - При n_envs > 1 и use_subproc=True: SubprocVecEnv (start_method='spawn')
        с безопасным откатом на DummyVecEnv при ошибке запуска дочерних процессов.
      - При n_envs <= 1 или use_subproc=False: DummyVecEnv.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    count = max(1, int(n_envs))
    factories = [
        CombatEnvFactory(
            player=player,
            enemy=enemy,
            config=config,
            enemy_type=enemy_type,
            enemies_pool=enemies_pool,
            resource_keys=resource_keys,
            allies=allies,
            enemies=enemies,
            rank=i,
            base_seed=base_seed,
        )
        for i in range(count)
    ]

    if count > 1 and use_subproc:
        try:
            return SubprocVecEnv(factories, start_method="spawn")
        except Exception:
            return DummyVecEnv(factories)

    return DummyVecEnv(factories)
