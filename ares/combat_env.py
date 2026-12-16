"""
combat_env.py — Универсальная среда Gymnasium с поддержкой Action Masking для ARES.

Оборачивает CombatSimulator в интерфейс gym.Env:
  - Динамический нормализованный вектор наблюдений (Box), включающий все пулы ресурсов.
  - Дискретное пространство действий (навыки + пропуск / завершение хода).
  - Метод action_masks() для интеграции с MaskablePPO через ActionMasker.
  - Поддержка однодейственной (D&D, d100) и многодейственной (Pathfinder 3-AP) экономики.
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
    Skill,
    default_config,
    default_enemy,
    default_player,
)
from ares.simulator import CombatSimulator


class CombatEnv(gym.Env):
    """
    Gymnasium-среда для пошагового 1v1 RPG-боя.

    Поддерживает как классический цикл (1 действие за ход), так и экономику
    множественных микро-действий (max_actions_per_turn > 1):
      - Если выбран навык (не «Пропуск хода»), число действий в ходе < max_actions_per_turn
        и в action_masks() остался хотя бы один доступный навык — ход игрока продолжается.
      - Иначе управление передаётся врагу, а по завершении его хода закрывается раунд.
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
    ) -> None:
        """
        Инициализация среды.

        Args:
            player: Шаблон актёра-игрока (если None — используется default).
            enemy: Шаблон актёра-врага (если None — используется default).
            config: Конфигурация боя.
            render_mode: Режим отрисовки.
            enemy_type: Тип поведения врага ("random", "greedy", "mirror").
            enemy_model: Обученная модель для режима "mirror".
            enemies_pool: Пул врагов для случайной выборки при сбросе эпизода.
            resource_keys: Опциональный глобальный список ключей ресурсов (например, для турнира).
        """
        super().__init__()

        self.render_mode = render_mode
        self.enemy_type = enemy_type
        self.enemy_model = enemy_model

        self._player_template = (player or default_player()).model_copy(deep=True)
        self._player_template.apply_equipment()
        self._enemy_template = (enemy or default_enemy()).model_copy(deep=True)
        self._enemy_template.apply_equipment()
        self._config = config or default_config()

        raw_pool = enemies_pool if enemies_pool else [self._enemy_template]
        self.enemies_pool = []
        for pool_actor in raw_pool:
            actor_copy = pool_actor.model_copy(deep=True)
            actor_copy.apply_equipment()
            self.enemies_pool.append(actor_copy)

        self.sim = CombatSimulator(
            player=self._player_template,
            enemy=self._enemy_template,
            config=self._config,
        )

        self.num_skills = len(self._player_template.skills)
        self.num_items = len(self._player_template.inventory)
        self.skip_action_idx = self.num_skills + self.num_items
        self.actions_taken_this_turn: int = 0

        # Динамический сбор всех уникальных ключей ресурсов (с учётом переданного объединения)
        discovered_keys = set(self._discover_resource_keys())
        if resource_keys:
            discovered_keys.update(resource_keys)
        self.resource_keys = sorted(discovered_keys)

        # Размер вектора наблюдений:
        #   3 (HP, AC, save игрока) + R (ресурсы игрока)
        # + 3 (HP, AC, save врага)  + R (ресурсы врага)
        # + num_skills (кулдауны) + num_items (заряды расходников)
        # + 6 (статусы) + 1 (прогресс действий за ход)
        self.obs_size = 6 + 2 * len(self.resource_keys) + self.num_skills + self.num_items + 6 + 1

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.obs_size,),
            dtype=np.float32,
        )

        # Пространство действий: num_skills навыков + num_items расходников + 1 завершение/пропуск хода
        self.action_space = spaces.Discrete(self.num_skills + self.num_items + 1)

    def _discover_resource_keys(self) -> list[str]:
        """Собирает детерминированный отсортированный список всех типов ресурсов в пресете."""
        keys: set[str] = set()
        actors_to_scan = [self._player_template, self._enemy_template, *self.enemies_pool]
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
        """
        Формирует нормализованный вектор наблюдений из текущего состояния боя (для игрока).
        """
        state = self.sim.get_state()
        p_res = state["player_resources"]
        e_res = state["enemy_resources"]
        max_actions = max(1, getattr(self._config, "max_actions_per_turn", 1))
        turn_progress = min(1.0, self.actions_taken_this_turn / max_actions)

        # Выравниваем длину кулдаунов и зарядов расходников игрока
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

    def _get_enemy_obs(self, enemy_actions_taken: int = 0) -> np.ndarray:
        """
        Формирует нормализованный вектор наблюдений от лица врага (для Mirror режима).
        """
        state = self.sim.get_state()
        p_res = state["player_resources"]
        e_res = state["enemy_resources"]
        max_actions = max(1, getattr(self._config, "max_actions_per_turn", 1))
        turn_progress = min(1.0, enemy_actions_taken / max_actions)

        # Выравниваем длину кулдаунов и зарядов инвентаря врага до размеров агента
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
    # Маска действий для MaskablePPO
    # ------------------------------------------------------------------

    def action_masks(self) -> np.ndarray:
        """
        Возвращает булев массив допустимых действий для текущего игрока.
        """
        mask = self.sim.get_valid_actions(self.sim.player)
        return np.array(mask, dtype=bool)

    # ------------------------------------------------------------------
    # Оценка урона навыков и ход противника
    # ------------------------------------------------------------------

    def _estimate_skill_damage(self, actor: Actor, skill: Skill) -> float:
        """Возвращает ожидаемую ценность навыка (урон / лечение при низком HP) для Greedy-бота."""
        if skill.damage_formula:
            ctx = self.sim._build_formula_context(actor, actor.attack)
            est = estimate_formula_expected_value(skill.damage_formula, ctx)
            if est > 0:
                return est
        if skill.damage > 0:
            return float(skill.damage)
        if getattr(skill, "resolution_type", None) == "dice_pool":
            params = skill.resolution_params or {}
            pool_size = int(params.get("pool_size", 5))
            die_faces = int(params.get("die_faces", 10))
            thresh = int(params.get("success_threshold", 8))
            prob = max(0.0, (die_faces - thresh + 1) / max(1, die_faces))
            return pool_size * prob * float(params.get("damage_per_success", 5))
        if getattr(skill, "heal_formula", None) and actor.hp < actor.max_hp * 0.60:
            ctx = self.sim._build_formula_context(actor, actor.attack)
            return estimate_formula_expected_value(skill.heal_formula, ctx) * 1.4
        return 0.0

    def _estimate_consumable_value(self, actor: Actor, item: ConsumableItem) -> float:
        """Оценивает приоритет применения расходника для Greedy-бота."""
        skill = item.effect_skill
        base_val = self._estimate_skill_damage(actor, skill)
        if base_val > 0:
            return base_val
        if skill.applied_effect is not None:
            return 6.0
        return 0.0

    def _select_enemy_action(self, enemy_mask: list[bool], step_idx: int) -> int:
        """Выбирает индекс действия для противника (навык, расходник или пропуск) согласно enemy_type."""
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
        """
        Логика выбора и выполнения одного или нескольких (max_actions_per_turn) действий врагом.

        Returns:
            (суммарный_урон, индекс_последнего_действия, был_ли_оглушён)
        """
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

    # ------------------------------------------------------------------
    # Сброс среды
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Сбрасывает среду в начальное состояние.
        При непустом enemies_pool случайно выбирает врага из пула.
        """
        super().reset(seed=seed, options=options)

        self.actions_taken_this_turn = 0
        self.sim._enemy_template = random.choice(self.enemies_pool).model_copy(deep=True)

        seed_val = int(self.np_random.integers(0, 2**32 - 1))
        self.sim.seed(seed_val)
        self.sim.reset()

        info: dict[str, Any] = {}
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

        return self._get_obs(), info

    # ------------------------------------------------------------------
    # Шаг среды (микро-действие или полный раунд)
    # ------------------------------------------------------------------

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """
        Выполняет действие игрока. Если включена экономика нескольких действий
        (max_actions_per_turn > 1) и ход не исчерпан — возвращает управление агенту;
        иначе передаёт ход врагу и закрывает раунд.
        """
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
        is_skip = (action_int >= self.skip_action_idx)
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

        # --- 8. Конец раунда (эффекты, кулдауны, реген маны) ---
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
