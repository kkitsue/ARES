# ARES: Adversarial Roleplaying Equilibrium System `v0.4.0`

[![Release](https://img.shields.io/badge/Release-v0.4.0-blueviolet?style=flat)](https://github.com/KKitsue/ARES/releases/tag/v0.4.0)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29+-blue?style=flat)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/SB3--Contrib-MaskablePPO-orange?style=flat)](https://sb3-contrib.readthedocs.io/)
[![SciPy](https://img.shields.io/badge/SciPy-Nash_LP_HiGHS-0054A6?style=flat)](https://scipy.org/)
[![Rich](https://img.shields.io/badge/UI-Rich_CLI-green?style=flat)](https://github.com/Textualize/rich)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**ARES v0.4.0** — универсальная rule-agnostic платформа тактической симуляции, теоретико-игрового анализа и поддержки принятия решений (СППР / Decision Support System) для балансировки настольных и компьютерных пошаговых RPG (D&D 5e, Pathfinder 2e Remaster, d100/BRP, dice-pool системы и отрядные бои $N \times M$) на базе декларативных JSON-, Excel- и CSV-правил.

Платформа объединяет векторизованное обучение с подкреплением **MaskablePPO** (`SubprocVecEnv`), безопасный AST-движок формул костей, снаряжение и расходники, командную тактику (зоны дистанции, угроза, реакции вне хода), **LP-солвер смешанного равновесия Нэша**, оценку вклада связок **Synergy Lift ($\Delta WR$)**, графовый анализ **NetworkX** и замкнутый цикл авто-ребаланса (**Closed-Loop**) с патчами навыков, формул, пулов костей и базовых характеристик.

---

## Архитектура системы

```mermaid
flowchart TD
    A[ares/models.py & ares/dice_engine.py<br/>Метамодель правил, экипировка и AST дайс-движок] --> B[ares/simulator.py<br/>Боевой движок 1v1 и отрядный бой N×M с зонами и реакциями]
    B --> C[ares/combat_env.py<br/>Gymnasium среда с Action Masking, AP, MAP и SubprocVecEnv]
    C --> D[ares/ares_core.py & ares/tournament.py<br/>MaskablePPO + СППР + Synergy Lift + LP-солвер Нэша]
    D --> E[ares/analytics.py & ares/rules_manager.py<br/>Графы NetworkX, тепловые карты, Excel/CSV и Closed-Loop]
    E --> F[main.py<br/>Rich CLI + Инспектор реплеев + ГОСТ 34.602-2020]
```

---

## Ключевые возможности

### 1. Универсальный движок костей, экономик действия и снаряжения
* **Безопасный дайс-движок (`ares/dice_engine.py`, без `eval()`):** AST/regex-парсер формул (`2d8 + attack_bonus`, `6d6`, `min()`, `max()`), броски d20 с преимуществом и помехой (`roll_d20`: `advantage`, `disadvantage`, взаимное гашение) и пулы костей (`roll_dice_pool`).
* **5 декларативных стратегий разрешения:** `d20_over` (D&D 5e / PF2e), `saving_throw` (DC + `half_on_save`), `d100_under` (процентные системы с критами/провалами), `dice_pool` (подсчёт успехов `NdX >= порог`) и `auto`.
* **Универсальные ресурсы и экономика хода:** произвольные пулы (`mp`, `action`, `bonus_action`, `reaction`, `action_points`, `slot_1..3`, `stamina`, `willpower`, `ki`, `rage`, `reagents`, `fate_points`), многодейственные ходы (`max_actions_per_turn`) и **Multiple Attack Penalty (MAP)** с поддержкой тега `agile` (`-5/-10` и `-4/-8`).
* **Пассивная экипировка (`EquipmentItem`) и расходники (`ConsumableItem`):** модификаторы `ac`, `attack_bonus`, `save_bonus`, `max_hp`, плоское снижение физ. урона `armor_soak`, переопределение урона оружия `weapon_damage_formula`, артефактные навыки `granted_skill`, лечение `heal_formula` и диагностика сломанных предметов `[BROKEN_CONSUMABLE]`.

### 2. Тактический отрядный бой $N \times M$, зоны дистанции и реакции
* **Отряды `player_party` и `enemy_party`:** полная совместимость с 1v1-пресетами и многоцелевое маскирование `[Action × Target]`.
* **Позиционирование и зоны (`RangeZone`):** `MELEE`, `MID`, `RANGED`, тактические манёвры перемещения (`advance` / `retreat`), ограничения дальности (`min_range`, `max_range`) и штраф стрельбы в ближнем бою (`ranged_in_melee_penalty`).
* **Агро-система и реакции вне хода:** накопление угрозы (`threat`), статус `[TAUNT]` и автоматическое срабатывание реакций по триггерам (`on_enemy_spell` — контрзаклинание, `on_enemy_retreat` — атака по возможности, `on_hit_taken` — реактивный щит `+5 AC`).

### 3. Векторизованное обучение RL и состязательная оценка
* **Параллелизация `SubprocVecEnv` (`CombatEnvFactory`):** сериализуемая фабрика сред с уникальными `seed` на каждый воркер (Windows `spawn` / Linux `fork`) и автоматическим безопасным откатом на `DummyVecEnv`.
* **MaskablePPO (`sb3-contrib`):** отсечение недопустимых действий, пустых расходников и недосягаемых целей непосредственно в распределении политики.
* **Профили оценки:** `vs Random`, `vs Greedy` и `vs Self-Play (Mirror)` (или `greedy`-отряд в командном режиме).

### 4. Теория игр и аналитическое ядро СППР
* **Солвер смешанного равновесия Нэша (`ares/tournament.py`):** вычисление оптимальных долей архетипов в мете по матрице выигрышей $K \times K$ методом линейного программирования (`scipy.optimize.linprog`, солвер HiGHS) с расчётом `Meta-Game Variance`, `Meta-Game Entropy` и `Avg TTK`.
* **Реальный вклад связок — Synergy Lift ($\Delta WR$):** расчёт разницы винрейта боёв с использованием последовательной связки `A -> B` и без неё; тег `[HIGH_SYNERGY_LIFT]` при $\Delta WR \ge +15\%$.
* **Графовый анализ NetworkX и визуализация (`ares/analytics.py`):** детекция `[DEGENERATE_LOOP_EXPLOIT]` и `[HIGH_CENTRALITY_CHOKEPOINT]`, экспорт графа `reports/synergy_graph.png` и интерактивного `reports/synergy_graph.html` с красной подсветкой (`#E63946`) абьюз-циклов, а также тепловая карта переходов `reports/transition_heatmap.png`.
* **Авто-ребаланс навыков и базовых статов (`Closed-Loop`):** многоуровневая детекция (`[CRIT_IMBALANCE]`, `[EXPLOIT_ROTATION]`, `[DOMINANT]`, `[PERMA_STUN_EXPLOIT]`, `[BROKEN_CONSUMABLE]`, `[STAT_OVER_TANKY]`, `[STAT_DOMINANT_CHASSIS]`, `[STAT_UNDERPOWERED_CHASSIS]`) с безопасным патчингом числовых уронов, формул, параметров `dice_pool`, ресурсных пулов (с защитой токенов `action`/`bonus_action`/`reaction`) и характеристик `max_hp`/`ac`/`armor_soak`/`resource_regen`.

### 5. Инструменты геймдизайнера и контроль качества
* **Двусторонний конвертер Excel (`.xlsx`) / CSV ↔ JSON:** полный экспорт и импорт пресетов (`Config`, `Actors`, `Skills`, `Equipment`, `Consumables`) с валидацией Pydantic v2.
* **Инспектор реплеев боя (`BattleReplay`):** автоматический отбор до 4 показательных эпизодов (`FASTEST_WIN`, `LONGEST_STALL`, `DEFEAT_SAMPLE`, `STANDARD_WIN`) с пошаговым логом бросков `[D20]`, `[SAVE]`, `[MOVE]`, `[REACTION]`, `[HEAL]`, `[SOAK]`.
* **Автоматический журнал патчей (`reports/changelog.md`):** фиксация всех изменений навыков и статов с метриками до/после по каждой итерации.
* **Надёжность ПО по ГОСТ 34.602-2020:** встроенные модели засева дефектов Миллса и эксплуатационной надёжности Коркорэна (`python main.py --reliability`).

---

## Результаты кросс-системного бенчмарка `v0.4.0`

Полный пакет воспроизводимых артефактов для 3-й главы ВКР сформирован скриптом `scripts/run_vkr_benchmark.py` в [`reports/vkr_benchmark/`](reports/vkr_benchmark/summary_comparison.md):

| Эксперимент / Система | Ключевой результат ДО → ПОСЛЕ |
|---|---|
| **D&D 5e (`8×8`, `dnd_archetypes.json`)** | `Meta-Game Variance`: **104.91 → 55.27** (-47.3%); `Entropy`: **2.875 → 2.949**; `Avg TTK`: **2.2 → 5.7** ходов |
| **Pathfinder 2e Remaster (`8×8`, 3 ОД + MAP)** | Активных классов в равновесии Нэша (>1%): **1/8 → 2/8** (Алхимик 59.1%, Чемпион 40.9%); `Avg TTK`: **4.2 → 17.6** ходов |
| **Dark Fantasy Hybrid (`8×8`, 4 `d100_under` + 4 `dice_pool`)** | `Meta-Game Variance`: **604.32 → 416.30**; разрыв `d100` vs `dice_pool` сократился с **46.9 п.п.** (36.0% vs 82.9%) до **24.3 п.п.** (39.8% vs 64.1%); `Avg TTK`: **3.3 → 5.8** |
| **Тактический отрядный бой `3×3` (`party_tactical_3v3.json`)** | Win Rate (Random / Greedy / Mirror): **100.0% / 100.0% / 100.0%** (`TTK = 4.2`), проанализировано **31** связка `Synergy Lift` и **293** графовых цикла, отобраны **3** реплея |
| **Векторизация (`massive_rules.json`, 20 000 шагов)** | Цикл обучения `learn`: **51.20 с** (`DummyVecEnv ×1`, 391 ш/с) → **48.95 с** (`SubprocVecEnv ×4`, 409 ш/с, ускорение **1.05×**; накладные расходы Windows `spawn` — 15.96 с) |

---

## Структура проекта

```text
ARES/
├── main.py                                  # Точка входа и интерактивный CLI-интерфейс (Rich)
├── ares/                                    # Основной пакет ядра ARES
│   ├── __init__.py                          # Инициализация пакета
│   ├── models.py                            # Pydantic-модели (Actor, Skill, EquipmentItem, ConsumableItem, BattleReplay, BalanceReport)
│   ├── dice_engine.py                       # Безопасный AST/regex движок формул костей, roll_d20 (adv/dis) и dice_pool
│   ├── simulator.py                         # Боевой симулятор (1v1 и отрядный N×M, зоны, угроза, реакции, MAP, soak)
│   ├── combat_env.py                        # Среда Gymnasium с Action Masking, CombatEnvFactory и build_vec_combat_env
│   ├── rules_manager.py                     # Пресеты, авто-ребаланс, Excel/CSV конвертер и changelog.md
│   ├── ares_core.py                         # MaskablePPO, оценка, Synergy Lift, NetworkX, реплеи и Closed-Loop
│   ├── analytics.py                         # Графики сходимости, графы синергий (.png/.html) и тепловые карты
│   └── tournament.py                        # Круговой турнир K×K и LP-солвер равновесия Нэша (HiGHS)
├── presets/                                 # JSON-конфигурации правил игровых систем
│   ├── default_rules.json                   # Базовый пресет правил
│   ├── massive_rules.json                   # Масштабный бенчмарк на 50 навыков
│   ├── dnd_archetypes.json                  # Компендиум 8 архетипов D&D 5e (экипировка + расходники)
│   ├── pf2e_3action_rules.json              # Компендиум 8 архетипов Pathfinder 2e Remaster (3 ОД + MAP)
│   ├── d100_pool_rules.json                 # Гибридный компендиум 8 архетипов (4 d100_under + 4 dice_pool)
│   └── party_tactical_3v3.json              # Тактический отрядный бой 3×3 (зоны, угроза, AoE, реакции)
├── scripts/                                 # Генераторы датасетов и пакетные бенчмарки
│   ├── generate_massive_dataset.py          # Генератор presets/massive_rules.json
│   ├── generate_authentic_datasets.py       # Генератор компендиумов D&D 5e, PF2e, d100/Pool и 3×3
│   └── run_vkr_benchmark.py                 # Пакетный кросс-системный бенчмарк для 3-й главы ВКР
├── tests/                                   # Автоматизированные, интеграционные и ГОСТ-тесты
│   ├── __init__.py
│   ├── reliability_test.py                  # Оценка надёжности ПО (модели Миллса и Коркорэна)
│   ├── smoke_test_massive.py                # Smoke-тест MaskablePPO на 50 навыках
│   └── test_system_integrity.py             # Сквозные модульные и интеграционные тесты (18 pytest-тестов)
├── models/                                  # Чекпоинты обученных RL-моделей (.zip)
│   └── ares_agent.zip
├── reports/                                 # Отчёты, графики, журналы и пакет бенчмарка ВКР
│   ├── reliability_report.json              # Отчёт надёжности по ГОСТ 34.602-2020
│   └── vkr_benchmark/                       # Кросс-системные артефакты (dnd_8x8, pf2e_8x8, d100_8x8, party_3v3, summary_comparison.md)
├── requirements.txt                         # Список внешних зависимостей
├── .gitignore                               # Правила игнорирования кэша и временных файлов
└── LICENSE                                  # MIT License
```

---

## Быстрый старт

### 1. Клонирование репозитория
```bash
git clone https://github.com/KKitsue/ARES.git
cd ARES
```

### 2. Создание и активация виртуального окружения
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Установка зависимостей
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Запуск системы и воспроизведение тестов
```bash
# Интерактивный режим (загружает presets/default_rules.json)
python main.py

# Предварительная загрузка конкретного пресета (.json, .xlsx или директория CSV)
python main.py --preset presets/party_tactical_3v3.json

# Диагностика надёжности ПО по ГОСТ 34.602-2020 (модели Миллса и Коркорэна)
python main.py --reliability

# Полный набор автоматизированных тестов
python -m pytest -v

# Пакетный кросс-системный бенчмарк (генерирует reports/vkr_benchmark/)
python scripts/run_vkr_benchmark.py
```

---

## Использование и режимы работы CLI

При запуске `python main.py` отображается статусная панель активного пресета (архетипы, экипировка, расходники, ОД за ход, пулы ресурсов и число воркеров `SubprocVecEnv`) и 5-шаговое главное меню:

* **[1] Загрузить пресет правил (JSON / Excel / CSV)** — выбор готового компендиума из `presets/` либо импорт `.xlsx`-книги или директории с `.csv`-таблицами.
* **[2] Запустить симуляцию (Стресс-тест / Турнир классов)** — стандартный стресс-тест (`MaskablePPO` vs `Random`/`Greedy`/`Mirror` + граф переходов + отрядный бой $N \times M$) или круговой турнир архетипов `Round-Robin` с расчётом равновесия Нэша.
* **[3] Отчёт СППР и экспорт результатов** — аналитический отчёт (Win Rate, TTK, Synergy Lift $\Delta WR$, графы NetworkX, рекомендации по навыкам и статам), экспорт в `reports/report.md`, `reports/report.json`, выгрузка пресета в `.xlsx` / `.csv` (`exports/`) и интерактивный **инспектор реплеев боя**.
* **[4] Сценарный анализ «Что, если?»** — выбор архетипа, редактирование формул урона, затрат ресурсов и кулдаунов с мгновенной перепроверкой.
* **[5] Авто-ребаланс (Пошаговый / Closed-Loop оптимизация)** — безопасный авто-патч (только нерфы), полный ребаланс с баффами или автономный цикл `Closed-Loop` с автоматическим ведением `reports/changelog.md`.
* **[0] Выход** — завершение работы программы.

---

## Лицензия

Проект распространяется под лицензией [MIT](LICENSE).
