# ARES: Adversarial Roleplaying Equilibrium System `v0.3.0`

[![Release](https://img.shields.io/badge/Release-v0.3.0-blueviolet?style=flat)](https://github.com/KKitsue/ARES/releases/tag/v0.3.0)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29+-blue?style=flat)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/SB3--Contrib-MaskablePPO-orange?style=flat)](https://sb3-contrib.readthedocs.io/)
[![Rich](https://img.shields.io/badge/UI-Rich_CLI-green?style=flat)](https://github.com/Textualize/rich)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**ARES v0.3.0** — универсальная rule-agnostic платформа симуляции и поддержки принятия решений (СППР / Decision Support System) для балансировки настольных и компьютерных пошаговых RPG (D&D 5e, Pathfinder 2e, d100/BRP, dice-pool системы) из чистых JSON-правил.

В основе платформы лежат безопасный AST-движок формул костей (`ares/dice_engine.py`, без `eval()`), 5 декларативных стратегий разрешения действий (`d20_over`, `saving_throw`, `d100_under`, `dice_pool`, `auto`), универсальные пулы ресурсов (`mp`, `action_points`, `stamina`, `willpower`), многодейственная экономика хода (`max_actions_per_turn`), обучение с подкреплением **MaskablePPO** с динамическим маскированием действий, графовый анализ синергий **NetworkX** и формульно-ресурсный авто-ребаланс (**Closed-Loop**).

---

## Архитектура системы

```mermaid
flowchart TD
    A[ares/models.py & ares/dice_engine.py<br/>Метамодель правил и безопасный дайс-движок] --> B[ares/simulator.py<br/>Универсальный боевой движок]
    B --> C[ares/combat_env.py<br/>Gymnasium среда с Action Masking и AP]
    C --> D[ares/ares_core.py & ares/analytics.py<br/>MaskablePPO + СППР + Графы NetworkX]
    D --> E[main.py<br/>Rich CLI Интерфейс]
```

---

## Ключевые возможности

### 1. Обучение с подкреплением и Action Masking
* **MaskablePPO (`sb3-contrib`):** В отличие от стандартного PPO, маскирование действий отсекает недопустимые ходы (недостаток ресурсов, кулдаун навыка, оглушение) непосредственно в вероятностном распределении политики актора.
* **Чистый Reward Signal:** Агенту не требуются искусственные штрафы за невалидные действия, что ускоряет сходимость и предотвращает застревание в локальных оптимумах.

### 2. Универсальная пошаговая боёвка и статус-эффекты
* **Rule-Agnostic стратегии разрешения:** Поддержка `d20_over` (D&D / Pathfinder), `saving_throw`, `d100_under`, `dice_pool` (пулы костей) и `auto`, а также безопасных формул костей (`NdX`, `+ - * //`, `min()`, `max()`) без `eval()`.
* **Универсальные ресурсы и экономика действий:** Динамические пулы (`mp`, `action_points`, `stamina`, `willpower`) и многодейственные ходы (`max_actions_per_turn > 1`).
* **Эффекты контроля и статусы:**
  * `[STUN]` (Оглушение) — принудительный пропуск хода через маску действий.
  * `[DOT]` (Периодический урон) — тикающий урон в фазе начала хода (`start_turn_phase`).
  * `[SHIELD]` (Поглощение) — временный буфер урона с механикой пробития.
  * `[BUFF_ATTACK]` / `[DEBUFF_DEFENSE]` — динамические модификаторы характеристик.

### 3. Состязательное тестирование (Multi-Agent Evaluation)
* **vs Random:** Проверка устойчивости против стохастических действий.
* **vs Greedy:** Оценка выживаемости против противника с эвристикой максимизации урона.
* **vs Self-Play (Mirror):** Зеркальный поединок обученной нейросети против самой себя в симметричных условиях для проверки справедливости первого хода и объективной силы стратегии.

### 4. Аналитическое ядро СППР (Decision Support System)
Трёхуровневый алгоритм детекции дисбаланса и графового анализа NetworkX формирует математически обоснованные рекомендации:
* `[CRIT_IMBALANCE]`: Средний Win Rate агента >= 85%. Мета признаётся критически разбалансированной; система замораживает баффы и приоритизирует нерфы.
* `[EXPLOIT_ROTATION]`: Доминирующая группа навыков занимает >= 60% общего Pick Rate при низком TTK. Рекомендован жёсткий нерф: урон -15%, кулдаун +1, стоимость +3 MP.
* `[DOMINANT]`: Pick Rate >= 40% при Win Rate >= 80%. Рекомендован нерф: урон -15%, кулдаун +1.
* `[DEGENERATE_LOOP_EXPLOIT]` / `[HIGH_CENTRALITY_CHOKEPOINT]`: Детекция замкнутых спам-циклов и доминирующих тактических мостов через `Betweenness Centrality`.
* `[PERMA_STUN_EXPLOIT]`: Агент побеждает, удерживая врага в оглушении > 40% времени боя. Рекомендация: кулдаун +1, длительность стана -1.
* `[LOW]`: Pick Rate < 5%. Навык помечается как недоиспользуемый; бафф размораживается только после устранения доминантных ротаций.

### 5. Интерактивный терминальный интерфейс
* Строгий академичный стиль на базе библиотеки Rich (текстовые теги `[OK]`, `[LOW]`, `[DOMINANT]`, `[CRIT_IMBALANCE]`, `[EQUILIBRIUM_REACHED]`, таблицы метрик, прогресс-бары).
* Встроенный модуль **сценарного анализа «Что, если?»**, **авто-ребаланс (Closed-Loop)**, **круговой турнир архетипов** и **оценка надёжности ПО по ГОСТ 34.602-2020 (Миллс / Коркорэн)**.
* Экспорт отчётов аудита и графиков в директорию `reports/` (`reports/report.md`, `reports/report.json`, `reports/synergy_graph.png`, `reports/convergence_history.png`, `reports/matchup_matrix.png`).

---

## Структура проекта

```text
ARES/
├── main.py                              # Точка входа и интерактивный CLI-интерфейс (Rich)
├── ares/                                # Основной пакет ядра ARES
│   ├── __init__.py                      # Инициализация пакета
│   ├── models.py                        # Pydantic-модели (Actor, Skill, StatusEffect, CombatConfig, BalanceReport)
│   ├── dice_engine.py                   # Безопасный AST/regex движок формул костей и пулов (без eval)
│   ├── simulator.py                     # Универсальный боевой симулятор (d20/save/d100/dice_pool/auto)
│   ├── combat_env.py                    # Среда Gymnasium с Action Masking, динамическими ресурсами и AP
│   ├── rules_manager.py                 # Загрузка/сохранение пресетов из presets/ и модуль авто-ребаланса
│   ├── ares_core.py                     # Обучение MaskablePPO, оценка, графовый анализ СППР и Closed-Loop
│   ├── analytics.py                     # Экспорт графиков сходимости, графов синергий и тепловых карт
│   └── tournament.py                    # Круговой турнир архетипов (Round-Robin Matrix)
├── presets/                             # JSON-конфигурации правил игровых систем
│   ├── default_rules.json               # Активный базовый пресет правил
│   ├── massive_rules.json               # Масштабный бенчмарк на 50 навыков
│   ├── dnd_archetypes.json              # Архетипы D&D 5e для турнирной матрицы
│   ├── pf2e_3action_rules.json          # Пресет Pathfinder 2e (экономика 3 ОД)
│   └── d100_pool_rules.json             # Гибридный пресет d100 + dice pool (stamina/willpower)
├── tests/                               # Автоматизированные, интеграционные и ГОСТ-тесты
│   ├── __init__.py
│   ├── reliability_test.py              # Оценка надёжности ПО (модели Миллса и Коркорэна)
│   ├── smoke_test_massive.py            # Smoke-тест MaskablePPO на 50 навыках
│   └── test_system_integrity.py         # Сквозная проверка всех подсистем ARES
├── scripts/                             # Вспомогательные генераторы датасетов
│   └── generate_massive_dataset.py      # Генератор presets/massive_rules.json
├── models/                              # Чекпоинты обученных RL-моделей (.zip)
│   └── ares_agent.zip
├── reports/                             # Генерируемые отчёты, графики и авто-патчи
│   ├── report.md                        # Отчёт СППР (Markdown)
│   ├── report.json                      # Отчёт СППР (JSON)
│   ├── optimized_rules.json             # Итоговый пресет после Closed-Loop оптимизации
│   ├── reliability_report.json          # Отчёт надёжности по ГОСТ 34.602-2020
│   ├── synergy_graph.png                # Граф синергий навыков (NetworkX)
│   ├── convergence_history.png          # График сходимости Closed-Loop
│   └── matchup_matrix.png               # Тепловая карта турнирной матрицы классов
├── requirements.txt                     # Список внешних зависимостей
├── .gitignore                           # Правила игнорирования кэша и временных файлов
└── LICENSE                              # MIT License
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

### 4. Запуск системы
```bash
# Интерактивный режим (загружает presets/default_rules.json)
python main.py

# Предварительная загрузка конкретного пресета
python main.py --preset pf2e_3action_rules.json

# Диагностика надёжности ПО по ГОСТ 34.602-2020 (модели Миллса и Коркорэна)
python main.py --reliability
```

---

## Использование и режимы работы

При запуске `python main.py` отображается статусная панель активного пресета (навыки, ОД за ход, пулы ресурсов) и 5-шаговое главное меню:

* **[1] Загрузить пресет правил (JSON)**
  Сканирование директории `presets/`, нумерованный выбор готовых правил (`default_rules.json`, `dnd_archetypes.json`, `massive_rules.json`, `pf2e_3action_rules.json`, `d100_pool_rules.json`) или ввод собственного пути.
* **[2] Запустить симуляцию (Стресс-тест / Турнир классов)**
  Подменю выбора: стандартный стресс-тест (`MaskablePPO` vs `Random`, `Greedy`, `Mirror` + граф переходов) или круговой турнир архетипов (`Round-Robin` матрица).
* **[3] Отчёт СППР и экспорт результатов**
  Просмотр аналитического отчёта (Win Rate, TTK, Pick Rate, графовые циклы и центральность NetworkX, рекомендации) с немедленным экспортом в `reports/report.md` и/или `reports/report.json`.
* **[4] Сценарный анализ «Что, если?»**
  Интерактивное редактирование характеристик навыков (с отображением формул урона, затрат ресурсов и кулдаунов) и повторный прогон оценки.
* **[5] Авто-ребаланс (Пошаговый / Closed-Loop оптимизация)**
  Подменю выбора: пошаговый авто-патч (безопасный режим нерфов или полный ребаланс с баффами) либо автономный цикл `Closed-Loop` до сходимости баланса.
* **[0] Выход**
  Завершение работы программы.

---

## Пример отчёта СППР

```markdown
# Отчёт СППР — ARES

## Метрики баланса
| Оппонент               | Win Rate | Средний TTK |
|------------------------|----------|-------------|
| vs Random              | 98.0%    | 3.2 ходов   |
| vs Greedy              | 84.0%    | 2.9 ходов   |
| vs Self-Play (Mirror)  | 52.0%    | 3.0 ходов   |

## Рекомендации по ребалансу
- [CRIT_IMBALANCE] [EXPLOIT_ROTATION] Навык «Огненный шар» входит в доминирующую ротацию. Pick Rate: 88.2%, Avg WR: 91.0%, Avg TTK: 3.0 ходов. Рекомендован жёсткий нерф: урон -5 ед., кулдаун +1, стоимость +3 MP.
- [BUFF | ЗАМОРОЖЕНО: применять только после нерфа доминирующей ротации] Навык «Ледяная стрела» не используется (Pick Rate: 0.0%). Рекомендован бафф: урон +2 ед., стоимость -3 MP.
```

---

## Лицензия

Проект распространяется под лицензией [MIT](LICENSE).
