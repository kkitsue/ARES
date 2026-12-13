"""
ares — Основной пакет системы ARES (Adversarial Roleplaying Equilibrium System).

Содержит универсальный движок бросков костей, Pydantic-модели правил,
пошаговый боевой симулятор, среду Gymnasium с Action Masking,
модуль обучения/оценки СППР, графовую аналитику и турнирный движок.
"""

from __future__ import annotations

__all__ = [
    "models",
    "dice_engine",
    "simulator",
    "combat_env",
    "rules_manager",
    "ares_core",
    "analytics",
    "tournament",
]
