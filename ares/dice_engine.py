"""
dice_engine.py — Безопасный движок бросков костей и парсер математических формул для ARES.

Реализует детерминируемую (через random.Random) и защищённую от инъекций кода
обработку дайсовых формул без использования eval().
Поддерживает:
  - Стандартную нотацию NdX (например: 2d6, 1d20, 4d8, d100).
  - Целочисленную арифметику (+, -, *, //) и унарные операторы (+, -).
  - Функции min(...) и max(...).
  - Подстановку параметров актёра (attack_bonus, ac, save_bonus, hp, max_hp и др.).
  - Броски пулов костей (dice pool) с порогом успеха.
"""

from __future__ import annotations

import ast
import operator
import random
import re
from typing import Any, Literal, Optional


# Разрешённые бинарные и унарные операции AST
_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: dict[str, Any] = {
    "min": min,
    "max": max,
}

# Регулярное выражение для поиска бросков вида NdX или dX вне идентификаторов
_DICE_PATTERN = re.compile(r"(?<![a-zA-Z0-9_])(\d*)d(\d+)(?![a-zA-Z0-9_])", re.IGNORECASE)
_IDENT_PATTERN = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b")

_MAX_DICE_COUNT = 1000
_MAX_DIE_FACES = 10000


def _eval_ast(node: ast.AST, context: dict[str, int | float], allow_float: bool = False) -> int | float:
    """
    Рекурсивно вычисляет безопасное AST-дерево арифметического выражения.

    Args:
        node: Узел AST.
        context: Словарь разрешённых целочисленных переменных.
        allow_float: Разрешить ли вещественные промежуточные значения (для расчёта матожидания).

    Returns:
        Результат вычисления (int или float).
    """
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, context, allow_float=allow_float)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise ValueError("Булевы литералы не поддерживаются в формуле.")
        if isinstance(node.value, int):
            return node.value
        if allow_float and isinstance(node.value, float):
            return node.value
        raise ValueError(f"Недопустимая константа в формуле: {node.value!r}")

    if isinstance(node, ast.Name):
        if node.id not in context:
            raise ValueError(f"Неизвестная переменная в формуле: '{node.id}'")
        val = context[node.id]
        return val if allow_float else int(val)

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Недопустимый унарный оператор: {type(node.op).__name__}")
        return op_fn(_eval_ast(node.operand, context, allow_float=allow_float))

    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Недопустимый бинарный оператор: {type(node.op).__name__}")
        left = _eval_ast(node.left, context, allow_float=allow_float)
        right = _eval_ast(node.right, context, allow_float=allow_float)
        if isinstance(node.op, ast.FloorDiv) and right == 0:
            raise ValueError("Деление на ноль в формуле броска.")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise ValueError("Разрешены только функции min() и max().")
        if node.keywords:
            raise ValueError("Именованные аргументы в функциях формулы запрещены.")
        if not node.args:
            raise ValueError(f"Функция {node.func.id}() требует хотя бы один аргумент.")
        args = [_eval_ast(arg, context, allow_float=allow_float) for arg in node.args]
        return _ALLOWED_FUNCS[node.func.id](*args)

    raise ValueError(f"Запрещённая конструкция AST в формуле: {type(node).__name__}")


def _substitute_variables_for_display(expr: str, context: dict[str, int]) -> str:
    """
    Заменяет имена переменных из context на их числовые значения в строке детализации.
    """
    def _replace_ident(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in context and name not in _ALLOWED_FUNCS:
            val = int(context[name])
            return f"({val})" if val < 0 else str(val)
        return name

    return _IDENT_PATTERN.sub(_replace_ident, expr)


def roll_formula(
    formula: str,
    context: dict[str, int] | None = None,
    rng: random.Random | None = None,
) -> tuple[int, str]:
    """
    Разбирает и вычисляет дайсовую формулу с использованием безопасного AST-парсера.

    Args:
        formula: Строка формулы (например, "2d6 + attack_bonus", "max(1, 2d8 - 2)").
        context: Словарь значений переменных актёра (attack_bonus, ac, hp и др.).
        rng: Экземпляр random.Random для воспроизводимых бросков.

    Returns:
        Кортеж (целочисленный_результат, строка_детализации),
        например: (12, "[2d6(4,5) + 3 = 12]").
    """
    if not formula or not formula.strip():
        raise ValueError("Формула броска не может быть пустой.")

    active_rng = rng if rng is not None else random.Random()
    safe_ctx: dict[str, int] = {k: int(v) for k, v in (context or {}).items()}

    dice_breakdowns: list[str] = []
    ast_parts: list[str] = []
    display_parts: list[str] = []
    last_idx = 0

    for match in _DICE_PATTERN.finditer(formula):
        start, end = match.span()
        raw_segment = formula[last_idx:start]
        ast_parts.append(raw_segment)
        display_parts.append(raw_segment)

        count_str, faces_str = match.group(1), match.group(2)
        count = int(count_str) if count_str else 1
        faces = int(faces_str)

        if count <= 0 or count > _MAX_DICE_COUNT:
            raise ValueError(f"Недопустимое количество костей в '{match.group(0)}': {count}")
        if faces <= 0 or faces > _MAX_DIE_FACES:
            raise ValueError(f"Недопустимое число граней в '{match.group(0)}': {faces}")

        rolls = [active_rng.randint(1, faces) for _ in range(count)]
        subtotal = sum(rolls)

        token_idx = len(dice_breakdowns)
        dice_breakdowns.append(f"{count}d{faces}({','.join(map(str, rolls))})")

        ast_parts.append(str(subtotal))
        display_parts.append(f"\x00DICE_{token_idx}\x00")
        last_idx = end

    tail = formula[last_idx:]
    ast_parts.append(tail)
    display_parts.append(tail)

    ast_expr = "".join(ast_parts).strip()
    display_template = "".join(display_parts).strip()

    try:
        tree = ast.parse(ast_expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Синтаксическая ошибка в формуле '{formula}': {exc}") from exc

    result = int(_eval_ast(tree, safe_ctx, allow_float=False))

    display_with_vars = _substitute_variables_for_display(display_template, safe_ctx)
    for idx, token_text in enumerate(dice_breakdowns):
        display_with_vars = display_with_vars.replace(f"\x00DICE_{idx}\x00", token_text)

    breakdown = f"[{display_with_vars} = {result}]"
    return result, breakdown


def estimate_formula_expected_value(
    formula: str,
    context: dict[str, int] | None = None,
) -> float:
    """
    Оценивает математическое ожидание дайсовой формулы (для эвристики Greedy-бота).

    Args:
        formula: Строка формулы.
        context: Словарь переменных актёра.

    Returns:
        Ожидаемое среднее значение формулы.
    """
    if not formula or not formula.strip():
        return 0.0

    safe_ctx: dict[str, int | float] = {k: int(v) for k, v in (context or {}).items()}

    def _replace_expected(match: re.Match[str]) -> str:
        count = int(match.group(1)) if match.group(1) else 1
        faces = int(match.group(2))
        return str(count * (faces + 1) / 2.0)

    expected_expr = _DICE_PATTERN.sub(_replace_expected, formula).strip()
    try:
        tree = ast.parse(expected_expr, mode="eval")
        return float(_eval_ast(tree, safe_ctx, allow_float=True))
    except Exception:
        return 0.0


def roll_dice_pool(
    pool_size: int,
    die_faces: int,
    success_threshold: int,
    rng: random.Random | None = None,
) -> tuple[int, list[int]]:
    """
    Бросает пул костей и подсчитывает количество успехов (>= success_threshold).

    Args:
        pool_size: Количество костей в пуле.
        die_faces: Количество граней на каждой кости.
        success_threshold: Минимальное значение для засчитывания успеха.
        rng: Экземпляр random.Random для детерминированных бросков.

    Returns:
        Кортеж (число_успехов, список_выпавших_значений).
    """
    if pool_size < 0 or pool_size > _MAX_DICE_COUNT:
        raise ValueError(f"Недопустимый размер пула костей: {pool_size}")
    if die_faces < 1 or die_faces > _MAX_DIE_FACES:
        raise ValueError(f"Недопустимое число граней кости: {die_faces}")

    active_rng = rng if rng is not None else random.Random()
    rolls = [active_rng.randint(1, die_faces) for _ in range(pool_size)]
    successes = sum(1 for r in rolls if r >= success_threshold)
    return successes, rolls


def roll_d20(
    mode: Literal["normal", "advantage", "disadvantage"] = "normal",
    rng: Optional[random.Random] = None,
) -> tuple[int, str]:
    """
    Выполняет бросок d20 в режиме normal, advantage (2d20, максимум)
    или disadvantage (2d20, минимум).

    Args:
        mode: Режим броска ("normal", "advantage", "disadvantage").
        rng: Экземпляр random.Random для детерминированных бросков.

    Returns:
        Кортеж (выпавшее_значение_1_20, строка_детализации).
    """
    active_rng = rng if rng is not None else random.Random()

    if mode == "normal":
        d1 = active_rng.randint(1, 20)
        return d1, f"[1d20({d1}) = {d1}]"

    if mode == "advantage":
        d1 = active_rng.randint(1, 20)
        d2 = active_rng.randint(1, 20)
        best = max(d1, d2)
        return best, f"[2d20 adv({d1}, {d2}) = {best}]"

    if mode == "disadvantage":
        d1 = active_rng.randint(1, 20)
        d2 = active_rng.randint(1, 20)
        worst = min(d1, d2)
        return worst, f"[2d20 dis({d1}, {d2}) = {worst}]"

    raise ValueError(f"Неизвестный режим броска d20: {mode!r}")
