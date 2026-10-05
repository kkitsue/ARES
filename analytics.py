import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

def calculate_entropy(skill_usage: dict[str, float]) -> float:
    """Вычисляет информационную энтропию использования навыков."""
    entropy = 0.0
    for prob in skill_usage.values():
        if prob > 0:
            entropy -= prob * math.log2(prob)
    return entropy

def export_convergence_history(history: list[dict], reports_dir: str = "reports") -> None:
    """
    Экспортирует историю оптимизации в JSON и рисует графики сходимости.
    
    Args:
        history: Список метрик по каждой итерации.
        reports_dir: Директория для сохранения отчетов.
    """
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Сохраняем JSON
    json_path = out_dir / "convergence_history.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)
        
    # Извлекаем данные для графиков
    iterations = [h["iteration"] for h in history]
    wr_random = [h["win_rate_random"] for h in history]
    wr_greedy = [h["win_rate_greedy"] for h in history]
    wr_mirror = [h["win_rate_mirror"] for h in history]
    avg_ttk = [h["avg_ttk"] for h in history]
    
    # Строим график
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # График Win Rate
    ax1.plot(iterations, wr_random, marker='o', label='vs Random', color='green')
    ax1.plot(iterations, wr_greedy, marker='s', label='vs Greedy', color='red')
    ax1.plot(iterations, wr_mirror, marker='^', label='vs Mirror', color='blue')
    ax1.axhline(50, color='gray', linestyle='--', alpha=0.5, label='Ideal (50%)')
    ax1.axhspan(45, 55, color='gray', alpha=0.1, label='Target Corridor')
    ax1.set_ylabel("Win Rate (%)")
    ax1.set_title("Динамика Win Rate по итерациям оптимизации")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # График TTK
    ax2.plot(iterations, avg_ttk, marker='d', color='purple', label='Avg TTK')
    ax2.set_xlabel("Итерация")
    ax2.set_ylabel("Количество ходов")
    ax2.set_title("Динамика Time-To-Kill (TTK)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(out_dir / "convergence_history.png", dpi=300)
    plt.close()
