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

def export_synergy_graph(graph_data: dict[tuple[str, str], int], reports_dir: str = "reports") -> str:
    """
    Создает визуальный граф синергий на основе частоты переходов между навыками.
    """
    import networkx as nx
    
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "synergy_graph.png"
    
    if not graph_data:
        # Если нет данных, просто создаем пустую картинку
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'Нет данных о переходах', ha='center', va='center')
        plt.savefig(out_path)
        plt.close()
        return str(out_path)
        
    G = nx.DiGraph()
    for (u, v), weight in graph_data.items():
        if weight > 0:
            G.add_edge(u, v, weight=weight)
            
    if len(G.nodes) == 0:
        return str(out_path)
        
    # Вычисляем betweenness centrality для размера узлов
    try:
        # Инвертируем веса для корректного расчета кратчайших путей
        distance_dict = {(u, v): 1.0 / d['weight'] for u, v, d in G.edges(data=True)}
        nx.set_edge_attributes(G, distance_dict, 'distance')
        bc = nx.betweenness_centrality(G, weight='distance')
    except Exception:
        bc = {node: 0.1 for node in G.nodes}
        
    # Нормализуем размеры узлов
    node_sizes = [3000 + (bc.get(node, 0) * 5000) for node in G.nodes]
    
    # Извлекаем веса ребер
    edges = G.edges(data=True)
    weights = [d['weight'] for u, v, d in edges]
    max_weight = max(weights) if weights else 1
    edge_widths = [1 + (w / max_weight) * 4 for w in weights]
    
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, k=1.5, iterations=50, seed=42)
    
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='lightblue', alpha=0.9, edgecolors='black')
    nx.draw_networkx_edges(G, pos, width=edge_widths, arrowsize=20, edge_color='gray', connectionstyle='arc3,rad=0.1')
    nx.draw_networkx_labels(G, pos, font_size=10, font_family='sans-serif', font_weight='bold')
    
    # Добавляем подписи весов к ребрам
    edge_labels = {(u, v): d['weight'] for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8, label_pos=0.3)
    
    plt.title("Граф синергий навыков (частота переходов)")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    
    return str(out_path)
