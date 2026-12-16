import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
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

def _write_synergy_html(
    G: "object",
    pos: dict[str, tuple[float, float]],
    bc: dict[str, float],
    cycle_nodes: set[str],
    cycle_edges: set[tuple[str, str]],
    node_colors: dict[str, str],
    html_path: Path,
) -> str:
    """
    Экспортирует интерактивный граф синергий в HTML: использует pyvis (если установлен),
    иначе формирует автономный интерактивный HTML/SVG-файл с подсветкой циклов (#E63946).
    """
    try:
        from pyvis.network import Network  # type: ignore[import-not-found]

        net = Network(height="720px", width="100%", directed=True, bgcolor="#0f172a", font_color="#f8fafc")
        for node in G.nodes():  # type: ignore[attr-defined]
            is_cyc = node in cycle_nodes
            score = bc.get(node, 0.0)
            net.add_node(
                str(node),
                label=str(node),
                title=f"{node} | Betweenness: {score:.3f}" + (" | [CYCLE]" if is_cyc else ""),
                size=18 + int(score * 32),
                color={
                    "background": "#FADBD8" if is_cyc else node_colors.get(node, "#A8DADC"),
                    "border": "#E63946" if is_cyc else "#1D3557",
                },
                borderWidth=4 if is_cyc else 1.5,
            )
        for u, v, data in G.edges(data=True):  # type: ignore[attr-defined]
            w = int(data.get("weight", 1))
            is_cyc = (u, v) in cycle_edges
            net.add_edge(
                str(u),
                str(v),
                value=w,
                title=f"{u} -> {v} (вес: {w})",
                label=str(w),
                color="#E63946" if is_cyc else "#94a3b8",
                width=4 if is_cyc else 1.5,
            )
        net.write_html(str(html_path), notebook=False)
        return str(html_path)
    except Exception:
        pass

    # Автономный интерактивный HTML/SVG-отчёт (без внешних CDN-зависимостей)
    import html as html_lib

    width, height = 980, 680
    margin = 95
    xs = [float(p[0]) for p in pos.values()] or [0.0]
    ys = [float(p[1]) for p in pos.values()] or [0.0]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(1e-6, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)

    coords: dict[str, tuple[float, float]] = {}
    for node, (x, y) in pos.items():
        sx = margin + ((float(x) - min_x) / span_x) * (width - 2 * margin)
        sy = margin + ((float(y) - min_y) / span_y) * (height - 2 * margin)
        coords[str(node)] = (sx, sy)

    edges_list = list(G.edges(data=True))  # type: ignore[attr-defined]
    max_w = max((int(d.get("weight", 1)) for _, _, d in edges_list), default=1)

    svg_edges: list[str] = []
    for u, v, data in edges_list:
        w = int(data.get("weight", 1))
        x1, y1 = coords[str(u)]
        x2, y2 = coords[str(v)]
        dx, dy = x2 - x1, y2 - y1
        dist = max(1.0, math.hypot(dx, dy))
        # Кривая Безье для разделения встречных рёбер A->B и B->A
        mx, my = (x1 + x2) / 2.0 - dy * 0.14, (y1 + y2) / 2.0 + dx * 0.14
        is_cyc = (u, v) in cycle_edges
        stroke = "#E63946" if is_cyc else "#64748b"
        sw = (2.8 + (w / max_w) * 4.2) if is_cyc else (1.2 + (w / max_w) * 2.5)
        marker = "url(#arrow-red)" if is_cyc else "url(#arrow-gray)"
        u_esc = html_lib.escape(str(u))
        v_esc = html_lib.escape(str(v))
        svg_edges.append(
            f'<g class="edge" data-src="{u_esc}" data-dst="{v_esc}">'
            f'<path d="M {x1:.1f} {y1:.1f} Q {mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{sw:.2f}" stroke-opacity="0.85" '
            f'marker-end="{marker}"><title>{u_esc} -> {v_esc} (вес: {w})</title></path>'
            f'<text x="{mx:.1f}" y="{my:.1f}" fill="{stroke}" font-size="11" '
            f'font-weight="bold" text-anchor="middle">{w}</text></g>'
        )

    svg_nodes: list[str] = []
    for node in G.nodes():  # type: ignore[attr-defined]
        nx_c, ny_c = coords[str(node)]
        score = float(bc.get(node, 0.0))
        is_cyc = node in cycle_nodes
        radius = 20.0 + score * 22.0
        fill = "#FADBD8" if is_cyc else node_colors.get(node, "#A8DADC")
        border = "#E63946" if is_cyc else "#1e293b"
        bw = 4.0 if is_cyc else 1.8
        n_esc = html_lib.escape(str(node))
        badge = " [CYCLE]" if is_cyc else ""
        svg_nodes.append(
            f'<g class="node" data-name="{n_esc}" data-bc="{score:.3f}" data-cycle="{"1" if is_cyc else "0"}">'
            f'<circle cx="{nx_c:.1f}" cy="{ny_c:.1f}" r="{radius:.1f}" fill="{fill}" '
            f'stroke="{border}" stroke-width="{bw:.1f}">'
            f'<title>{n_esc} | Betweenness: {score:.3f}{badge}</title></circle>'
            f'<text x="{nx_c:.1f}" y="{ny_c + radius + 15:.1f}" fill="#f8fafc" font-size="12" '
            f'font-weight="bold" text-anchor="middle">{n_esc}</text></g>'
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8" />
<title>ARES — Интерактивный граф синергий навыков</title>
<style>
  body {{ margin: 0; font-family: 'Segoe UI', sans-serif; background: #0f172a; color: #f8fafc; }}
  header {{ padding: 14px 24px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; }}
  h1 {{ margin: 0; font-size: 18px; }}
  .legend {{ font-size: 12px; display: flex; gap: 16px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
  .wrap {{ display: flex; gap: 16px; padding: 16px 24px; }}
  svg {{ background: #111827; border: 1px solid #334155; border-radius: 10px; flex: 1; }}
  .panel {{ width: 280px; background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; font-size: 13px; }}
  .node {{ cursor: pointer; }}
  .dim {{ opacity: 0.18; }}
</style>
</head>
<body>
<header>
  <h1>ARES — Граф синергий и переходов между навыками</h1>
  <div class="legend">
    <span><i class="dot" style="background:#E63946"></i>Абьюз-цикл (#E63946)</span>
    <span><i class="dot" style="background:#2A9D8F"></i>Физ. навык</span>
    <span><i class="dot" style="background:#6C8AE4"></i>Маг. навык</span>
    <span><i class="dot" style="background:#F4A261"></i>Расходник [ITEM]</span>
  </div>
</header>
<div class="wrap">
  <svg viewBox="0 0 {width} {height}" width="100%" height="680">
    <defs>
      <marker id="arrow-red" viewBox="0 0 10 10" refX="18" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="#E63946" />
      </marker>
      <marker id="arrow-gray" viewBox="0 0 10 10" refX="18" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="#64748b" />
      </marker>
    </defs>
    {"".join(svg_edges)}
    {"".join(svg_nodes)}
  </svg>
  <aside class="panel" id="info">
    <strong>Инспектор узла</strong>
    <p style="color:#94a3b8">Нажмите на узел графа, чтобы подсветить входящие и исходящие переходы.</p>
  </aside>
</div>
<script>
  const nodes = document.querySelectorAll('.node');
  const edges = document.querySelectorAll('.edge');
  const info = document.getElementById('info');
  nodes.forEach(n => {{
    n.addEventListener('click', () => {{
      const name = n.dataset.name;
      const bc = n.dataset.bc;
      const isCycle = n.dataset.cycle === '1';
      let outList = [], inList = [];
      edges.forEach(e => {{
        const match = e.dataset.src === name || e.dataset.dst === name;
        e.classList.toggle('dim', !match);
        if (e.dataset.src === name) outList.push(e.dataset.dst);
        if (e.dataset.dst === name) inList.push(e.dataset.src);
      }});
      info.innerHTML = '<strong>' + name + '</strong>' +
        '<p>Betweenness Centrality: <b>' + bc + '</b></p>' +
        '<p>Статус: ' + (isCycle ? '<span style="color:#E63946"><b>[ABUSE_CYCLE]</b></span>' : 'OK') + '</p>' +
        '<p>Исходящие: ' + (outList.join(', ') || '—') + '</p>' +
        '<p>Входящие: ' + (inList.join(', ') || '—') + '</p>';
    }});
  }});
</script>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")
    return str(html_path)


def export_synergy_graph(
    graph_data: dict[tuple[str, str], int],
    reports_dir: str = "reports",
    synergy_cycles: list[tuple[list[str], int]] | None = None,
    skill_types: dict[str, str] | None = None,
) -> str:
    """
    Создаёт визуальный граф синергий (reports/synergy_graph.png) и интерактивную
    версию (reports/synergy_graph.html) с выделением абьюз-циклов красным цветом (#E63946).
    """
    import networkx as nx
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "synergy_graph.png"
    html_path = out_dir / "synergy_graph.html"

    if not graph_data:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, "Нет данных о переходах", ha="center", va="center")
        ax.axis("off")
        plt.savefig(out_path)
        plt.close()
        html_path.write_text(
            "<!DOCTYPE html><html lang='ru'><meta charset='utf-8'><body><p>Нет данных о переходах</p></body></html>",
            encoding="utf-8",
        )
        return str(out_path)

    G = nx.DiGraph()
    for (u, v), weight in graph_data.items():
        if weight > 0:
            G.add_edge(u, v, weight=weight)

    if len(G.nodes) == 0:
        return str(out_path)

    # Извлекаем узлы и рёбра, входящие в обнаруженные абьюз-циклы
    cycle_nodes: set[str] = set()
    cycle_edges: set[tuple[str, str]] = set()
    for chain, _min_w in (synergy_cycles or []):
        for idx in range(len(chain) - 1):
            u, v = chain[idx], chain[idx + 1]
            cycle_nodes.add(u)
            cycle_nodes.add(v)
            cycle_edges.add((u, v))

    # Вычисляем betweenness centrality для масштабирования узлов
    try:
        distance_dict = {(u, v): 1.0 / d["weight"] for u, v, d in G.edges(data=True)}
        nx.set_edge_attributes(G, distance_dict, "distance")
        bc = nx.betweenness_centrality(G, weight="distance")
    except Exception:
        bc = {node: 0.1 for node in G.nodes}

    stypes = skill_types or {}
    node_fill_map: dict[str, str] = {}
    for node in G.nodes:
        s_name = str(node)
        if s_name.startswith("[ITEM]"):
            node_fill_map[node] = "#F4A261"
        elif stypes.get(s_name) == "Маг.":
            node_fill_map[node] = "#6C8AE4"
        elif stypes.get(s_name) == "Физ.":
            node_fill_map[node] = "#2A9D8F"
        else:
            node_fill_map[node] = "#A8DADC"

    node_list = list(G.nodes)
    node_sizes = [2200 + (bc.get(node, 0.0) * 5200) for node in node_list]
    node_colors = ["#FADBD8" if node in cycle_nodes else node_fill_map[node] for node in node_list]
    node_edge_colors = ["#E63946" if node in cycle_nodes else "#1D3557" for node in node_list]
    node_linewidths = [3.5 if node in cycle_nodes else 1.4 for node in node_list]

    all_edges = list(G.edges(data=True))
    weights = [d["weight"] for _, _, d in all_edges]
    max_weight = max(weights) if weights else 1

    normal_edges = [(u, v, d) for u, v, d in all_edges if (u, v) not in cycle_edges]
    abuse_edges = [(u, v, d) for u, v, d in all_edges if (u, v) in cycle_edges]

    plt.figure(figsize=(13, 10))
    pos = nx.spring_layout(G, k=1.6, iterations=60, seed=42)

    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=node_list,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors=node_edge_colors,
        linewidths=node_linewidths,
        alpha=0.95,
    )

    if normal_edges:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[(u, v) for u, v, _ in normal_edges],
            width=[1.0 + (d["weight"] / max_weight) * 3.0 for _, _, d in normal_edges],
            arrowsize=18,
            edge_color="#6C757D",
            alpha=0.65,
            connectionstyle="arc3,rad=0.12",
        )

    if abuse_edges:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[(u, v) for u, v, _ in abuse_edges],
            width=[2.8 + (d["weight"] / max_weight) * 4.8 for _, _, d in abuse_edges],
            arrowsize=24,
            edge_color="#E63946",
            alpha=0.95,
            connectionstyle="arc3,rad=0.12",
        )

    nx.draw_networkx_labels(G, pos, font_size=9, font_family="sans-serif", font_weight="bold")
    edge_labels = {(u, v): d["weight"] for u, v, d in all_edges}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8, label_pos=0.3)

    legend_handles = [
        Line2D([0], [0], color="#E63946", lw=3.5, label="Абьюз-цикл (#E63946)"),
        Patch(facecolor="#2A9D8F", edgecolor="#1D3557", label="Физ. навык"),
        Patch(facecolor="#6C8AE4", edgecolor="#1D3557", label="Маг. навык"),
        Patch(facecolor="#F4A261", edgecolor="#1D3557", label="Расходник [ITEM]"),
    ]
    plt.legend(handles=legend_handles, loc="upper left", frameon=True, fontsize=9)
    plt.title("Граф синергий навыков (частота переходов и абьюз-циклы)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    # Сохраняем интерактивный HTML-граф
    _write_synergy_html(G, pos, bc, cycle_nodes, cycle_edges, node_fill_map, html_path)

    return str(out_path)


def export_transition_heatmap(
    transition_counts: dict[tuple[str, str], int],
    path: str = "reports/transition_heatmap.png",
    top_k: int = 12,
) -> str:
    """
    Сохраняет тепловую карту частот переходов (A -> B) между Топ-12 способностями.
    """
    import numpy as np

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not transition_counts:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, "Нет данных о переходах между способностями", ha="center", va="center")
        ax.axis("off")
        plt.savefig(out_path, dpi=200)
        plt.close()
        return str(out_path)

    activity: dict[str, int] = {}
    for (u, v), cnt in transition_counts.items():
        if cnt <= 0:
            continue
        activity[u] = activity.get(u, 0) + int(cnt)
        activity[v] = activity.get(v, 0) + int(cnt)

    top_nodes = [
        name for name, _ in sorted(activity.items(), key=lambda item: item[1], reverse=True)[:top_k]
    ]
    n = len(top_nodes)
    if n == 0:
        return str(out_path)

    matrix = np.zeros((n, n), dtype=int)
    for i, u in enumerate(top_nodes):
        for j, v in enumerate(top_nodes):
            matrix[i, j] = int(transition_counts.get((u, v), 0))

    fig_w = max(8.0, n * 0.85 + 3.0)
    fig_h = max(6.5, n * 0.72 + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    cax = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    fig.colorbar(cax, label="Число переходов (A -> B)")

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(top_nodes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(top_nodes, fontsize=8)
    ax.set_xlabel("Следующее действие (B)")
    ax.set_ylabel("Исходное действие (A)")

    max_val = int(matrix.max()) if matrix.size else 1
    for i in range(n):
        for j in range(n):
            val = int(matrix[i, j])
            if val > 0:
                txt_color = "white" if val > max_val * 0.55 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=txt_color, fontsize=8, fontweight="bold")

    ax.set_title(f"Тепловая карта частот переходов между способностями (Топ-{n})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    return str(out_path)

def export_tournament_heatmap(
    matrix_data: list[list[float]],
    archetype_names: list[str],
    reports_dir: str = "reports",
    metadata: dict | None = None,
) -> str:
    """
    Строит 2D тепловую карту Win Rate (colormap RdYlGn) с аннотацией процентов
    и сохраняет отчёт в matchup_matrix.png и tournament_report.json с метаданными пресета.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path
    import json

    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = metadata or {}
    report_payload: dict = {
        "preset_name": meta.get("preset_name", "Unknown Preset"),
        "max_actions_per_turn": meta.get("max_actions_per_turn", 1),
        "resource_pools": meta.get("resource_pools", []),
        "archetypes": archetype_names,
        "matrix": matrix_data,
    }
    for extra_key in (
        "is_stochastic",
        "meta_variance",
        "meta_entropy",
        "avg_winrates",
        "avg_ttk",
        "ttk_matrix",
        "nash_equilibrium",
    ):
        if extra_key in meta:
            report_payload[extra_key] = meta[extra_key]

    json_path = out_dir / "tournament_report.json"
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(report_payload, jf, indent=4, ensure_ascii=False)

    out_path = out_dir / "matchup_matrix.png"

    n = len(archetype_names)
    matrix = np.array(matrix_data, dtype=float)

    fig_w = max(8.0, n * 1.3 + 2.5)
    fig_h = max(6.0, n * 1.0 + 1.8)
    cell_font = 8 if n >= 7 else 10
    tick_font = 8 if n >= 7 else 10

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    cax = ax.matshow(matrix, cmap="RdYlGn", vmin=0, vmax=100)
    fig.colorbar(cax, label="Win Rate (%)")

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(archetype_names, rotation=45, ha="left", fontsize=tick_font)
    ax.set_yticklabels(archetype_names, fontsize=tick_font)

    for i in range(n):
        for j in range(n):
            val = matrix[i, j]
            color = "black" if 30 < val < 70 else "white"
            ax.text(
                j,
                i,
                f"{val:.1f}%",
                ha="center",
                va="center",
                color=color,
                fontweight="bold",
                fontsize=cell_font,
            )

    preset_title = meta.get("preset_name")
    max_ap = meta.get("max_actions_per_turn", 1)
    title_str = "Турнирная матрица Win Rate"
    if preset_title:
        title_str += f" — {preset_title}"
    if max_ap > 1:
        title_str += f" (ОД/ход: {max_ap})"
    plt.title(title_str, pad=20)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    return str(out_path)
