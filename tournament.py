import math
from collections import defaultdict
from rich.console import Console

from models import Actor, CombatConfig
from rules_manager import RulesPreset
from ares_core import train_agent, evaluate_agent

console = Console()

def run_round_robin_tournament(archetypes: list[Actor], config: CombatConfig, n_episodes: int = 100) -> dict:
    """
    Simulates battles between all pairs (Archetype A vs Archetype B, including mirror A vs A).
    Calculates pairwise Win Rate matrix.
    Computes Meta-Game Entropy and Nash Equilibrium / Winrate Variance across archetypes.
    """
    n = len(archetypes)
    matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    
    # Fast evaluation loop
    for i, p1 in enumerate(archetypes):
        for j, p2 in enumerate(archetypes):
            console.print(f"\\n[cyan]Матч: {p1.name} (Агент) VS {p2.name} (Бот)[/cyan]")
            
            preset = RulesPreset(
                name="temp",
                player=p1,
                enemy=p2,
                combat_config=config,
                skills=[],
                enemies_pool=[p2]
            )
            
            # 1. Train agent P1 specifically against P2 (fast 5000 steps)
            model = train_agent(
                preset=preset,
                total_timesteps=5000,
            )
            
            # 2. Evaluate P1 against Greedy P2
            eval_res = evaluate_agent(
                model=model,
                preset=preset,
                n_episodes=n_episodes
            )
            
            wr = eval_res["greedy"]["win_rate"]
            matrix[i][j] = wr
            console.print(f"[green]Win Rate {p1.name}: {wr:.1f}%[/green]")
            
    # Calculate Meta-Game Entropy
    # Simplified calculation: variance of winrates against all opponents
    avg_winrates = []
    for i in range(n):
        avg_wr = sum(matrix[i]) / n
        avg_winrates.append(avg_wr)
        
    global_avg = sum(avg_winrates) / n
    variance = sum((wr - global_avg) ** 2 for wr in avg_winrates) / n
    
    # Entropy based on pick rate assuming proportional to average winrate
    probs = [wr / (sum(avg_winrates) + 1e-9) for wr in avg_winrates]
    entropy = -sum(p * math.log2(p) if p > 0 else 0 for p in probs)
    
    return {
        "matrix": matrix,
        "archetype_names": [a.name for a in archetypes],
        "meta_variance": variance,
        "meta_entropy": entropy,
        "avg_winrates": avg_winrates
    }
