"""
Visualization of SOR iteration results in publication-quality style
"""

import matplotlib.pyplot as plt
import matplotlib

# Publication-quality settings
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
matplotlib.rcParams['font.size'] = 10
matplotlib.rcParams['axes.linewidth'] = 1.2
matplotlib.rcParams['xtick.major.width'] = 1.2
matplotlib.rcParams['ytick.major.width'] = 1.2
matplotlib.rcParams['xtick.direction'] = 'in'
matplotlib.rcParams['ytick.direction'] = 'in'
matplotlib.rcParams['mathtext.fontset'] = 'dejavuserif'


def plot_omega_iterations():
    """Plot relaxation factor vs iterations in publication style"""
    
    # Read results file
    omegas = []
    iterations = []
    converged_list = []
    
    with open('omega_results.txt', 'r', encoding='utf-8') as f:
        next(f)
        for line in f:
            parts = line.strip().split(',')
            omega = float(parts[0])
            iters = int(parts[1])
            conv = bool(int(parts[2]))
            
            omegas.append(omega)
            iterations.append(iters)
            converged_list.append(conv)
    
    # Separate converged and diverged points
    omega_conv = [omegas[i] for i in range(len(omegas)) if converged_list[i]]
    iter_conv = [iterations[i] for i in range(len(omegas)) if converged_list[i]]
    
    omega_div = [omegas[i] for i in range(len(omegas)) if not converged_list[i]]
    iter_div = [iterations[i] for i in range(len(omegas)) if not converged_list[i]]
    
    # Find optimal value
    if omega_conv:
        min_idx = iter_conv.index(min(iter_conv))
        best_omega = omega_conv[min_idx]
        best_iters = iter_conv[min_idx]
    
    # Create figure with proper size for publication (single column: 3.5", double column: 7")
    fig, ax = plt.subplots(figsize=(7, 5))
    
    # Plot converged points with professional styling
    ax.plot(omega_conv, iter_conv, 'o-', color='#2E86AB', linewidth=1.5, 
            markersize=3, label='Converged', alpha=0.8, markerfacecolor='white',
            markeredgewidth=1.2)
    
    # Plot diverged points
    if omega_div:
        ax.scatter(omega_div, iter_div, c='#E63946', marker='x', s=80, 
                  linewidths=1.5, label='Diverged', zorder=5)
    
    # Mark optimal value
    ax.scatter([best_omega], [best_iters], c='#06A77D', marker='*', 
              s=200, label=f'Optimal ($\\omega$={best_omega:.2f}, $k$={best_iters})', 
              zorder=10, edgecolors='black', linewidths=1.0)
    
    # Add Gauss-Seidel reference line (ω=1)
    gs_omega = 1.0
    gs_iters = [iterations[i] for i in range(len(omegas)) 
                if abs(omegas[i] - gs_omega) < 0.01][0]
    ax.axvline(x=gs_omega, color='#6C757D', linestyle='--', linewidth=1.2, 
               label=f'Gauss-Seidel ($\\omega$=1.0)', alpha=0.7)
    
    # Axis labels and title
    ax.set_xlabel('Relaxation Factor $\\omega$', fontsize=12)
    ax.set_ylabel('Number of Iterations', fontsize=12)
    ax.set_title('Effect of Relaxation Factor on SOR Convergence', 
                fontsize=13, pad=12)
    
    # Grid with subtle styling
    ax.grid(True, alpha=0.25, linestyle=':', linewidth=0.8)
    
    # Legend with proper positioning
    ax.legend(fontsize=9, loc='upper left', framealpha=0.95, 
             edgecolor='gray', fancybox=False)
    
    # Log scale for better visualization
    ax.set_yscale('log')
    ax.set_ylabel('Number of Iterations (log scale)', fontsize=12)
    
    # Set axis limits with some padding
    ax.set_xlim([0, max(omegas) + 0.05])
    ax.set_ylim([min(iter_conv) * 0.5, max(iter_conv) * 2])
    
    # Add annotation for optimal point
    ax.annotate(f'$\\omega^*$ = {best_omega:.4f}\n$k$ = {best_iters}',
                xy=(best_omega, best_iters),
                xytext=(best_omega + 0.25, best_iters * 3),
                fontsize=9,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', 
                         alpha=0.8, edgecolor='gray', linewidth=0.8),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2',
                              color='black', lw=1.0))
    
    # Tight layout for better spacing
    plt.tight_layout()
    
    # Save with high DPI for publication
    plt.savefig('omega_analysis.png', dpi=600, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    
    print("Figures saved: omega_analysis.png (raster)")
    plt.close()


if __name__ == "__main__":
    plot_omega_iterations()
