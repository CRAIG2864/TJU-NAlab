import math
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import gridspec

plt.style.use('seaborn-v0_8-paper')
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['axes.linewidth'] = 1.2
matplotlib.rcParams['grid.alpha'] = 0.3
matplotlib.rcParams['grid.linestyle'] = '--'
matplotlib.rcParams['legend.framealpha'] = 0.9
matplotlib.rcParams['legend.edgecolor'] = 'black'
matplotlib.rcParams['legend.fancybox'] = False

COLORS = {
    'trap': '#2E86AB',
    'simp': '#A23B72', 
    'romb': '#F18F01',
    'exact': '#06A77D',
    'epsilon': '#C73E1D'
}

MARKERS = {
    'trap': 'o',
    'simp': 's',
    'romb': '^'
}


def f(x):
    if x <= 0:
        raise ValueError("x must be positive")
    return math.sqrt(x) * math.log(x)


def analytical_integral(a, b):
    def F(x):
        return (2/9) * x**1.5 * (3*math.log(x) - 2)
    return F(b) - F(a)


def composite_trapezoidal(f, a, b, n):
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n):
        s += 2 * f(a + i * h)
    return h * s / 2


def composite_simpson(f, a, b, n):
    if n % 2 != 0:
        n += 1
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n, 2):
        s += 4 * f(a + i * h)
    for i in range(2, n, 2):
        s += 2 * f(a + i * h)
    return h * s / 3


def romberg(f, a, b, epsilon, max_k=20):
    R = [[0] * (max_k + 1) for _ in range(max_k + 1)]
    R[0][0] = (b - a) * (f(a) + f(b)) / 2
    
    divisions = []
    values = []
    
    for k in range(1, max_k + 1):
        n = 2 ** k
        h = (b - a) / n
        
        s = 0
        for i in range(1, n, 2):
            s += f(a + i * h)
        R[k][0] = R[k-1][0] / 2 + h * s
        
        for m in range(1, k + 1):
            R[k][m] = (4**m * R[k][m-1] - R[k-1][m-1]) / (4**m - 1)
        
        divisions.append(k)
        values.append(R[k][k])
        
        if k > 0 and abs(R[k][k] - R[k-1][k-1]) < epsilon:
            return R[k][k], k, h, divisions, values
    
    return R[max_k][max_k], max_k, (b - a) / (2**max_k), divisions, values


def adaptive_integration(method, f, a, b, epsilon, max_iterations=25):
    divisions = []
    values = []
    errors = []
    
    prev_value = None
    k = 1 if method == 'simpson' else 0
    
    while k < max_iterations:
        n = 2 ** k
        h = (b - a) / n
        
        if method == 'trapezoidal':
            current_value = composite_trapezoidal(f, a, b, n)
        elif method == 'simpson':
            current_value = composite_simpson(f, a, b, n)
        
        divisions.append(k)
        values.append(current_value)
        
        if prev_value is not None:
            error = abs(current_value - prev_value)
            errors.append(error)
            if error < epsilon:
                return current_value, k, h, divisions, values, errors
        
        prev_value = current_value
        k += 1
    
    return current_value, k - 1, h, divisions, values, errors


def run_experiment(a, b, epsilon):
    print(f"\n{'='*80}")
    print(f"积分区间: [{a}, {b}], 精度要求: ε = {epsilon}")
    print(f"{'='*80}")
    
    exact = analytical_integral(a, b)
    print(f"解析解: {exact:.15f}")
    
    trap_result, trap_k, trap_h, trap_divs, trap_vals, trap_errs = adaptive_integration('trapezoidal', f, a, b, epsilon)
    simp_result, simp_k, simp_h, simp_divs, simp_vals, simp_errs = adaptive_integration('simpson', f, a, b, epsilon)
    romb_result, romb_k, romb_h, romb_divs, romb_vals = romberg(f, a, b, epsilon)
    
    print(f"\n复化梯形公式:")
    print(f"  积分值: {trap_result:.15f}")
    print(f"  误差: {abs(trap_result - exact):.2e}")
    print(f"  划分次数: {trap_k}")
    print(f"  步长 h: {trap_h:.6e}")
    print(f"  区间数 n: {2**trap_k}")
    
    print(f"\n复化辛普森公式:")
    print(f"  积分值: {simp_result:.15f}")
    print(f"  误差: {abs(simp_result - exact):.2e}")
    print(f"  划分次数: {simp_k}")
    print(f"  步长 h: {simp_h:.6e}")
    print(f"  区间数 n: {2**simp_k}")
    
    print(f"\n龙贝格算法:")
    print(f"  积分值: {romb_result:.15f}")
    print(f"  误差: {abs(romb_result - exact):.2e}")
    print(f"  划分次数: {romb_k}")
    print(f"  步长 h: {romb_h:.6e}")
    print(f"  区间数 n: {2**romb_k}")
    
    return {
        'a': a, 'b': b, 'epsilon': epsilon, 'exact': exact,
        'trap': {'result': trap_result, 'k': trap_k, 'h': trap_h, 'divs': trap_divs, 'vals': trap_vals, 'errs': trap_errs},
        'simp': {'result': simp_result, 'k': simp_k, 'h': simp_h, 'divs': simp_divs, 'vals': simp_vals, 'errs': simp_errs},
        'romb': {'result': romb_result, 'k': romb_k, 'h': romb_h, 'divs': romb_divs, 'vals': romb_vals}
    }


def create_convergence_plots(experiments):
    n_exp = len(experiments)
    fig = plt.figure(figsize=(20, 5*n_exp))
    gs = gridspec.GridSpec(n_exp, 3, figure=fig, hspace=0.35, wspace=0.3,
                          left=0.06, right=0.98, top=0.96, bottom=0.06)
    
    for idx, exp in enumerate(experiments):
        ax1 = fig.add_subplot(gs[idx, 0])
        n_vals = [2**d for d in exp['trap']['divs']]
        trap_errs = [abs(v - exp['exact']) for v in exp['trap']['vals']]
        simp_errs = [abs(v - exp['exact']) for v in exp['simp']['vals']]
        romb_errs = [abs(v - exp['exact']) for v in exp['romb']['vals']]
        
        ax1.loglog(n_vals, trap_errs, marker=MARKERS['trap'], color=COLORS['trap'],
                   label='Trapezoidal', linewidth=2.5, markersize=8, markeredgecolor='white', markeredgewidth=1)
        ax1.loglog([2**d for d in exp['simp']['divs']], simp_errs, marker=MARKERS['simp'], 
                   color=COLORS['simp'], label='Simpson', linewidth=2.5, markersize=8, 
                   markeredgecolor='white', markeredgewidth=1)
        ax1.loglog([2**d for d in exp['romb']['divs']], romb_errs, marker=MARKERS['romb'], 
                   color=COLORS['romb'], label='Romberg', linewidth=2.5, markersize=8,
                   markeredgecolor='white', markeredgewidth=1)
        ax1.axhline(y=exp['epsilon'], color=COLORS['epsilon'], linestyle='--', 
                   linewidth=2, label=r'$\varepsilon=$'+f"{exp['epsilon']:.0e}", alpha=0.8)
        
        ax1.set_xlabel(r'Number of Subintervals $n$', fontsize=13, fontweight='medium')
        ax1.set_ylabel(r'Absolute Error $|I_n - I_{exact}|$', fontsize=13, fontweight='medium')
        ax1.set_title(f'({"abcdefgh"[idx]}) Convergence Curve: $[{exp["a"]}, {exp["b"]}]$, '+
                     r'$\varepsilon=$'+f'{exp["epsilon"]:.0e}', fontsize=14, fontweight='bold', pad=12)
        ax1.legend(loc='best', fontsize=11, frameon=True)
        ax1.grid(True, which='both', alpha=0.25, linestyle=':')
        ax1.tick_params(labelsize=11)
        
        ax2 = fig.add_subplot(gs[idx, 1])
        ax2.semilogx(n_vals, exp['trap']['vals'], marker=MARKERS['trap'], 
                    color=COLORS['trap'], label='Trapezoidal', linewidth=2.5, 
                    markersize=8, markeredgecolor='white', markeredgewidth=1)
        ax2.semilogx([2**d for d in exp['simp']['divs']], exp['simp']['vals'], 
                    marker=MARKERS['simp'], color=COLORS['simp'], label='Simpson', 
                    linewidth=2.5, markersize=8, markeredgecolor='white', markeredgewidth=1)
        ax2.semilogx([2**d for d in exp['romb']['divs']], exp['romb']['vals'], 
                    marker=MARKERS['romb'], color=COLORS['romb'], label='Romberg', 
                    linewidth=2.5, markersize=8, markeredgecolor='white', markeredgewidth=1)
        ax2.axhline(y=exp['exact'], color=COLORS['exact'], linestyle='-', 
                   linewidth=2.5, label='Analytical Solution', alpha=0.9)
        
        ax2.set_xlabel(r'Number of Subintervals $n$', fontsize=13, fontweight='medium')
        ax2.set_ylabel(r'Integral Value $I_n$', fontsize=13, fontweight='medium')
        ax2.set_title(f'({"abcdefgh"[idx]}) Value Convergence', fontsize=14, fontweight='bold', pad=12)
        ax2.legend(loc='best', fontsize=11, frameon=True)
        ax2.grid(True, which='both', alpha=0.25, linestyle=':')
        ax2.tick_params(labelsize=11)
        
        ax3 = fig.add_subplot(gs[idx, 2])
        methods = ['Trapezoidal', 'Simpson', 'Romberg']
        divisions = [exp['trap']['k'], exp['simp']['k'], exp['romb']['k']]
        colors_bar = [COLORS['trap'], COLORS['simp'], COLORS['romb']]
        
        bars = ax3.bar(methods, divisions, color=colors_bar, alpha=0.85, 
                      edgecolor='black', linewidth=1.8, width=0.6)
        ax3.set_ylabel('Number of Bisections', fontsize=13, fontweight='medium')
        ax3.set_title(f'({"abcdefgh"[idx]}) Computational Efficiency', fontsize=14, fontweight='bold', pad=12)
        ax3.grid(True, alpha=0.25, axis='y', linestyle=':')
        ax3.tick_params(labelsize=11)
        
        for bar, div in zip(bars, divisions):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.3,
                    f'k={div}\n'+r'$n=2^{'+f'{div}'+r'}$', 
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax3.set_ylim(0, max(divisions) * 1.2)
    
    plt.savefig('fig1_convergence_analysis.png', dpi=600, bbox_inches='tight', facecolor='white')
    print("\nFigure 1 saved: fig1_convergence_analysis.png")


def create_comprehensive_analysis(experiments):
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.32, wspace=0.28,
                          left=0.07, right=0.97, top=0.94, bottom=0.07)
    
    ax1 = fig.add_subplot(gs[0, 0])
    x_vals = [i/2000 for i in range(int(experiments[0]['a']*2000)+1, int(experiments[0]['b']*2000)+1)]
    y_vals = [f(x) for x in x_vals]
    ax1.plot(x_vals, y_vals, color='#1a535c', linewidth=3)
    ax1.fill_between(x_vals, 0, y_vals, alpha=0.25, color='#4ecdc4')
    ax1.set_xlabel(r'$x$', fontsize=14, fontweight='medium')
    ax1.set_ylabel(r'$f(x) = \sqrt{x} \cdot \ln(x)$', fontsize=14, fontweight='medium')
    ax1.set_title(r'(a) Integrand Function $f(x) = x^{0.5} \ln(x)$', 
                 fontsize=15, fontweight='bold', pad=12)
    ax1.grid(True, alpha=0.25, linestyle=':')
    ax1.axhline(y=0, color='k', linewidth=1.2)
    ax1.tick_params(labelsize=12)
    
    ax2 = fig.add_subplot(gs[0, 1])
    epsilons = [exp['epsilon'] for exp in experiments]
    trap_ks = [exp['trap']['k'] for exp in experiments]
    simp_ks = [exp['simp']['k'] for exp in experiments]
    romb_ks = [exp['romb']['k'] for exp in experiments]
    
    x_pos = range(len(epsilons))
    eps_labels = [f"{eps:.0e}" for eps in epsilons]
    
    ax2.plot(x_pos, trap_ks, marker=MARKERS['trap'], color=COLORS['trap'], 
            label='Trapezoidal', linewidth=2.5, markersize=10, 
            markeredgecolor='white', markeredgewidth=1.5)
    ax2.plot(x_pos, simp_ks, marker=MARKERS['simp'], color=COLORS['simp'],
            label='Simpson', linewidth=2.5, markersize=10,
            markeredgecolor='white', markeredgewidth=1.5)
    ax2.plot(x_pos, romb_ks, marker=MARKERS['romb'], color=COLORS['romb'],
            label='Romberg', linewidth=2.5, markersize=10,
            markeredgecolor='white', markeredgewidth=1.5)
    
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(eps_labels, rotation=35, ha='right')
    ax2.set_xlabel(r'Tolerance $\varepsilon$', fontsize=14, fontweight='medium')
    ax2.set_ylabel('Number of Bisections', fontsize=14, fontweight='medium')
    ax2.set_title('(b) Bisection Count vs. Tolerance', fontsize=15, fontweight='bold', pad=12)
    ax2.legend(loc='best', fontsize=12, frameon=True)
    ax2.grid(True, alpha=0.25, linestyle=':')
    ax2.tick_params(labelsize=12)
    
    ax3 = fig.add_subplot(gs[0, 2])
    trap_actual_errs = [abs(exp['trap']['result'] - exp['exact']) for exp in experiments]
    simp_actual_errs = [abs(exp['simp']['result'] - exp['exact']) for exp in experiments]
    romb_actual_errs = [abs(exp['romb']['result'] - exp['exact']) for exp in experiments]
    
    ax3.semilogy(x_pos, trap_actual_errs, marker=MARKERS['trap'], color=COLORS['trap'],
                label='Trapezoidal', linewidth=2.5, markersize=10,
                markeredgecolor='white', markeredgewidth=1.5)
    ax3.semilogy(x_pos, simp_actual_errs, marker=MARKERS['simp'], color=COLORS['simp'],
                label='Simpson', linewidth=2.5, markersize=10,
                markeredgecolor='white', markeredgewidth=1.5)
    ax3.semilogy(x_pos, romb_actual_errs, marker=MARKERS['romb'], color=COLORS['romb'],
                label='Romberg', linewidth=2.5, markersize=10,
                markeredgecolor='white', markeredgewidth=1.5)
    
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(eps_labels, rotation=35, ha='right')
    ax3.set_xlabel(r'Tolerance $\varepsilon$', fontsize=14, fontweight='medium')
    ax3.set_ylabel(r'Actual Error $|I - I_{exact}|$', fontsize=14, fontweight='medium')
    ax3.set_title('(c) Achieved Accuracy', fontsize=15, fontweight='bold', pad=12)
    ax3.legend(loc='best', fontsize=12, frameon=True)
    ax3.grid(True, which='both', alpha=0.25, linestyle=':')
    ax3.tick_params(labelsize=12)
    
    ax4 = fig.add_subplot(gs[1, :2])
    width = 0.25
    x_pos_bar = range(len(experiments))
    
    bars1 = ax4.bar([i - width for i in x_pos_bar], trap_ks, width, 
                   label='Trapezoidal', alpha=0.85, color=COLORS['trap'], 
                   edgecolor='black', linewidth=1.5)
    bars2 = ax4.bar(x_pos_bar, simp_ks, width, label='Simpson', alpha=0.85, 
                   color=COLORS['simp'], edgecolor='black', linewidth=1.5)
    bars3 = ax4.bar([i + width for i in x_pos_bar], romb_ks, width, 
                   label='Romberg', alpha=0.85, color=COLORS['romb'], 
                   edgecolor='black', linewidth=1.5)
    
    ax4.set_xticks(x_pos_bar)
    exp_labels = [f"[{exp['a']},{exp['b']}]\n"+r'$\varepsilon=$'+f"{exp['epsilon']:.0e}" 
                 for exp in experiments]
    ax4.set_xticklabels(exp_labels, fontsize=11)
    ax4.set_ylabel('Number of Bisections', fontsize=14, fontweight='medium')
    ax4.set_title('(d) Comparative Efficiency Across Test Cases', fontsize=15, fontweight='bold', pad=12)
    ax4.legend(loc='best', fontsize=12, frameon=True, ncol=3)
    ax4.grid(True, alpha=0.25, axis='y', linestyle=':')
    ax4.tick_params(labelsize=12)
    
    ax5 = fig.add_subplot(gs[1, 2])
    avg_trap = sum(trap_ks) / len(trap_ks)
    avg_simp = sum(simp_ks) / len(simp_ks)
    avg_romb = sum(romb_ks) / len(romb_ks)
    
    methods = ['Trapezoidal', 'Simpson', 'Romberg']
    averages = [avg_trap, avg_simp, avg_romb]
    colors_avg = [COLORS['trap'], COLORS['simp'], COLORS['romb']]
    
    bars = ax5.barh(methods, averages, color=colors_avg, alpha=0.85, 
                   edgecolor='black', linewidth=1.8, height=0.6)
    ax5.set_xlabel('Average Bisections', fontsize=14, fontweight='medium')
    ax5.set_title('(e) Average Performance', fontsize=15, fontweight='bold', pad=12)
    ax5.grid(True, alpha=0.25, axis='x', linestyle=':')
    ax5.tick_params(labelsize=12)
    
    for bar, avg in zip(bars, averages):
        width_val = bar.get_width()
        ax5.text(width_val + 0.3, bar.get_y() + bar.get_height()/2.,
                f'{avg:.2f}', ha='left', va='center', fontsize=12, fontweight='bold')
    
    plt.savefig('fig2_comprehensive_analysis.png', dpi=600, bbox_inches='tight', facecolor='white')
    print("Figure 2 saved: fig2_comprehensive_analysis.png")


def create_convergence_order_analysis(experiments):
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.28,
                          left=0.07, right=0.97, top=0.94, bottom=0.07)
    
    for idx in range(min(6, len(experiments))):
        exp = experiments[idx]
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        
        trap_errs = [abs(v - exp['exact']) for v in exp['trap']['vals']]
        simp_errs = [abs(v - exp['exact']) for v in exp['simp']['vals']]
        romb_errs = [abs(v - exp['exact']) for v in exp['romb']['vals']]
        
        trap_rates = []
        simp_rates = []
        romb_rates = []
        
        for i in range(1, len(trap_errs)):
            if trap_errs[i] > 0 and trap_errs[i-1] / trap_errs[i] > 1:
                trap_rates.append(math.log(trap_errs[i-1] / trap_errs[i]) / math.log(2))
        
        for i in range(1, len(simp_errs)):
            if simp_errs[i] > 0 and simp_errs[i-1] / simp_errs[i] > 1:
                simp_rates.append(math.log(simp_errs[i-1] / simp_errs[i]) / math.log(2))
        
        for i in range(1, len(romb_errs)):
            if romb_errs[i] > 0 and romb_errs[i-1] / romb_errs[i] > 1:
                romb_rates.append(math.log(romb_errs[i-1] / romb_errs[i]) / math.log(2))
        
        if trap_rates:
            ax.plot(range(1, len(trap_rates)+1), trap_rates, marker=MARKERS['trap'], 
                   color=COLORS['trap'], label='Trapezoidal', linewidth=2.5, 
                   markersize=8, markeredgecolor='white', markeredgewidth=1)
        if simp_rates:
            ax.plot(range(1, len(simp_rates)+1), simp_rates, marker=MARKERS['simp'],
                   color=COLORS['simp'], label='Simpson', linewidth=2.5,
                   markersize=8, markeredgecolor='white', markeredgewidth=1)
        if romb_rates:
            ax.plot(range(1, len(romb_rates)+1), romb_rates, marker=MARKERS['romb'],
                   color=COLORS['romb'], label='Romberg', linewidth=2.5,
                   markersize=8, markeredgecolor='white', markeredgewidth=1)
        
        ax.axhline(y=2, color='#d62828', linestyle='--', linewidth=2, 
                  label=r'$\mathcal{O}(h^2)$', alpha=0.7)
        ax.axhline(y=4, color='#06A77D', linestyle='--', linewidth=2, 
                  label=r'$\mathcal{O}(h^4)$', alpha=0.7)
        
        ax.set_xlabel('Iteration Step', fontsize=13, fontweight='medium')
        ax.set_ylabel('Convergence Order', fontsize=13, fontweight='medium')
        ax.set_title(f'({"abcdef"[idx]}) $[{exp["a"]}, {exp["b"]}]$, '+
                    r'$\varepsilon=$'+f'{exp["epsilon"]:.0e}', 
                    fontsize=14, fontweight='bold', pad=12)
        ax.legend(loc='best', fontsize=10, frameon=True, ncol=2)
        ax.grid(True, alpha=0.25, linestyle=':')
        ax.tick_params(labelsize=11)
        ax.set_ylim(-1, max(6, ax.get_ylim()[1]))
    
    plt.savefig('fig3_convergence_order.png', dpi=600, bbox_inches='tight', facecolor='white')
    print("Figure 3 saved: fig3_convergence_order.png")


def visualize_all_experiments(experiments):
    create_convergence_plots(experiments)
    create_comprehensive_analysis(experiments)
    create_convergence_order_analysis(experiments)


if __name__ == "__main__":
    test_cases = [
        {'a': 0.1, 'b': 1.0, 'epsilon': 1e-6},
        {'a': 0.1, 'b': 1.0, 'epsilon': 1e-8},
        {'a': 0.1, 'b': 1.0, 'epsilon': 1e-10},
        {'a': 0.5, 'b': 2.0, 'epsilon': 1e-6},
        {'a': 0.5, 'b': 2.0, 'epsilon': 1e-8},
        {'a': 0.01, 'b': 1.0, 'epsilon': 1e-6},
        {'a': 0.01, 'b': 1.0, 'epsilon': 1e-9},
        {'a': 1.0, 'b': 5.0, 'epsilon': 1e-7},
    ]
    
    experiments = []
    for case in test_cases:
        result = run_experiment(case['a'], case['b'], case['epsilon'])
        experiments.append(result)
    
    visualize_all_experiments(experiments)
    
    print("\n" + "="*80)
    print("总结：龙贝格算法利用Richardson外推，收敛速度显著快于其他方法")
    print("="*80)

