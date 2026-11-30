import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.interpolate import interp1d

# ============================================================================
# 1. ТЕСТОВАЯ ЖЕСТКАЯ ЗАДАЧА: СИСТЕМА РОБЕРТСОНА
# ============================================================================

def robertson(t, y):
    """Жесткая система химических реакций Робертсона."""
    k1, k2, k3 = 0.04, 3e7, 1e4
    return np.array([
        -k1*y[0] + k3*y[1]*y[2],
         k1*y[0] - k2*y[1]**2 - k3*y[1]*y[2],
         k2*y[1]**2
    ])

def robertson_jacobian(t, y):
    """Матрица Якоби для задачи Робертсона."""
    k1, k2, k3 = 0.04, 3e7, 1e4
    return np.array([
        [-k1,           k3*y[2],              k3*y[1]],
        [k1,           -2*k2*y[1] - k3*y[2], -k3*y[1]],
        [0,             2*k2*y[1],            0]
    ])

# ============================================================================
# 2. НЕЯВНЫЙ МЕТОД ЭЙЛЕРА (своя реализация)
# ============================================================================

def implicit_euler(f, t_span, y0, h):
    """Неявный метод Эйлера (1-й порядок)."""
    t_values = np.arange(t_span[0], t_span[1] + h, h)
    n_steps = len(t_values)
    n_vars = len(y0)
    
    y_values = np.zeros((n_steps, n_vars))
    y_values[0] = y0
    y_curr = y0.copy()
    
    print(f"Интегрирование неявным методом Эйлера...")
    print(f"Шаг h = {h}, число шагов = {n_steps-1}")
    
    for i in range(n_steps - 1):
        t_n = t_values[i]
        t_next = t_values[i+1]
        
        def residual(y_next):
            return y_next - y_curr - h * f(t_next, y_next)
        
        y0_guess = y_curr + h * f(t_n, y_curr)
        sol = root(residual, y0_guess, method='hybr')
        
        if sol.success:
            y_curr = sol.x
        else:
            print(f"Предупреждение: Неявный Эйлер не сошелся на шаге {i+1}")
            y_curr = y0_guess
            
        y_values[i+1] = y_curr
        
    print("Интегрирование завершено!")
    return t_values, y_values

# ============================================================================
# 3. МЕТОД RADAU IIA (адаптивный шаг через scipy)
# ============================================================================

def radau_iia_adaptive(f, t_span, y0):
    """Метод Radau IIA с адаптивным шагом через scipy."""
    print(f"\nИнтегрирование методом Radau IIA (адаптивный шаг)...")
    
    sol = solve_ivp(f, t_span, y0, method='Radau', 
                    rtol=1e-10, atol=1e-12, dense_output=True)
    
    n_steps_radau = len(sol.t) - 1
    print(f"Radau IIA: {sol.nfev} вычислений функции, {n_steps_radau} шагов")
    return sol, n_steps_radau

# ============================================================================
# 4. ЯВНЫЙ МЕТОД RK4
# ============================================================================

def rk4_explicit(f, t_span, y0, h):
    """Явный метод Рунге-Кутты 4-го порядка."""
    t_values = np.arange(t_span[0], t_span[1] + h, h)
    n_steps = len(t_values)
    n_vars = len(y0)
    
    y_values = np.zeros((n_steps, n_vars))
    y_values[0] = y0
    y_curr = y0.copy()
    
    print(f"\nИнтегрирование явным методом RK4...")
    print(f"Шаг h = {h}, число шагов = {n_steps-1}")
    
    for i in range(n_steps - 1):
        t_n = t_values[i]
        k1 = f(t_n, y_curr)
        k2 = f(t_n + h/2, y_curr + h/2*k1)
        k3 = f(t_n + h/2, y_curr + h/2*k2)
        k4 = f(t_n + h, y_curr + h*k3)
        
        y_curr = y_curr + h/6*(k1 + 2*k2 + 2*k3 + k4)
        y_values[i+1] = y_curr
        
    print("Интегрирование завершено!")
    return t_values, y_values

# ============================================================================
# 5. АНАЛИЗ ЖЕСТКОСТИ
# ============================================================================

def analyze_stiffness(f, jac, t, y):
    """Вычисляет число жесткости системы."""
    J = jac(t, y)
    eigenvalues = np.linalg.eigvals(J)
    abs_eigenvalues = np.abs(eigenvalues)
    
    nonzero_eigenvalues = abs_eigenvalues[abs_eigenvalues > 1e-10]
    if len(nonzero_eigenvalues) == 0:
        return eigenvalues, 0.0
    
    stiffness_ratio = np.max(nonzero_eigenvalues) / np.min(nonzero_eigenvalues)
    return eigenvalues, stiffness_ratio

# ============================================================================
# 6. ВЫЧИСЛЕНИЕ ОШИБОК (с интерполяцией)
# ============================================================================

def compute_errors_interpolated(t_method, y_method, sol_ref):
    """Вычисляет ошибку метода относительно эталонного решения с интерполяцией."""
    y_ref_interp = np.zeros_like(y_method)
    for i, t in enumerate(t_method):
        y_ref_interp[i] = sol_ref.sol(t)
    
    errors = np.linalg.norm(y_method - y_ref_interp, axis=1)
    return errors, np.max(errors), np.mean(errors)

# ============================================================================
# 7. ГЛАВНАЯ ФУНКЦИЯ
# ============================================================================

def main():
    print("="*70)
    print("ЧИСЛЕННОЕ РЕШЕНИЕ ЖЕСТКИХ СИСТЕМ ОДУ")
    print("="*70)
    
    y0 = np.array([1.0, 0.0, 0.0])
    t_span = (0, 50)
    
    print("\nАнализ жесткости системы:")
    y_at_t1 = np.array([0.98, 0.0001, 0.02])
    eigenvalues, stiffness = analyze_stiffness(robertson, robertson_jacobian, 1, y_at_t1)
    print(f"Собственные значения: {eigenvalues}")
    print(f"Число жесткости: {stiffness:.2e}")
    print(f"Система {'ЖЕСТКАЯ' if stiffness > 100 else 'не жесткая'}")
    
    # Эталонное решение (очень высокая точность)
    print("\nВычисление эталонного решения...")
    sol_ref = solve_ivp(robertson, t_span, y0, method='Radau', 
                        rtol=1e-13, atol=1e-15, dense_output=True)
    
    # Решаем методами
    h_euler = 0.1
    t_euler, y_euler = implicit_euler(robertson, t_span, y0, h_euler)
    
    sol_radau, n_steps_radau = radau_iia_adaptive(robertson, t_span, y0)
    t_radau = sol_radau.t
    y_radau = sol_radau.y.T
    
    h_explicit = 0.0001
    t_rk4, y_rk4 = rk4_explicit(robertson, t_span, y0, h_explicit)
    
    # Вычисляем ошибки относительно эталона
    print("\nВычисление ошибок методов...")
    errors_euler, max_err_euler, avg_err_euler = compute_errors_interpolated(t_euler, y_euler, sol_ref)
    errors_radau, max_err_radau, avg_err_radau = compute_errors_interpolated(t_radau, y_radau, sol_ref)
    errors_rk4, max_err_rk4, avg_err_rk4 = compute_errors_interpolated(t_rk4, y_rk4, sol_ref)
    
    # ========================================================================
    # ОСНОВНАЯ ФИГУРА С 6 ГРАФИКАМИ
    # ========================================================================
    print("\nПостроение и сохранение графиков...")
    fig = plt.figure(figsize=(16, 12))
    
    # График 1: Radau IIA - все компоненты
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(t_radau, y_radau[:, 0], 'b-', linewidth=2, label='y₁ (медленная)')
    ax1.plot(t_radau, 1000*y_radau[:, 1], 'r-', linewidth=2, label='1000×y₂ (быстрая, масштабирована)')
    ax1.plot(t_radau, y_radau[:, 2], 'g-', linewidth=2, label='y₃ (накапливающая)')
    ax1.set_xlabel('Время t'); ax1.set_ylabel('y(t)')
    ax1.set_title('Radau IIA (адаптивный шаг)')
    ax1.legend(); ax1.grid(True); ax1.set_ylim([-0.1, 1.1])
    
    # График 2: Сравнение методов для y₁
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(t_euler, y_euler[:, 0], 'm-', linewidth=2, label=f'Неявный Эйлер (h={h_euler})')
    ax2.plot(t_radau, y_radau[:, 0], 'b-', linewidth=2, label='Radau IIA (адаптивный)')
    ax2.plot(t_rk4, y_rk4[:, 0], 'g-', linewidth=2, label=f'RK4 явный (h={h_explicit})')
    ax2.set_xlabel('Время t'); ax2.set_ylabel('y₁(t)')
    ax2.set_title('Сравнение методов: y₁'); ax2.legend(); ax2.grid(True)
    
    # График 3: Ошибки методов (сглаженные)
    ax3 = plt.subplot(2, 3, 3)
    window = 10
    errors_euler_smooth = np.convolve(errors_euler, np.ones(window)/window, mode='valid')
    errors_radau_smooth = np.convolve(errors_radau, np.ones(window)/window, mode='valid')
    errors_rk4_smooth = np.convolve(errors_rk4, np.ones(window)/window, mode='valid')
    
    t_euler_smooth = t_euler[window-1:]
    t_radau_smooth = t_radau[window-1:]
    t_rk4_smooth = t_rk4[window-1:]
    
    ax3.semilogy(t_euler_smooth, errors_euler_smooth + 1e-16, 'm-', linewidth=2, label='Неявный Эйлер')
    ax3.semilogy(t_radau_smooth, errors_radau_smooth + 1e-16, 'b-', linewidth=2, label='Radau IIA')
    ax3.semilogy(t_rk4_smooth, errors_rk4_smooth + 1e-16, 'g-', linewidth=2, label='RK4 явный')
    ax3.set_xlabel('Время t'); ax3.set_ylabel('Ошибка (лог. масштаб, сглажена)')
    ax3.set_title('Ошибки методов'); ax3.legend(); ax3.grid(True)
    
    # График 4: Быстрая компонента y₂ (логарифмическая шкала)
    ax4 = plt.subplot(2, 3, 4)
    ax4.semilogy(t_euler, y_euler[:, 1] + 1e-16, 'm-', linewidth=2, label='Неявный Эйлер')
    ax4.semilogy(t_radau, y_radau[:, 1] + 1e-16, 'b-', linewidth=2, label='Radau IIA')
    ax4.set_xlabel('Время t'); ax4.set_ylabel('y₂(t) (лог. масштаб)')
    ax4.set_title('Быстрая компонента y₂'); ax4.legend(); ax4.grid(True)
    ax4.set_ylim([1e-6, 1e-2])
    
    # График 5: Число шагов/вычислений
    ax5 = plt.subplot(2, 3, 5)
    methods = ['Неявный\nЭйлер', 'Radau\nIIA', 'RK4\nявный']
    steps = [len(t_euler)-1, n_steps_radau, len(t_rk4)-1]
    colors = ['magenta', 'blue', 'green']
    bars = ax5.bar(methods, steps, color=colors, alpha=0.7)
    ax5.set_ylabel('Число шагов'); ax5.set_title('Эффективность'); ax5.grid(True, axis='y')
    for bar, step in zip(bars, steps):
        ax5.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{int(step)}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # График 6: Максимальные ошибки
    ax6 = plt.subplot(2, 3, 6)
    max_errors = [max_err_euler, max_err_radau, max_err_rk4]
    bars2 = ax6.bar(methods, max_errors, color=colors, alpha=0.7)
    ax6.set_ylabel('Макс. ошибка'); ax6.set_title('Точность методов')
    ax6.set_yscale('log'); ax6.grid(True, axis='y')
    for bar, err in zip(bars2, max_errors):
        ax6.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{err:.2e}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('radau_comparison.png', dpi=300, bbox_inches='tight')
    print("Основной график сохранён в 'radau_comparison.png'")
    plt.close()
    
    # ========================================================================
    # ДОПОЛНИТЕЛЬНЫЙ ГРАФИК: ДЕТАЛИЗАЦИЯ y₂
    # ========================================================================
    print("Построение детального графика y₂...")
    fig4 = plt.figure(figsize=(14, 6))
    
    # 4а: Начальный участок с пиком
    ax4a = plt.subplot(1, 2, 1)
    idx_euler = t_euler < 0.5
    idx_radau = t_radau < 0.5
    
    ax4a.plot(t_euler[idx_euler], y_euler[idx_euler, 1], 'm-', linewidth=2, 
              label=f'Неявный Эйлер (h={h_euler})', marker='o', markersize=3)
    ax4a.plot(t_radau[idx_radau], y_radau[idx_radau, 1], 'b-', linewidth=2, 
              label='Radau IIA (адаптивный)', marker='x', markersize=3)
    ax4a.set_xlabel('Время t'); ax4a.set_ylabel('y₂(t)')
    ax4a.set_title('Быстрая компонента y₂ (начальный участок)')
    ax4a.legend(); ax4a.grid(True)
    
    # 4б: Разность между методами (показывает точность)
    ax4b = plt.subplot(1, 2, 2)
    radau_interp = interp1d(t_radau, y_radau[:, 1], kind='cubic', fill_value='extrapolate')
    y_radau_at_euler = radau_interp(t_euler)
    
    diff = np.abs(y_euler[:, 1] - y_radau_at_euler)
    ax4b.semilogy(t_euler, diff + 1e-16, 'r-', linewidth=2, label='|y₂(Эйлер) - y₂(Radau)|')
    ax4b.set_xlabel('Время t'); ax4b.set_ylabel('Разность (лог. масштаб)')
    ax4b.set_title('Разность между методами')
    ax4b.legend(); ax4b.grid(True)
    
    plt.tight_layout()
    plt.savefig('y2_detail.png', dpi=300, bbox_inches='tight')
    print("Детальный график y₂ сохранён в 'y2_detail.png'")
    plt.close()
    
    # ========================================================================
    # ИТОГОВАЯ СТАТИСТИКА
    # ========================================================================
    print("\n" + "="*70)
    print("ИТОГИ:")
    print(f"{'Метод':<20} {'Шагов':<10} {'Макс. ошибка':<15} {'Ср. ошибка':<15}")
    print("-"*70)
    print(f"{'Неявный Эйлер':<20} {len(t_euler)-1:<10} {max_err_euler:<15.2e} {avg_err_euler:<15.2e}")
    print(f"{'Radau IIA':<20} {n_steps_radau:<10} {max_err_radau:<15.2e} {avg_err_radau:<15.2e}")
    print(f"{'RK4 явный':<20} {len(t_rk4)-1:<10} {max_err_rk4:<15.2e} {avg_err_rk4:<15.2e}")
    print("-"*70)
    print(f"Radau IIA в {len(t_rk4)/n_steps_radau:.1f} раз эффективнее явного метода!")
    print("="*70)

if __name__ == "__main__":
    main()