import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# 1. ТЕСТОВАЯ ЗАДАЧА: СИСТЕМА РОБЕРТСОНА
# ============================================================================

def robertson(t, y):
    """Правая часть системы ОДУ."""
    k1, k2, k3 = 0.04, 3e7, 1e4
    return np.array([
        -k1*y[0] + k3*y[1]*y[2],
         k1*y[0] - k2*y[1]**2 - k3*y[1]*y[2],
         k2*y[1]**2
    ])

def robertson_jacobian(t, y):
    """Матрица Якоби системы."""
    k1, k2, k3 = 0.04, 3e7, 1e4
    return np.array([
        [-k1,           k3*y[2],              k3*y[1]],
        [k1,           -2*k2*y[1] - k3*y[2], -k3*y[1]],
        [0,             2*k2*y[1],            0]
    ])

# ============================================================================
# 2. НЕЯВНЫЙ МЕТОД ЭЙЛЕРА (для сравнения)
# ============================================================================

def implicit_euler(f, jac, t_span, y0, h, tol=1e-10, max_iter=2000):
    """
    Неявный метод Эйлера с методом Ньютона.
    """
    t_values = np.arange(t_span[0], t_span[1] + h, h)
    n_steps = len(t_values)
    n_vars = len(y0)
    
    y_values = np.zeros((n_steps, n_vars))
    y_values[0] = y0
    y_curr = y0.copy()
    
    print(f"Неявный Эйлер: h={h}, шагов={n_steps-1}")
    
    for i in range(n_steps - 1):
        t_n = t_values[i]
        t_next = t_values[i+1]
        
        # Функция невязки: F(y_next) = y_next - y_curr - h*f(t_next, y_next) = 0
        def residual(y_next):
            return y_next - y_curr - h * f(t_next, y_next)
        
        # Якобиан системы: J_F = I - h*J_f
        def jacobian_system(y_next):
            J_f = jac(t_next, y_next)
            return np.eye(n_vars) - h * J_f
        
        # Начальное приближение
        y_next = y_curr + h * f(t_n, y_curr)
        
        # Метод Ньютона
        for iteration in range(max_iter):
            F = residual(y_next)
            J_F = jacobian_system(y_next)
            
            # Решаем линейную систему: J_F * delta = -F
            try:
                delta = np.linalg.solve(J_F, -F)
            except np.linalg.LinAlgError:
                print(f"  Предупреждение: вырожденная матрица на шаге {i+1}")
                break
            
            y_next = y_next + delta
            
            if np.linalg.norm(delta) < tol:
                break
        
        y_curr = y_next
        y_values[i+1] = y_curr
    
    return t_values, y_values

# ============================================================================
# 3. МЕТОД RADAU IIA (ПОЛНАЯ РЕАЛИЗАЦИЯ)
# ============================================================================

def radau_iia_full(f, jac, t_span, y0, h, tol=1e-10, max_iter=2000):
    """
    Метод Radau IIA (2 стадии, 3-й порядок) с методом Ньютона.
    
    Таблица Бутчера:
    1/3  |  5/12   -1/12
      1  |  3/4     1/4
    -----|---------------
         |  3/4     1/4
    
    На каждом шаге решаем систему нелинейных уравнений:
    k1 = f(t_n + h/3, y_n + h*(5/12*k1 - 1/12*k2))
    k2 = f(t_n + h,   y_n + h*(3/4*k1 + 1/4*k2))
    
    Методом Ньютона для системы размерности 2*n_vars.
    """
    # Коэффициенты Radau IIA
    c1, c2 = 1.0/3.0, 1.0
    a11, a12 = 5.0/12.0, -1.0/12.0
    a21, a22 = 3.0/4.0, 1.0/4.0
    b1, b2 = 3.0/4.0, 1.0/4.0
    
    t_values = np.arange(t_span[0], t_span[1] + h, h)
    n_steps = len(t_values)
    n_vars = len(y0)
    
    y_values = np.zeros((n_steps, n_vars))
    y_values[0] = y0
    y_curr = y0.copy()
    
    # Для начального приближения на первом шаге
    k1_prev = f(t_span[0], y0)
    k2_prev = k1_prev.copy()
    
    print(f"Radau IIA: h={h}, шагов={n_steps-1}")
    
    for i in range(n_steps - 1):
        t_n = t_values[i]
        
        # Начальное приближение для k1, k2
        # Используем значения с предыдущего шага (если есть)
        k1 = k1_prev.copy()
        k2 = k2_prev.copy()
        
        # Функция невязки системы (размерность 2*n_vars)
        # F = [k1 - f(t_n+c1*h, y_n+h*(a11*k1+a12*k2))]
        #     [k2 - f(t_n+c2*h, y_n+h*(a21*k1+a22*k2))]
        def residual(k_vec):
            k1_vec = k_vec[:n_vars]
            k2_vec = k_vec[n_vars:]
            
            y1 = y_curr + h * (a11 * k1_vec + a12 * k2_vec)
            y2 = y_curr + h * (a21 * k1_vec + a22 * k2_vec)
            
            F1 = k1_vec - f(t_n + c1*h, y1)
            F2 = k2_vec - f(t_n + c2*h, y2)
            
            return np.concatenate([F1, F2])
        
        # Якобиан системы (матрица 2n × 2n)
        # J_F = I - h * [a11*J_f  a12*J_f]
        #             [a21*J_f  a22*J_f]
        def jacobian_system(k_vec):
            k1_vec = k_vec[:n_vars]
            k2_vec = k_vec[n_vars:]
            
            y1 = y_curr + h * (a11 * k1_vec + a12 * k2_vec)
            y2 = y_curr + h * (a21 * k1_vec + a22 * k2_vec)
            
            J_f1 = jac(t_n + c1*h, y1)
            J_f2 = jac(t_n + c2*h, y2)
            
            # Блоки якобиана
            J11 = np.eye(n_vars) - h * a11 * J_f1
            J12 = -h * a12 * J_f1
            J21 = -h * a21 * J_f2
            J22 = np.eye(n_vars) - h * a22 * J_f2
            
            # Собираем блочную матрицу
            J_F = np.block([
                [J11, J12],
                [J21, J22]
            ])
            
            return J_F
        
        # Собираем вектор неизвестных
        k_vec = np.concatenate([k1, k2])
        
        # Метод Ньютона
        converged = False
        for iteration in range(max_iter):
            F = residual(k_vec)
            J_F = jacobian_system(k_vec)
            
            # Решаем линейную систему: J_F * delta = -F
            try:
                delta = np.linalg.solve(J_F, -F)
            except np.linalg.LinAlgError:
                print(f"  Предупреждение: вырожденная матрица на шаге {i+1}, итерация {iteration}")
                break
            
            k_vec = k_vec + delta
            
            # Проверка сходимости
            if np.linalg.norm(delta) < tol:
                converged = True
                break
        
        if not converged:
            print(f"  Предупреждение: метод Ньютона не сошёлся на шаге {i+1}")
        
        # Извлекаем k1, k2
        k1 = k_vec[:n_vars]
        k2 = k_vec[n_vars:]
        
        # Обновляем решение
        y_curr = y_curr + h * (b1 * k1 + b2 * k2)
        y_values[i+1] = y_curr
        
        # Сохраняем для следующего шага
        k1_prev = k1.copy()
        k2_prev = k2.copy()
    
    return t_values, y_values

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
    
    print(f"RK4 явный: h={h}, шагов={n_steps-1}")
    
    for i in range(n_steps - 1):
        t_n = t_values[i]
        
        k1 = f(t_n, y_curr)
        k2 = f(t_n + h/2, y_curr + h/2*k1)
        k3 = f(t_n + h/2, y_curr + h/2*k2)
        k4 = f(t_n + h, y_curr + h*k3)
        
        y_curr = y_curr + h/6*(k1 + 2*k2 + 2*k3 + k4)
        y_values[i+1] = y_curr
    
    return t_values, y_values

# ============================================================================
# 5. АНАЛИЗ ЖЁСТКОСТИ
# ============================================================================

def analyze_stiffness(jac, t, y):
    """Вычисляет число жёсткости системы."""
    J = jac(t, y)
    eigenvalues = np.linalg.eigvals(J)
    abs_eigenvalues = np.abs(eigenvalues)
    
    nonzero_eigenvalues = abs_eigenvalues[abs_eigenvalues > 1e-10]
    if len(nonzero_eigenvalues) == 0:
        return eigenvalues, 0.0
    
    stiffness_ratio = np.max(nonzero_eigenvalues) / np.min(nonzero_eigenvalues)
    return eigenvalues, stiffness_ratio

# ============================================================================
# 6. ВЫЧИСЛЕНИЕ ОШИБОК
# ============================================================================

def compute_errors(t_method, y_method, t_ref, y_ref):
    """Вычисляет ошибку метода относительно эталонного решения."""
    from scipy.interpolate import interp1d
    
    # Интерполируем эталонное решение в точки метода
    y_ref_interp = np.zeros_like(y_method)
    for j in range(y_method.shape[1]):
        interp_func = interp1d(t_ref, y_ref[:, j], kind='cubic', fill_value='extrapolate')
        y_ref_interp[:, j] = interp_func(t_method)
    
    # Вычисляем ошибку в каждой точке
    errors = np.linalg.norm(y_method - y_ref_interp, axis=1)
    
    return errors, np.max(errors), np.mean(errors)



def plot_stability_test(f, t_span, y0):
    """Построение графика устойчивости RK4 в зависимости от шага h."""
    print("\nПостроение графика устойчивости RK4...")
    
    # Тестируем разные шаги
    h_values = [0.01, 0.005, 0.002, 0.001, 0.0008, 0.0005, 0.0003, 0.0001]
    max_values = []
    stable_flags = []
    
    print("Тестирование RK4 при разных шагах:")
    for h in h_values:
        t, y = rk4_explicit(f, t_span, y0, h)
        
        # Проверяем устойчивость
        if np.any(np.isnan(y[-1])) or np.any(np.abs(y[-1]) > 100):
            max_val = float('nan')
            stable = False
            status = "НЕУСТОЙЧИВ"
        else:
            max_val = np.max(np.abs(y[-1]))
            stable = True
            status = f"устойчив, max|y|={max_val:.4f}"
        
        max_values.append(max_val)
        stable_flags.append(stable)
        print(f"  h = {h:.5f}: {status}")
    
    # Строим график
    fig = plt.figure(figsize=(10, 6))
    ax = plt.subplot(1, 1, 1)
    
    # Разделяем устойчивые и неустойчивые точки
    h_stable = [h for h, stable in zip(h_values, stable_flags) if stable]
    max_stable = [m for m, stable in zip(max_values, stable_flags) if stable]
    
    h_unstable = [h for h, stable in zip(h_values, stable_flags) if not stable]
    max_unstable = [100 for _ in h_unstable]  # Показываем как "взрыв"
    
    # Строим устойчивые точки
    if h_stable:
        ax.semilogx(h_stable, max_stable, 'go-', linewidth=2, markersize=10, 
                    label='Устойчив', zorder=5)
    
    # Строим неустойчивые точки (показываем стрелкой вверх)
    if h_unstable:
        ax.semilogx(h_unstable, max_unstable, 'r^', markersize=15, 
                    label='Неустойчив (расходится)', zorder=5)
        # Добавляем стрелки вверх
        for h_unst in h_unstable:
            ax.annotate('', xy=(h_unst, 100), xytext=(h_unst, 10),
                       arrowprops=dict(arrowstyle='->', color='red', lw=2))
    
    # Линия нормы = 1 (инвариант)
    ax.axhline(y=1.0, color='k', linestyle='--', linewidth=1, 
               label='Норма решения = 1 (инвариант)', alpha=0.5)
    
    ax.set_xlabel('Шаг h (лог. масштаб)', fontsize=12)
    ax.set_ylabel('Макс. |y(50)|', fontsize=12)
    ax.set_title('Устойчивость явного метода RK4 в зависимости от шага', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, which='both', alpha=0.3)
    ax.set_ylim([0, 110])
    
    plt.tight_layout()
    plt.savefig('rk4_stability.png', dpi=300, bbox_inches='tight')
    print("✓ Сохранён: rk4_stability.png")
    plt.close()
    
    
    
    
# ============================================================================
# 7. ГЛАВНАЯ ФУНКЦИЯ
# ============================================================================

def main():
    print("="*70)
    print("ЧИСЛЕННОЕ РЕШЕНИЕ ЖЁСТКИХ СИСТЕМ ОДУ")
    print("Полная реализация методов Рунге-Кутты")
    print("="*70)
    
    y0 = np.array([1.0, 0.0, 0.0])
    t_span = (0, 50)
    
    # Анализ жёсткости
    print("\nАнализ жёсткости системы:")
    y_at_t1 = np.array([0.98, 0.0001, 0.02])
    eigenvalues, stiffness = analyze_stiffness(robertson_jacobian, 1, y_at_t1)
    print(f"Собственные значения: {eigenvalues}")
    print(f"Число жёсткости: {stiffness:.2e}")
    print(f"Система {'ЖЁСТКАЯ' if stiffness > 100 else 'не жёсткая'}")
    
    # Эталонное решение (очень мелкий шаг RK4)
    print("\nВычисление эталонного решения...")
    h_ref = 0.00001
    t_ref, y_ref = rk4_explicit(robertson, t_span, y0, h_ref)
    print(f"Эталон: h={h_ref}, шагов={len(t_ref)-1}")
    
    # Решение методами
    h_euler = 0.1
    t_euler, y_euler = implicit_euler(robertson, robertson_jacobian, t_span, y0, h_euler)
    
    h_radau = 0.05  # Меньший шаг для гарантии сходимости Ньютона
    t_radau, y_radau = radau_iia_full(robertson, robertson_jacobian, t_span, y0, h_radau)
    
    h_rk4 = 0.0001
    t_rk4, y_rk4 = rk4_explicit(robertson, t_span, y0, h_rk4)
    
    # Вычисление ошибок
    print("\nВычисление ошибок...")
    errors_euler, max_err_euler, avg_err_euler = compute_errors(t_euler, y_euler, t_ref, y_ref)
    errors_radau, max_err_radau, avg_err_radau = compute_errors(t_radau, y_radau, t_ref, y_ref)
    errors_rk4, max_err_rk4, avg_err_rk4 = compute_errors(t_rk4, y_rk4, t_ref, y_ref)
    
    # Построение графиков
    print("\nПостроение графиков...")
    fig = plt.figure(figsize=(16, 12))
    
    # График 1: Radau IIA - все компоненты
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(t_radau, y_radau[:, 0], 'b-', linewidth=2, label='y₁ (медленная)')
    ax1.plot(t_radau, 1000*y_radau[:, 1], 'r-', linewidth=2, label='1000×y₂ (быстрая)')
    ax1.plot(t_radau, y_radau[:, 2], 'g-', linewidth=2, label='y₃ (накапливающая)')
    ax1.set_xlabel('Время t'); ax1.set_ylabel('y(t)')
    ax1.set_title(f'Radau IIA (h={h_radau})')
    ax1.legend(); ax1.grid(True); ax1.set_ylim([-0.1, 1.1])
    
    # График 2: Сравнение методов для y₁
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(t_euler, y_euler[:, 0], 'm-', linewidth=2, label=f'Неявный Эйлер (h={h_euler})')
    ax2.plot(t_radau, y_radau[:, 0], 'b-', linewidth=2, label=f'Radau IIA (h={h_radau})')
    ax2.plot(t_rk4, y_rk4[:, 0], 'g-', linewidth=2, label=f'RK4 (h={h_rk4})')
    ax2.set_xlabel('Время t'); ax2.set_ylabel('y₁(t)')
    ax2.set_title('Сравнение методов: y₁'); ax2.legend(); ax2.grid(True)
    
    # График 3: Ошибки методов
    ax3 = plt.subplot(2, 3, 3)
    ax3.semilogy(t_euler, errors_euler + 1e-16, 'm-', linewidth=2, label='Неявный Эйлер')
    ax3.semilogy(t_radau, errors_radau + 1e-16, 'b-', linewidth=2, label='Radau IIA')
    ax3.semilogy(t_rk4, errors_rk4 + 1e-16, 'g-', linewidth=2, label='RK4')
    ax3.set_xlabel('Время t'); ax3.set_ylabel('Ошибка (лог. масштаб)')
    ax3.set_title('Ошибки методов'); ax3.legend(); ax3.grid(True)
    
    # График 4: Быстрая компонента y₂
    ax4 = plt.subplot(2, 3, 4)
    ax4.semilogy(t_euler, y_euler[:, 1] + 1e-16, 'm-', linewidth=2, label='Неявный Эйлер')
    ax4.semilogy(t_radau, y_radau[:, 1] + 1e-16, 'b-', linewidth=2, label='Radau IIA')
    ax4.set_xlabel('Время t'); ax4.set_ylabel('y₂(t) (лог. масштаб)')
    ax4.set_title('Быстрая компонента y₂'); ax4.legend(); ax4.grid(True)
    ax4.set_ylim([1e-6, 1e-2])
    
    # График 5: Число шагов
    ax5 = plt.subplot(2, 3, 5)
    methods = ['Неявный\nЭйлер', 'Radau\nIIA', 'RK4\nявный']
    steps = [len(t_euler)-1, len(t_radau)-1, len(t_rk4)-1]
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
    print("✓ Сохранён: radau_comparison.png")
    plt.close()
    
    plot_stability_test(robertson, t_span, y0) 
    
    # Итоги
    print("\n" + "="*70)
    print("ИТОГИ:")
    print("="*70)
    print(f"{'Метод':<20} {'Шагов':<10} {'Макс. ошибка':<15}")
    print("-"*50)
    print(f"{'Неявный Эйлер':<20} {len(t_euler)-1:<10} {max_err_euler:<15.2e}")
    print(f"{'Radau IIA':<20} {len(t_radau)-1:<10} {max_err_radau:<15.2e}")
    print(f"{'RK4 явный':<20} {len(t_rk4)-1:<10} {max_err_rk4:<15.2e}")
    print("="*70)

if __name__ == "__main__":
    main()