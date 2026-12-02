# ============================================================================
# Сравнение методов с подбором шага по заданной точности
# ============================================================================

import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from kap import implicit_euler, radau_iia_full, rk4_explicit
from kap import robertson, robertson_jacobian

# ============================================================================
# ЗАДАЧИ
# ============================================================================

# Задача 2: Ван дер Поль
VDP_MU = 5

def vanderpol(t, y):
    y1, y2 = y
    return np.array([y2, VDP_MU * (1 - y1**2) * y2 - y1])

def vanderpol_jac(t, y):
    y1, y2 = y
    return np.array([
        [0, 1],
        [-2 * VDP_MU * y1 * y2 - 1, VDP_MU * (1 - y1**2)]
    ])

VDP_Y0 = np.array([2.0, 0.0])
VDP_TSPAN = (0, 30)

# Задача 3: Бруселятор
BRU_A, BRU_B = 1.0, 3.5

def brusselator(t, y):
    y1, y2 = y
    return np.array([
        BRU_A - (BRU_B + 1) * y1 + y1**2 * y2,
        BRU_B * y1 - y1**2 * y2
    ])

def brusselator_jac(t, y):
    y1, y2 = y
    return np.array([
        [-(BRU_B + 1) + 2*y1*y2,  y1**2],
        [BRU_B - 2*y1*y2,         -y1**2]
    ])

BRU_Y0 = np.array([1.5, 3.0])
BRU_TSPAN = (0, 20)

# ============================================================================
# ОБЁРТКА ДЛЯ ПОДСЧЁТА ВЫЗОВОВ f
# ============================================================================

class CountingFunc:
    def __init__(self, f):
        self.f = f
        self.count = 0

    def __call__(self, t, y):
        self.count += 1
        return self.f(t, y)

# ============================================================================
# ВЫЧИСЛЕНИЕ ЭТАЛОННОГО РЕШЕНИЯ
# ============================================================================

def compute_reference(f, jac, t_span, y0):
    """
    Вычисляет эталонное решение с высокой точностью.
    Использует scipy Radau с очень малыми допусками.
    """
    print(f"  Вычисление эталонного решения...")
    sol_ref = solve_ivp(
        f, t_span, y0, method='Radau',
        rtol=1e-14, atol=1e-16, dense_output=True,
        max_step=0.001  # Ограничиваем максимальный шаг для надёжности
    )
    print(f"  Эталон: {sol_ref.nfev} вычислений f, {len(sol_ref.t)} точек")
    return sol_ref

# ============================================================================
# ВЫЧИСЛЕНИЕ ОШИБКИ ОТНОСИТЕЛЬНО ЭТАЛОНА
# ============================================================================

def compute_error(t_method, y_method, sol_ref):
    """Вычисляет максимальную ошибку метода относительно эталона."""
    # sol_ref.sol(t_method) возвращает массив формы (n_vars, n_points)
    # Транспонируем, чтобы получить (n_points, n_vars) как у y_method
    y_ref = sol_ref.sol(t_method).T
    
    # Максимальная ошибка по всем точкам (евклидова норма по компонентам)
    errors = np.linalg.norm(y_method - y_ref, axis=1)
    return np.max(errors)

# ============================================================================
# ПОДБОР ШАГА ПО ЗАДАННОЙ ТОЧНОСТИ
# ============================================================================

def find_step_for_accuracy(method_func, f, jac, t_span, y0, 
                           target_error, h_start, h_min, sol_ref,
                           method_name):
    """
    Подбирает шаг h так, чтобы ошибка метода была <= target_error.
    
    Алгоритм:
    1. Начинаем с h_start
    2. Если ошибка > target_error, уменьшаем h вдвое
    3. Повторяем пока не достигнем нужной точности или h < h_min
    
    Возвращает (h_optimal, error, time, nfev, nsteps) или None если не удалось
    """
    h = h_start
    max_iterations = 30  # Максимум попыток (h уменьшится в 2^30 раз)
    
    for iteration in range(max_iterations):
        # Считаем решение
        f_count = CountingFunc(f)
        t_start = time.perf_counter()
        
        try:
            if method_name == 'rk4':
                t, y = method_func(f_count, t_span, y0, h)
            else:
                t, y = method_func(f_count, jac, t_span, y0, h)
        except Exception as e:
            print(f"    Ошибка при h={h:.2e}: {e}")
            h /= 2
            continue
        
        t_elapsed = time.perf_counter() - t_start
        
        # Проверяем только на NaN и Inf (реальные признаки взрыва)
        if np.any(np.isnan(y)) or np.any(np.isinf(y)):
            print(f"    h={h:.2e}: НЕУСТОЙЧИВ (NaN/Inf)")
            h /= 2
            continue
        
        # Вычисляем ошибку
        error = compute_error(t, y, sol_ref)
        
        if error <= target_error:
            # Достигли нужной точности!
            print(f"    h={h:.2e}: ошибка={error:.2e} <= {target_error:.2e} ✓")
            return {
                'h': h,
                'error': error,
                'time': t_elapsed,
                'nfev': f_count.count,
                'nsteps': len(t) - 1,
                't': t,
                'y': y
            }
        else:
            print(f"    h={h:.2e}: ошибка={error:.2e} > {target_error:.2e}, уменьшаем шаг")
            h /= 2
    
    print(f"    Не удалось достичь точности {target_error:.2e} за {max_iterations} итераций")
    return None

# ============================================================================
# ГРАФИКИ
# ============================================================================

def plot_comparison_all_tasks(all_results, filename, target_error):
    """
    Строит один файл с 9 графиками (3 задачи × 3 метода).
    На каждом графике все компоненты задачи.
    """
    labels = ['Неявный Эйлер', 'Radau IIA', 'RK4 явный']
    keys = ['euler', 'radau', 'rk4']
    task_names = ['Робертсон', 'Ван дер Поль', 'Бруселятор']
    
    # Цвета для компонент
    comp_colors = ['blue', 'red', 'green', 'orange', 'purple']
    linestyles = ['-', '--', '-.', ':', '-']

    fig, axes = plt.subplots(3, 3, figsize=(18, 12))

    for i, task_name in enumerate(task_names):
        if task_name not in all_results:
            continue
        
        results = all_results[task_name]
        
        for j, key in enumerate(keys):
            ax = axes[i, j]
            
            if results[key] is None:
                ax.text(0.5, 0.5, 'НЕТ ДАННЫХ', 
                       transform=ax.transAxes, fontsize=12,
                       ha='center', va='center', color='red')
                ax.set_title(f'{labels[j]}')
                continue
            
            t = results[key]['t']
            y = results[key]['y']
            n_vars = y.shape[1]
            
            # Определяем, нужен ли логарифмический масштаб
            use_log = False
            if task_name == 'Робертсон':
                use_log = False  # для Робертсона всегда лог
            
            # Рисуем все компоненты
            for k in range(n_vars):
                if use_log:
                    ax.semilogy(t, np.abs(y[:, k]) + 1e-16, 
                               color=comp_colors[k], 
                               linestyle=linestyles[k],
                               linewidth=1.5,
                               label=f'y{k+1}')
                else:
                    ax.plot(t, y[:, k], 
                           color=comp_colors[k], 
                           linestyle=linestyles[k],
                           linewidth=1.5,
                           label=f'y{k+1}')
            
            ax.set_xlabel('Время t')
            if j == 0:
                ax.set_ylabel('y(t)')
            
            # Заголовок с информацией о шаге и времени
            ax.set_title(f'{labels[j]}\n(h={results[key]["h"]:.2e}, t={results[key]["time"]:.3f}s)', 
                        fontsize=9)
            
            # Легенда только для первого столбца
            if j == 0:
                ax.legend(fontsize=8, loc='best')
            
            ax.grid(True, alpha=0.3)
    
    # Общий заголовок
    fig.suptitle(f'Все задачи: все компоненты для всех методов (точность ≤ {target_error:.0e})', 
                 fontsize=14, fontweight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    print(f"✓ Сохранён: {filename}")
    plt.close()

# ============================================================================
# ГЛАВНАЯ ФУНКЦИЯ
# ============================================================================

def main():
    print("="*70)
    print("СРАВНЕНИЕ МЕТОДОВ С ПОДБОРОМ ШАГА ПО ТОЧНОСТИ")
    print("="*70)

    # Задаём целевую точность
    TARGET_ERROR = 1e-1  # Ошибка не более 0.001
    all_results = {} 
    
    print(f"\nЦелевая точность: ошибка ≤ {TARGET_ERROR:.2e}")
    print()

    # Список задач
    problems = [
        {
            'name': 'Робертсон',
            'f': robertson,
            'jac': robertson_jacobian,
            'y0': np.array([1.0, 0.0, 0.0]),
            't_span': (0, 50),
            'h_start': 0.5,  # Начальный шаг для подбора
            'h_min': 1e-6,   # Минимальный шаг
            'file': 'bench_accuracy_robertson.png'
        },
        {
            'name': 'Ван дер Поль',
            'f': vanderpol,
            'jac': vanderpol_jac,
            'y0': VDP_Y0,
            't_span': VDP_TSPAN,
            'h_start': 0.1,
            'h_min': 1e-6,
            'file': 'bench_accuracy_vanderpol.png'
        },
        {
            'name': 'Бруселятор',
            'f': brusselator,
            'jac': brusselator_jac,
            'y0': BRU_Y0,
            't_span': BRU_TSPAN,
            'h_start': 0.01,
            'h_min': 1e-6,
            'file': 'bench_accuracy_brusselator.png'
        },
    ]

    summary = []

    for prob in problems:
        print("\n" + "="*70)
        print(f"ЗАДАЧА: {prob['name']}")
        print("="*70)

        # 1. Вычисляем эталонное решение
        sol_ref = compute_reference(
            prob['f'], prob['jac'], prob['t_span'], prob['y0']
        )

        # 2. Подбираем шаг для каждого метода
        results = {}

        # Неявный Эйлер
        print("\nПодбор шага для неявного Эйлера:")
        results['euler'] = find_step_for_accuracy(
            implicit_euler, prob['f'], prob['jac'], prob['t_span'], prob['y0'],
            TARGET_ERROR, prob['h_start'], prob['h_min'], sol_ref, 'euler'
        )

        # Radau IIA
        print("\nПодбор шага для Radau IIA:")
        results['radau'] = find_step_for_accuracy(
            radau_iia_full, prob['f'], prob['jac'], prob['t_span'], prob['y0'],
            TARGET_ERROR, prob['h_start'], prob['h_min'], sol_ref, 'radau'
        )

        # RK4 явный
        print("\nПодбор шага для RK4:")
        results['rk4'] = find_step_for_accuracy(
            rk4_explicit, prob['f'], None, prob['t_span'], prob['y0'],
            TARGET_ERROR, prob['h_start'], prob['h_min'], sol_ref, 'rk4'
        )

        # 3. Печатаем результаты
        print(f"\n{'Метод':<20} {'h':<12} {'Ошибка':<12} {'Время, с':<12} {'nfev':<10} {'Шагов':<8}")
        print("-"*75)
        for key, label in [('euler', 'Неявный Эйлер'),
                           ('radau', 'Radau IIA'),
                           ('rk4', 'RK4 явный')]:
            r = results[key]
            if r is not None:
                print(f"{label:<20} {r['h']:<12.2e} {r['error']:<12.2e} "
                      f"{r['time']:<12.4f} {r['nfev']:<10} {r['nsteps']:<8}")
                summary.append((prob['name'], label, r['h'], r['error'], 
                               r['time'], r['nfev'], r['nsteps']))
            else:
                print(f"{label:<20} {'НЕ УДАЛОСЬ':<12}")

        # 4. Строим графики
        all_results[prob['name']] = results
    plot_comparison_all_tasks(all_results, 'bench_all_tasks.png', TARGET_ERROR)

    # ========================================================================
    # ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА
    # ========================================================================
    print("\n" + "="*70)
    print("СВОДНАЯ ТАБЛИЦА:")
    print("="*70)
    print(f"{'Задача':<25} {'Метод':<20} {'h':<10} {'Ошибка':<10} {'Время, с':<10} {'nfev':<8} {'Шагов':<8}")
    print("-"*90)
    for row in summary:
        print(f"{row[0]:<25} {row[1]:<20} {row[2]:<10.2e} {row[3]:<10.2e} "
              f"{row[4]:<10.4f} {row[5]:<8} {row[6]:<8}")


if __name__ == "__main__":
    main()