# ============================================================================
# Файл сравнения методов: время работы + число вычислений правой части
# Подключает методы из kp.py как библиотеку
# ============================================================================

import time
import numpy as np
import matplotlib.pyplot as plt

# Импортируем методы из первого файла (он должен лежать рядом)
from kap import implicit_euler, radau_iia_full, rk4_explicit
from kap import robertson, robertson_jacobian

# ============================================================================
# 1. НОВЫЕ ЗАДАЧИ
# ============================================================================

# --- Задача 2: Осциллятор Ван дер Поля (жесткий при больших μ) ---
# y1' = y2
# y2' = μ(1 - y1²)y2 - y1
# При μ=1000 система очень жесткая

VDP_MU = 1000

def vanderpol(t, y):
    """Правая часть осциллятора Ван дер Поля."""
    y1, y2 = y
    return np.array([
        y2,
        VDP_MU * (1 - y1**2) * y2 - y1
    ])

def vanderpol_jac(t, y):
    """Якобиан Ван дер Поля."""
    y1, y2 = y
    return np.array([
        [0, 1],
        [-2 * VDP_MU * y1 * y2 - 1, VDP_MU * (1 - y1**2)]
    ])

VDP_Y0 = np.array([2.0, 0.0])
VDP_TSPAN = (0, 20)


# --- Задача 3: Бруселятор (химическая реакция, жесткая) ---
# y1' = A - (B+1)y1 + y1²y2
# y2' = B y1 - y1²y2
# При B=1000 система жесткая

BRU_A, BRU_B = 1.0, 1000.0

def brusselator(t, y):
    """Правая часть Бруселятора."""
    y1, y2 = y
    return np.array([
        BRU_A - (BRU_B + 1) * y1 + y1**2 * y2,
        BRU_B * y1 - y1**2 * y2
    ])

def brusselator_jac(t, y):
    """Якобиан Бруселятора."""
    y1, y2 = y
    return np.array([
        [-(BRU_B + 1) + 2*y1*y2,  y1**2],
        [BRU_B - 2*y1*y2,         -y1**2]
    ])

BRU_Y0 = np.array([BRU_A, BRU_B])
BRU_TSPAN = (0, 10)


# ============================================================================
# 2. ОБЁРТКА ДЛЯ ПОДСЧЁТА ВЫЗОВОВ ПРАВОЙ ЧАСТИ
# ============================================================================

class CountingFunc:
    """
    Оборачивает функцию f, считая сколько раз она была вызвана.
    Это стандартная метрика эффективности для методов ОДУ.
    """
    def __init__(self, f):
        self.f = f
        self.count = 0

    def __call__(self, t, y):
        self.count += 1
        return self.f(t, y)


# ============================================================================
# 3. БЕНЧМАРК: замер времени и числа вычислений
# ============================================================================

def benchmark(f, jac, t_span, y0, h_euler, h_radau, h_rk4):
    """
    Запускает три метода и измеряет:
    - время работы (секунды)
    - число вычислений правой части f
    - число шагов

    Возвращает словарь с результатами.
    """
    results = {}

    # --- Неявный Эйлер ---
    f_count = CountingFunc(f)
    t_start = time.perf_counter()
    t_e, y_e = implicit_euler(f_count, jac, t_span, y0, h_euler)
    t_euler = time.perf_counter() - t_start
    results['euler'] = {
        'time': t_euler,
        'nfev': f_count.count,
        'nsteps': len(t_e) - 1,
        't': t_e, 'y': y_e
    }

    # --- Radau IIA ---
    f_count = CountingFunc(f)
    t_start = time.perf_counter()
    t_r, y_r = radau_iia_full(f_count, jac, t_span, y0, h_radau)
    t_radau = time.perf_counter() - t_start
    results['radau'] = {
        'time': t_radau,
        'nfev': f_count.count,
        'nsteps': len(t_r) - 1,
        't': t_r, 'y': y_r
    }

    # --- RK4 явный ---
    f_count = CountingFunc(f)
    t_start = time.perf_counter()
    t_k, y_k = rk4_explicit(f_count, t_span, y0, h_rk4)
    t_rk4 = time.perf_counter() - t_start
    results['rk4'] = {
        'time': t_rk4,
        'nfev': f_count.count,
        'nsteps': len(t_k) - 1,
        't': t_k, 'y': y_k
    }

    return results


# ============================================================================
# 4. ПОСТРОЕНИЕ ГРАФИКОВ ДЛЯ ОДНОЙ ЗАДАЧИ
# ============================================================================

def plot_benchmark(results, problem_name, filename):
    """
    Строит 4 панели:
    - решение y1(t)
    - время работы
    - число вычислений f
    - число шагов
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    labels = ['Неявный Эйлер', 'Radau IIA', 'RK4 явный']
    keys = ['euler', 'radau', 'rk4']
    colors = ['magenta', 'blue', 'green']

    # Панель 1: решение y1(t)
    ax1 = axes[0, 0]
    for key, color, label in zip(keys, colors, labels):
        ax1.plot(results[key]['t'], results[key]['y'][:, 0],
                 color=color, linewidth=2, label=label)
    ax1.set_xlabel('Время t')
    ax1.set_ylabel('y₁(t)')
    ax1.set_title(f'Решение: {problem_name}')
    ax1.legend()
    ax1.grid(True)

    # Панель 2: время работы
    ax2 = axes[0, 1]
    times = [results[k]['time'] for k in keys]
    bars = ax2.bar(labels, times, color=colors, alpha=0.7)
    ax2.set_ylabel('Время, сек')
    ax2.set_title('Время работы')
    ax2.grid(True, axis='y')
    for bar, val in zip(bars, times):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                 f'{val:.3f}s', ha='center', va='bottom',
                 fontsize=10, fontweight='bold')

    # Панель 3: число вычислений f
    ax3 = axes[1, 0]
    nfevs = [results[k]['nfev'] for k in keys]
    bars = ax3.bar(labels, nfevs, color=colors, alpha=0.7)
    ax3.set_ylabel('Число вычислений f')
    ax3.set_title('Вызовы правой части')
    ax3.grid(True, axis='y')
    for bar, val in zip(bars, nfevs):
        ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                 f'{int(val)}', ha='center', va='bottom',
                 fontsize=10, fontweight='bold')

    # Панель 4: число шагов
    ax4 = axes[1, 1]
    nsteps = [results[k]['nsteps'] for k in keys]
    bars = ax4.bar(labels, nsteps, color=colors, alpha=0.7)
    ax4.set_ylabel('Число шагов')
    ax4.set_title('Число шагов')
    ax4.grid(True, axis='y')
    for bar, val in zip(bars, nsteps):
        ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                 f'{int(val)}', ha='center', va='bottom',
                 fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Сохранён: {filename}")
    plt.close()


# ============================================================================
# 5. ГЛАВНАЯ ФУНКЦИЯ: прогон по всем задачам
# ============================================================================

def main():
    print("="*70)
    print("СРАВНЕНИЕ МЕТОДОВ: ВРЕМЯ И ЧИСЛО ВЫЧИСЛЕНИЙ")
    print("="*70)

    # Список задач: (название, f, jac, y0, t_span, шаги h для методов)
    problems = [
        {
            'name': 'Робертсон',
            'f': robertson,
            'jac': robertson_jacobian,
            'y0': np.array([1.0, 0.0, 0.0]),
            't_span': (0, 50),
            'h': (0.1, 0.05, 0.0001),
            'file': 'bench_robertson.png'
        },
        {
            'name': 'Ван дер Поль (μ=1000)',
            'f': vanderpol,
            'jac': vanderpol_jac,
            'y0': VDP_Y0,
            't_span': VDP_TSPAN,
            'h': (0.01, 0.005, 0.0001),
            'file': 'bench_vanderpol.png'
        },
        {
            'name': 'Бруселятор (B=1000)',
            'f': brusselator,
            'jac': brusselator_jac,
            'y0': BRU_Y0,
            't_span': BRU_TSPAN,
            'h': (0.001, 0.0005, 0.00005),
            'file': 'bench_brusselator.png'
        },
    ]

    # Итоговая таблица
    summary = []

    for prob in problems:
        print("\n" + "="*70)
        print(f"ЗАДАЧА: {prob['name']}")
        print("="*70)

        h_euler, h_radau, h_rk4 = prob['h']
        h_uni = 0.0001
        h_euler, h_radau, h_rk4 = h_uni, h_uni, h_uni
        print(f"Шаги: Эйлер={h_euler}, Radau={h_radau}, RK4={h_rk4}")

        # Запускаем бенчмарк
        results = benchmark(
            prob['f'], prob['jac'], prob['t_span'], prob['y0'],
            h_euler, h_radau, h_rk4
        )

        # Печатаем результаты
        print(f"\n{'Метод':<20} {'Время, с':<12} {'nfev':<12} {'Шагов':<10}")
        print("-"*55)
        for key, label in [('euler', 'Неявный Эйлер'),
                           ('radau', 'Radau IIA'),
                           ('rk4', 'RK4 явный')]:
            r = results[key]
            print(f"{label:<20} {r['time']:<12.4f} {r['nfev']:<12} {r['nsteps']:<10}")
            summary.append((prob['name'], label, r['time'], r['nfev'], r['nsteps']))

        # Строим графики
        plot_benchmark(results, prob['name'], prob['file'])

    # ========================================================================
    # ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА
    # ========================================================================
    print("\n" + "="*70)
    print("СВОДНАЯ ТАБЛИЦА:")
    print("="*70)
    print(f"{'Задача':<25} {'Метод':<20} {'Время, с':<12} {'nfev':<10} {'Шагов':<8}")
    print("-"*75)
    for row in summary:
        print(f"{row[0]:<25} {row[1]:<20} {row[2]:<12.4f} {row[3]:<10} {row[4]:<8}")



if __name__ == "__main__":
    main()