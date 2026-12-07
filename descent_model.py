# descent_model.py — математическая модель спуска зонда «Гюйгенс» на Титан
#
# Уравнения движения (ось y вверх, при спуске скорость v < 0):
#     dy/dt = v
#     dv/dt = -g(y) - Cd·ρ(y)·S / (2m) · v·|v|
# где g(y) = GM / (R + y)²,  ρ(y) — плотность атмосферы по измерениям HASI.
#
# Спуск разбит на 3 этапа; на границе этапа меняются масса m, площадь купола S и коэффициент Cd.
# Результат: data/theoretical_trajectory.csv — time, altitude, velocity, acceleration, phase
import numpy as np
from scipy.integrate import solve_ivp

# ---------- Шаг 1. Исходные данные (таблицы 2 и 3 отчёта) ----------
GM = 8.978e12          # гравитационный параметр Титана, м³/с²
R = 2_575_000          # радиус Титана, м
y0 = 159_000           # высота раскрытия основного купола, м
v0 = -400              # скорость в этот момент, м/с

#        название                        до высоты, м   m, кг    S, м²   Cd
stages = [("Основной купол + щит",        152_500,      287.60,  54.11,  0.55),
          ("Основной купол без щита",     111_000,      206.91,  54.11,  0.55),
          ("Стабилизирующий купол",       0,            201.51,   7.21,  0.70)]

# ---------- Шаг 2. Плотность атмосферы ----------
table_h, table_rho = [], []
with open("data/titan_density_profile.csv", encoding="utf-8") as f:
    for line in f:
        if line[0].isdigit():
            h, rho = line.split(",")
            table_h.append(float(h))
            table_rho.append(float(rho))
table_h, table_log_rho = np.array(table_h), np.log(table_rho)


def density(y):
    # между узлами таблицы ln ρ меняется линейно (формула 4 отчёта)
    return np.exp(np.interp(y, table_h, table_log_rho))


# ---------- Шаг 3. Правая часть уравнений ----------
def equations(t, state, m, S, Cd):
    y, v = state
    g = GM / (R + y) ** 2
    a = -g - Cd * density(y) * S / (2 * m) * v * abs(v)
    return [v, a]


# ---------- Шаг 4. Решаем этап за этапом ----------
rows = []                       # сюда складываем строки будущей таблицы
t_start, state = 0.0, [y0, v0]

for number, (name, y_end, m, S, Cd) in enumerate(stages, start=1):
    # событие «долетели до конца этапа»: функция становится 0, когда y = y_end
    # (m, S, Cd здесь не нужны, но solve_ivp передаёт их во все функции, раз мы указали args)
    def reached_end(t, state, m, S, Cd):
        return state[0] - y_end
    reached_end.terminal = True        # остановить расчёт в этот момент
    reached_end.direction = -1         # только когда высота уменьшается

    sol = solve_ivp(equations, (t_start, t_start + 20_000), state, args=(m, S, Cd),
                    events=reached_end, max_step=1.0, rtol=1e-8)

    for t, y, v in zip(sol.t, sol.y[0], sol.y[1]):
        a = equations(t, [y, v], m, S, Cd)[1]          # ускорение в этой точке
        rows.append((t, y, v, a, number))

    print(f"Этап {number}. {name:25s} {sol.t[0] / 60:6.2f} → {sol.t[-1] / 60:6.2f} мин   "
          f"высота {sol.y[0][-1] / 1000:6.1f} км   скорость {sol.y[1][-1]:7.2f} м/с")
    t_start, state = sol.t[-1], sol.y[:, -1]       # конец этапа = начало следующего

# ---------- Шаг 5. Сохраняем ----------
with open("data/theoretical_trajectory.csv", "w", encoding="utf-8") as f:
    f.write("time,altitude,velocity,acceleration,phase\n")
    for t, y, v, a, number in rows:
        f.write(f"{t:.3f},{y:.3f},{v:.4f},{a:.5f},{number}\n")

print(f"\nВремя спуска: {rows[-1][0] / 60:.1f} мин,  скорость посадки: {abs(rows[-1][2]):.2f} м/с")
print("Сохранено строк:", len(rows), "-> data/theoretical_trajectory.csv")
