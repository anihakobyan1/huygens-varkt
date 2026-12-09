# accuracy_check.py — проверка точности численного решения (п. 3.4 отчёта)
# Та же задача, что в descent_model.py: шаг 1 с, шаг 0,5 с и эталон (шаг 0,1 с, точность 1e-12)
import numpy as np
from scipy.integrate import solve_ivp

# ---------- Исходные данные (как в descent_model.py) ----------
GM, R, y0, v0 = 8.978e12, 2_575_000, 159_000, -400
#          до высоты, м   m, кг    S, м²   Cd
stages = [(152_500,      287.60,  54.11,  0.55),
          (111_000,      206.91,  54.11,  0.55),
          (0,            201.51,   7.21,  0.70)]

table_h, table_rho = [], []
with open("data/titan_density_profile.csv", encoding="utf-8") as f:
    for line in f:
        if line[0].isdigit():
            h, rho = line.split(",")
            table_h.append(float(h))
            table_rho.append(float(rho))
table_h, table_log_rho = np.array(table_h), np.log(table_rho)


def equations(t, state, m, S, Cd):
    y, v = state
    rho = np.exp(np.interp(y, table_h, table_log_rho))
    return [v, -GM / (R + y) ** 2 - Cd * rho * S / (2 * m) * v * abs(v)]


# ---------- Решение с заданными шагом и точностью ----------
def solve(max_step, rtol):
    times, heights, speeds = [], [], []
    t_start, state = 0.0, [y0, v0]
    for y_end, m, S, Cd in stages:
        def reached_end(t, state, m, S, Cd):
            return state[0] - y_end
        reached_end.terminal = True
        reached_end.direction = -1

        every_second = np.arange(np.ceil(t_start), t_start + 20_000, 1.0)
        sol = solve_ivp(equations, (t_start, t_start + 20_000), state, args=(m, S, Cd),
                        events=reached_end, t_eval=every_second, max_step=max_step, rtol=rtol)
        times += list(sol.t)
        heights += list(sol.y[0])
        speeds += list(sol.y[1])
        t_start = sol.t_events[0][0]
        state = sol.y_events[0][0]
    return np.array(times), np.array(heights), np.array(speeds), t_start


# ---------- Сравнение ----------
t1, y1, v1, land1 = solve(1.0, 1e-8)      # как в descent_model.py
t2, y2, v2, land2 = solve(0.5, 1e-8)      # шаг вдвое меньше
t3, y3, v3, land3 = solve(0.1, 1e-12)     # эталон

n = min(len(t1), len(t2), len(t3))
print(f"Шаг 1 с против 0,5 с: разница по высоте до {np.abs(y1[:n] - y2[:n]).max():.1e} м, "
      f"по скорости до {np.abs(v1[:n] - v2[:n]).max():.1e} м/с")
print(f"Шаг 1 с против эталона: разница по высоте до {np.abs(y1[:n] - y3[:n]).max():.1e} м, "
      f"по скорости до {np.abs(v1[:n] - v3[:n]).max():.1e} м/с")
print(f"Время посадки: {land1:.2f} с (шаг 1 с), {land2:.2f} с (шаг 0,5 с), {land3:.2f} с (эталон)")
