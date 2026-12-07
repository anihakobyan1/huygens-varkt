# accuracy_check.py — проверка точности численного решения (п. 3.4 отчёта)
#
# Решаем ту же задачу, что descent_model.py, три раза:
#   1) шаг не больше 0,5 с;  2) шаг не больше 0,25 с;  3) «эталон» с очень жёсткой точностью.
# Если решение не меняется при уменьшении шага, значит численная ошибка мала
# по сравнению с отличиями модели от реального полёта.
import numpy as np
from scipy.integrate import solve_ivp

GM, R, y0, v0 = 8.978e12, 2_575_000, 159_000, -400
stages = [(152_500, 287.60, 54.11, 0.55), (111_000, 206.91, 54.11, 0.55), (0, 201.51, 7.21, 0.70)]

table_h, table_rho = [], []
with open("data/titan_density_profile.csv", encoding="utf-8") as f:
    for line in f:
        if line[0].isdigit():
            h, rho = line.split(",")
            table_h.append(float(h))
            table_rho.append(float(rho))
table_h, table_log_rho = np.array(table_h), np.log(table_rho)


def equations(t, s, m, S, Cd):
    y, v = s
    rho = np.exp(np.interp(y, table_h, table_log_rho))
    return [v, -GM / (R + y) ** 2 - Cd * rho * S / (2 * m) * v * abs(v)]


def solve(max_step, rtol):
    pieces, t0, s = [], 0.0, [y0, v0]
    for y_end, m, S, Cd in stages:
        def end(t, s, m, S, Cd):
            return s[0] - y_end
        end.terminal, end.direction = True, -1
        sol = solve_ivp(equations, (t0, t0 + 20_000), s, args=(m, S, Cd), events=end,
                        dense_output=True, max_step=max_step, rtol=rtol, atol=[1e-6, 1e-9])
        pieces.append(sol)
        t0, s = sol.t[-1], sol.y[:, -1]
    return pieces


def state(pieces, t):
    for p in pieces:
        if p.t[0] <= t <= p.t[-1]:
            return p.sol(t)
    return pieces[-1].sol(pieces[-1].t[-1])


a = solve(0.5, 1e-6)
b = solve(0.25, 1e-6)
ref = solve(0.1, 1e-12)

times = np.arange(0, min(a[-1].t[-1], b[-1].t[-1]), 1.0)
d_ab = np.array([np.abs(state(a, t) - state(b, t)) for t in times])
d_ref = np.array([np.abs(state(a, t) - state(ref, t)) for t in times])

print(f"Шаг 0,5 с против 0,25 с: разница по высоте до {d_ab[:, 0].max():.1e} м, "
      f"по скорости до {d_ab[:, 1].max():.1e} м/с")
print(f"Шаг 0,5 с против эталона: разница по высоте до {d_ref[:, 0].max():.1e} м, "
      f"по скорости до {d_ref[:, 1].max():.1e} м/с")
print(f"Время посадки: {a[-1].t[-1]:.2f} с (шаг 0,5) и {b[-1].t[-1]:.2f} с (шаг 0,25)")
