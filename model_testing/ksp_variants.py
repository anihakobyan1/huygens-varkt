# ksp_variants.py — модель KSP без частей физики против записи полёта
# Параметры берутся из ksp_model.py (import запускает его заново)
# Выход: data/figures/ksp_variants.png
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# скрипт лежит в model_testing/, а данные и ksp_model.py — в корне проекта
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import ksp_model as km


def simulate(drag_on, horizontal_on, lift_on):
    def equations(time, state, n):
        r, v_r, v_t = state
        Vm = np.hypot(v_r, v_t)
        c = np.interp(Vm, km.table_V, km.table_cds) if n == 0 else km.cds_stage[n]
        k = c * km.density(r - km.R) * Vm / (2 * km.m) if drag_on else 0.0
        K = km.K_stage[n] if lift_on else 0.0
        dv_r = -km.GM / r ** 2 + v_t ** 2 / r - k * v_r + K * k * v_t
        dv_t = -v_r * v_t / r - k * v_t - K * k * v_r
        return [v_r, dv_r, dv_t]

    def reached_end(time, state, n):
        return state[0] - km.R - km.end_h[n]
    reached_end.terminal = True
    reached_end.direction = -1

    vt0 = km.vt[0] if horizontal_on else 0.0
    state = [km.R + km.h[0], km.vr[0], vt0]
    time0, T, H, S = 0.0, [], [], []
    for n in range(3):
        sol = solve_ivp(equations, (time0, time0 + 20_000), state, args=(n,),
                        events=reached_end, max_step=0.5, rtol=1e-8)
        T += list(sol.t)
        H += list(sol.y[0] - km.R)
        S += list(np.hypot(sol.y[1], sol.y[2]))
        time0, state = sol.t[-1], sol.y[:, -1]
    return np.array(T), np.array(H), np.array(S)


#           название                                  сопротивл. гориз.  подъёмн.  цвет
variants = [("полная модель (как в ksp_model.py)",       True,  True,  True,  "tab:blue"),
            ("без подъёмной силы",                       True,  True,  False, "tab:purple"),
            ("без горизонтальной скорости (1D)",         True,  False, False, "tab:green"),
            ("без сопротивления и без гориз. скорости",  False, False, False, "tab:red")]

fig, ax = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
ax[0].plot(km.t / 60, km.h / 1000, color="tab:orange", linewidth=6, alpha=0.5, label="KSP (запись полёта)")
ax[1].plot(km.t / 60, km.V, color="tab:orange", linewidth=6, alpha=0.5, label="KSP (запись полёта)")

print(f"\n{'вариант':42s} {'посадка, с':>10s} {'ошибка':>8s} {'медиана δ':>10s}")
print(f"{'KSP':42s} {km.t[-1]:10.0f}")
for name, drag_on, horizontal_on, lift_on, color in variants:
    T, H, S = simulate(drag_on, horizontal_on, lift_on)
    both = km.t <= T[-1]
    v_model = np.interp(km.t[both], T, S)
    delta = np.abs(v_model - km.V[both]) / v_model * 100
    err = abs(T[-1] - km.t[-1]) / km.t[-1] * 100
    print(f"{name:42s} {T[-1]:10.0f} {err:7.1f}% {np.median(delta):9.1f}%")
    ax[0].plot(T / 60, H / 1000, color=color, label=name)
    ax[1].plot(T / 60, S, color=color, label=name)

ax[0].set_ylabel("высота над уровнем моря, км")
ax[1].set_ylabel("скорость, м/с")
ax[1].set_yscale("log")
ax[1].set_xlabel("время от отделения зонда, мин (игровое)")
for a in ax:
    a.grid(True)
    a.legend(fontsize=9)
ax[0].set_title("Модель KSP: что даёт каждая часть физики")
plt.tight_layout()
os.makedirs("data/figures", exist_ok=True)
plt.savefig("data/figures/ksp_variants.png", dpi=110)
plt.show()
