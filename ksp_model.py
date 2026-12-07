# ksp_model.py — математическая модель спуска зонда в KSP (планета Tekto)
#
# В KSP зонд входит в атмосферу не вертикально, а полого: скорость 2,6 км/с, из них
# горизонтальная ≈2,4 км/с. Поэтому уравнения (5) из отчёта пишем для движения в плоскости:
#
#     dr/dt   = v_r
#     dv_r/dt = −GM/r² + v_t²/r − k·v_r + K·k·v_t
#     dv_t/dt = −v_r·v_t/r      − k·v_t − K·k·v_r
#
#   r   — расстояние до центра Tekto (r = R + h)
#   v_r — вертикальная скорость, v_t — горизонтальная, V = √(v_r² + v_t²)
#   k   = C_d·S · ρ · V / (2m)  — сопротивление
#   K   — подъёмная сила в долях сопротивления (L/D), есть только у полураскрытого купола
# Если v_t = 0 и K = 0, это ровно уравнения (5).
#
# Все параметры берём из записи полёта Джамаля: data/ksp/ksp_telemetry.csv
# Результат: data/ksp/theoretical_ksp.csv и data/ksp/ksp_game_time.csv
import json

import numpy as np
from scipy.integrate import solve_ivp

# ---------- Шаг 1. Читаем запись полёта (только пока зонд в воздухе) ----------
raw = np.genfromtxt("data/ksp/ksp_telemetry.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
flying = raw["situation"] == "flying"
tel = raw[flying]

t_rec = tel["t"].astype(float)                     # время по записи, с
h = tel["altitude_asl_m"].astype(float)            # высота, м
V = tel["speed_ms"].astype(float)                  # полная скорость, м/с
vr = tel["vertical_speed_ms"].astype(float)        # вертикальная скорость, м/с (минус = вниз)
vt = np.sqrt(np.maximum(V ** 2 - vr ** 2, 0))      # горизонтальная скорость (по теореме Пифагора)
rho = tel["density_kgm3"].astype(float)            # плотность воздуха, кг/м³
q = tel["dyn_pressure_pa"].astype(float)           # скоростной напор ½ρV², Па
drag = tel["drag_n"].astype(float)                 # сила сопротивления, Н
chute = tel["chute_state"]                         # armed / semi_deployed / deployed
m = float(np.median(tel["mass_kg"].astype(float))) # масса зонда, кг

with open("data/ksp/ksp_body.json", encoding="utf-8") as f:
    body = json.load(f)
GM = body["gm"]
R = body["radius"]

# ---------- Шаг 2. Игровое время ----------
# Автопилот записывал время по часам компьютера, а игра шла в 4 раза быстрее.
# Проверка: высота по записи меняется в warp раз быстрее, чем вертикальная скорость из игры.
warp = round(float(np.median(np.gradient(h, t_rec) / vr)), 2)
t = (t_rec - t_rec[0]) * warp
print(f"Ускорение времени при записи: x{warp}")

# ---------- Шаг 3. Плотность: та, что зонд измерил по пути ----------
layer = np.floor(h / 200)                          # слои по 200 м, в каждом медиана
table_h = np.array([np.median(h[layer == n]) for n in np.unique(layer)])
table_rho = np.array([np.median(rho[layer == n]) for n in np.unique(layer)])


def density(y):
    return np.exp(np.interp(y, table_h, np.log(table_rho)))


# ---------- Шаг 4. Параметры трёх этапов ----------
stages = ["armed", "semi_deployed", "deployed"]
start_h = [h[np.argmax(chute == s)] for s in stages]   # высота, где начался этап
ground = raw["altitude_asl_m"][~flying][0]             # высота места посадки
end_h = [start_h[1], start_h[2], ground]               # где этап заканчивается

cds = drag / q                                         # C_d·S = сила / напор, м²
cds_stage = [float(np.median(cds[chute == s])) for s in stages]

# Без купола C_d·S сильно зависит от скорости (сверхзвук), поэтому для 1-го этапа
# делаем таблицу «скорость → C_d·S» с шагом 25 м/с
armed = chute == "armed"
speed_bin = np.floor(V[armed] / 25)
table_V = np.array([np.median(V[armed][speed_bin == n]) for n in np.unique(speed_bin)])
table_cds = np.array([np.median(cds[armed][speed_bin == n]) for n in np.unique(speed_bin)])

# Подъёмная сила K полураскрытого купола.
# Из записи знаем, как менялась скорость, значит, знаем полное ускорение.
# Вычитаем гравитацию — остаётся аэродинамическая сила. Её часть вдоль скорости — сопротивление D,
# поперёк — подъёмная сила L. K = L / D (медиана по этапу).
tg = np.arange(0, t[-1], 1.0)                          # ровная сетка 1 с, как в prepare_real_trajectory
a = np.interp(tg, t, vr)
b = np.interp(tg, t, vt)
r = R + np.interp(tg, t, h)
aero_r = np.gradient(a, tg) + GM / r ** 2 - b ** 2 / r  # аэродинамическое ускорение, вертикальная часть
aero_t = np.gradient(b, tg) + a * b / r                 # горизонтальная часть
speed = np.hypot(a, b)
D = -(aero_r * a + aero_t * b) / speed
L = (aero_r * b - aero_t * a) / speed
semi = chute[np.searchsorted(t, tg)] == "semi_deployed"
K_semi = round(float(np.median(L[semi] / D[semi])), 2)
K_stage = [0.0, K_semi, 0.0]                           # на других этапах подъёмной силы нет

print(f"C_d·S: без купола — по таблице, полураскрыт {cds_stage[1]:.2f} м², раскрыт {cds_stage[2]:.1f} м²")
print(f"K полураскрытого купола = {K_semi}")


# ---------- Шаг 5. Уравнения ----------
def equations(time, state, n):
    r, v_r, v_t = state
    Vm = np.hypot(v_r, v_t)
    if n == 0:
        c = np.interp(Vm, table_V, table_cds)
    else:
        c = cds_stage[n]
    k = c * density(r - R) * Vm / (2 * m)
    K = K_stage[n]
    dv_r = -GM / r ** 2 + v_t ** 2 / r - k * v_r + K * k * v_t
    dv_t = -v_r * v_t / r - k * v_t - K * k * v_r
    return [v_r, dv_r, dv_t]


def reached_end(time, state, n):
    return state[0] - R - end_h[n]


reached_end.terminal = True
reached_end.direction = -1

# ---------- Шаг 6. Решаем этап за этапом ----------
rows = []
time0 = 0.0
state = [R + h[0], vr[0], vt[0]]                       # старт — первая точка записи
for n in range(3):
    sol = solve_ivp(equations, (time0, time0 + 20_000), state, args=(n,), events=reached_end,
                    max_step=0.5, rtol=1e-8)
    for i in range(len(sol.t)):
        rr, v_r, v_t = sol.y[:, i]
        rows.append((sol.t[i], rr - R, v_r, v_t, np.hypot(v_r, v_t), n + 1))
    print(f"Этап {n + 1} закончился на {end_h[n] / 1000:.2f} км через {sol.t[-1]:.0f} с")
    time0 = sol.t[-1]
    state = sol.y[:, -1]

# ---------- Шаг 7. Сохраняем модель и запись KSP в одинаковом виде ----------
with open("data/ksp/theoretical_ksp.csv", "w", encoding="utf-8") as f:
    f.write("time,altitude,vertical_speed,horizontal_speed,speed,phase\n")
    for row in rows:
        f.write("{:.3f},{:.2f},{:.4f},{:.4f},{:.4f},{}\n".format(*row))

with open("data/ksp/ksp_game_time.csv", "w", encoding="utf-8") as f:
    f.write("time,altitude,vertical_speed,horizontal_speed,speed,stage\n")
    for i in range(len(t)):
        f.write(f"{t[i]:.3f},{h[i]:.2f},{vr[i]:.4f},{vt[i]:.4f},{V[i]:.4f},{stages.index(chute[i]) + 1}\n")

print(f"Посадка: модель {rows[-1][0]:.0f} с, KSP {t[-1]:.0f} с")
print("Сохранено: data/ksp/theoretical_ksp.csv, data/ksp/ksp_game_time.csv")
