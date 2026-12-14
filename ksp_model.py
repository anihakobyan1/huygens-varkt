# ksp_model.py — математическая модель спуска зонда в KSP (планета Tekto), система (11)
#     dr/dt   = v_r
#     dv_r/dt = −GM/r² + v_t²/r − k·v_r + K·k·v_t
#     dv_t/dt = −v_r·v_t/r      − k·v_t − K·k·v_r
#     k = C_d·S·ρ·V / (2m),  K = L/D (только у полураскрытого купола)
# Вход:  data/ksp/ksp_telemetry.csv, data/ksp/ksp_body.json
# Выход: data/ksp/theoretical_ksp.csv, data/ksp/ksp_game_time.csv
import json

import numpy as np
from scipy.integrate import solve_ivp

# ---------- Шаг 1. Запись полёта (только пока зонд в воздухе) ----------
raw = np.genfromtxt("data/ksp/ksp_telemetry.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
flying = raw["situation"] == "flying"
tel = raw[flying]

t = tel["t"].astype(float)                         # с (игровое время)
h = tel["altitude_asl_m"].astype(float)            # м
V = tel["speed_ms"].astype(float)                  # м/с
vr = tel["vertical_speed_ms"].astype(float)        # м/с
vt = np.sqrt(np.maximum(V ** 2 - vr ** 2, 0))      # м/с
rho = tel["density_kgm3"].astype(float)            # кг/м³
q = tel["dyn_pressure_pa"].astype(float)           # Па
drag = tel["drag_n"].astype(float)                 # Н
chute = tel["chute_state"]
m = float(np.median(tel["mass_kg"].astype(float))) # кг

with open("data/ksp/ksp_body.json", encoding="utf-8") as f:
    body = json.load(f)
GM = body["gm"]
R = body["radius"]

# ---------- Шаг 2. Плотность по измерениям в полёте (слои 200 м) ----------
layer = np.floor(h / 200)
table_h = np.array([np.median(h[layer == n]) for n in np.unique(layer)])
table_rho = np.array([np.median(rho[layer == n]) for n in np.unique(layer)])


def density(y):
    return np.exp(np.interp(y, table_h, np.log(table_rho)))


# ---------- Шаг 3. Параметры трёх этапов ----------
stages = ["armed", "semi_deployed", "deployed"]
start_h = [h[np.argmax(chute == s)] for s in stages]
ground = raw["altitude_asl_m"][~flying][0]
end_h = [start_h[1], start_h[2], ground]

cds = drag / q                                         # C_d·S, м²
cds_stage = [float(np.median(cds[chute == s])) for s in stages]

# этап 1: таблица «скорость → C_d·S», группы по 25 м/с
armed = chute == "armed"
speed_bin = np.floor(V[armed] / 25)
table_V = np.array([np.median(V[armed][speed_bin == n]) for n in np.unique(speed_bin)])
table_cds = np.array([np.median(cds[armed][speed_bin == n]) for n in np.unique(speed_bin)])

# этап 2: K = L/D по ускорению из записи
tg = np.arange(0, t[-1], 1.0)
a = np.interp(tg, t, vr)
b = np.interp(tg, t, vt)
r = R + np.interp(tg, t, h)
aero_r = np.gradient(a, tg) + GM / r ** 2 - b ** 2 / r
aero_t = np.gradient(b, tg) + a * b / r

speed = np.hypot(a, b)
D = -(aero_r * a + aero_t * b) / speed
L = (aero_r * b - aero_t * a) / speed

semi = chute[np.searchsorted(t, tg)] == "semi_deployed"
K_semi = round(float(np.median(L[semi] / D[semi])), 2)
K_stage = [0.0, K_semi, 0.0]

print(f"C_d·S: без купола — по таблице, полураскрыт {cds_stage[1]:.2f} м², раскрыт {cds_stage[2]:.1f} м²")
print(f"K полураскрытого купола = {K_semi}")


# ---------- Шаг 4. Уравнения ----------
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

# ---------- Шаг 5. Решение по этапам ----------
rows = []
time0 = 0.0
state = [R + h[0], vr[0], vt[0]]
for n in range(3):
    sol = solve_ivp(equations, (time0, time0 + 20_000), state, args=(n,), events=reached_end,
                    max_step=0.5, rtol=1e-8)
    for i in range(len(sol.t)):
        rr, v_r, v_t = sol.y[:, i]
        rows.append((sol.t[i], rr - R, v_r, v_t, np.hypot(v_r, v_t), n + 1))
    print(f"Этап {n + 1} закончился на {end_h[n] / 1000:.2f} км через {sol.t[-1]:.0f} с")
    time0 = sol.t[-1]
    state = sol.y[:, -1]

# ---------- Шаг 6. Сохранение модели и записи KSP в одном формате ----------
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
