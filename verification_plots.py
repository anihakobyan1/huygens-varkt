# verification_plots.py — сравнение модели с реальным спуском «Гюйгенса» по данным HASI
# Вход:  data/HASI_L4_ALTITUDE_PROFILE.TAB, data/HASI_L4_VELOCITY_PROFILE.TAB,
#        data/theoretical_trajectory.csv
# Выход: data/figures/comparison_titan.png и числа для отчёта
#     δ(t) = |v_модель − v_миссия| / |v_миссия| · 100 %     (9)
#     RMSE = √( среднее( (y_модель − y_миссия)² ) )          (10)
import os

import matplotlib.pyplot as plt
import numpy as np

ALTITUDE_FILE = "data/HASI_L4_ALTITUDE_PROFILE.TAB"
VELOCITY_FILE = "data/HASI_L4_VELOCITY_PROFILE.TAB"
MODEL_FILE = "data/theoretical_trajectory.csv"


def read_descent(path):
    """Читает файл HASI и возвращает только спуск на парашютах (после сброса времени)."""
    data = np.loadtxt(path, delimiter=";")
    time_s = data[:, 0] / 1000.0                 # мс -> с
    value = data[:, 1]
    reset = np.where(np.diff(time_s) < 0)[0][0]  # номер строки, где время "сбрасывается"
    return time_s[reset + 1:], value[reset + 1:]


def load_real_trajectory():
    """Собирает реальную траекторию (время, высота, скорость) на единой секундной сетке."""
    t_h, h = read_descent(ALTITUDE_FILE)
    t_v, v = read_descent(VELOCITY_FILE)
    v = -v                                       # скорость отрицательна при движении вниз

    t_start = max(t_h[0], t_v[0])
    t_end = min(t_h[-1], t_v[-1])
    t_grid = np.arange(np.ceil(t_start), t_end, 1.0)
    h_grid = np.interp(t_grid, t_h, h)
    v_grid = np.interp(t_grid, t_v, v)
    return t_grid, h_grid, v_grid


# ---------- Шаг 1. Чтение модели и реальных данных HASI ----------
model = np.loadtxt(MODEL_FILE, delimiter=",", skiprows=1)
t_m, y_m, v_m, phase_m = model[:, 0], model[:, 1], model[:, 2], model[:, 4]

t_r, y_r, v_r = load_real_trajectory()

# ---------- Шаг 2. Модель в те же моменты, что миссия ----------
common = t_r <= t_m[-1]
t = t_r[common]
y_real, v_real = y_r[common], v_r[common]
y_model = np.interp(t, t_m, y_m)
v_model = np.interp(t, t_m, v_m)

# ---------- Шаг 3. Погрешности ----------
delta = np.abs(v_model - v_real) / np.abs(v_real) * 100.0
rmse_y = np.sqrt(np.mean((y_model - y_real) ** 2))
rmse_v = np.sqrt(np.mean((v_model - v_real) ** 2))

# ---------- Шаг 4. Ключевые моменты ----------
switch = t_m[np.argmax(phase_m == 3)]           # смена купола в модели
shield = t_m[np.argmax(phase_m == 2)]           # отстрел щита в модели
shield_real, switch_real, t_land_real = 32.5, 15 * 60, 8874.3

print("                          Модель      Миссия")
print(f"Отстрел щита, с          {shield:8.1f}      {shield_real:8.1f}")
print(f"Смена купола, мин        {switch / 60:8.1f}      {switch_real / 60:8.1f}")
print(f"Время спуска, мин        {t_m[-1] / 60:8.1f}      {t_land_real / 60:8.1f}")

h_last = y_r[-1]
v_model_last = np.interp(-h_last, -y_m, v_m)
print(f"Скорость на {h_last:.0f} м, м/с       {abs(v_model_last):8.2f}      {abs(v_r[-1]):8.2f}")
print(f"Скорость касания, м/с    {abs(v_m[-1]):8.2f}      4.5 (официальная)")
print(f"\nРасхождение по времени спуска: {abs(t_m[-1] - t_land_real) / t_land_real * 100:.1f} %")
print(f"RMSE по высоте:   {rmse_y:.0f} м")
print(f"RMSE по скорости: {rmse_v:.2f} м/с")
print(
    f"δ по скорости: медиана {np.median(delta):.1f} %, среднее {np.mean(delta):.1f} %, "
    f"максимум {delta.max():.0f} % (t = {t[np.argmax(delta)]:.0f} с)"
)

# ---------- Шаг 5. Таблица 4: контрольные высоты ----------
print("\nТаблица 4")
print(" h, км   Миссия: t, с   v, м/с    Модель: t, с   v, м/с")
for h_km in [140, 120, 111, 100, 80, 60, 40, 20, 10, 5, 2, 1]:
    y = h_km * 1000
    t_real = np.interp(-y, -y_r, t_r)            # минус: np.interp нужна возрастающая ось
    t_model = np.interp(-y, -y_m, t_m)
    v_r_at = abs(np.interp(t_real, t_r, v_r))
    v_m_at = abs(np.interp(t_model, t_m, v_m))
    print(f"{h_km:6d}   {t_real:10.0f}   {v_r_at:7.2f}    {t_model:10.0f}   {v_m_at:7.2f}")

# ---------- Шаг 6. Графики ----------
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

ax1.plot(t_r / 60, y_r / 1000, color="tab:orange", linewidth=1.5, label="Миссия (HASI)")
ax1.plot(t_m / 60, y_m / 1000, color="tab:blue", linewidth=1, label="Модель")
ax1.set_ylabel("Высота, км")
ax1.legend()

ax2.plot(t_r / 60, -v_r, color="tab:orange", linewidth=1.5, label="Миссия (HASI)")
ax2.plot(t_m / 60, -v_m, color="tab:blue", linewidth=1, label="Модель")
ax2.set_yscale("log")
ax2.set_ylabel("Скорость снижения, м/с")
ax2.legend()

ax3.plot(t / 60, delta, color="tab:blue")
ax3.set_ylim(0, 100)
ax3.set_ylabel("Погрешность δ, %")
ax3.set_xlabel("Время от раскрытия основного купола, мин")

for ax in (ax1, ax2, ax3):
    ax.axvline(switch / 60, color="gray", linewidth=0.8)
    ax.grid(True)

plt.tight_layout()
os.makedirs("data/figures", exist_ok=True)
plt.savefig("data/figures/comparison_titan.png", dpi=150)
print("\nГрафик: data/figures/comparison_titan.png")