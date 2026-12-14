# verification_plots.py — сравнение модели с реальным спуском «Гюйгенса»
# Вход:  data/theoretical_trajectory.csv, data/real_trajectory.csv
# Выход: data/figures/comparison_titan.png и числа для отчёта
#     δ(t) = |v_модель − v_миссия| / |v_миссия| · 100 %     (9)
#     RMSE = √( среднее( (y_модель − y_миссия)² ) )          (10)
import os

import numpy as np
import matplotlib.pyplot as plt

# ---------- Шаг 1. Чтение ----------
model = np.loadtxt("data/theoretical_trajectory.csv", delimiter=",", skiprows=1)
t_m, y_m, v_m, phase_m = model[:, 0], model[:, 1], model[:, 2], model[:, 4]

real = np.loadtxt("data/real_trajectory.csv", delimiter=",", skiprows=1)
t_r, y_r, v_r = real[:, 0], real[:, 1], real[:, 2]

# ---------- Шаг 2. Модель в те же моменты, что миссия ----------
common = t_r <= t_m[-1]
t = t_r[common]
y_real, v_real = y_r[common], v_r[common]
y_model = np.interp(t, t_m, y_m)
v_model = np.interp(t, t_m, v_m)

# ---------- Шаг 3. Погрешности ----------
delta = np.abs(v_model - v_real) / np.abs(v_real) * 100
rmse_y = np.sqrt(np.mean((y_model - y_real) ** 2))
rmse_v = np.sqrt(np.mean((v_model - v_real) ** 2))

# ---------- Шаг 4. Ключевые моменты ----------
switch = t_m[np.argmax(phase_m == 3)]           # смена купола
shield = t_m[np.argmax(phase_m == 2)]           # отстрел щита
# миссия: хронология спуска (раздел 1) и последняя точка HASI_L4_ALTITUDE_PROFILE
shield_real, switch_real, t_land_real = 32.5, 15 * 60, 8874.3

print("                          Модель      Миссия")
print(f"Отстрел щита, с          {shield:8.1f}      {shield_real:8.1f}")
print(f"Смена купола, мин        {switch / 60:8.1f}      {switch_real / 60:8.1f}")
print(f"Время спуска, мин        {t_m[-1] / 60:8.1f}      {t_land_real / 60:8.1f}")
print(f"Скорость посадки, м/с    {abs(v_m[-1]):8.2f}      {abs(v_r[-1]):8.2f}")
print(f"\nРасхождение по времени спуска: {abs(t_m[-1] - t_land_real) / t_land_real * 100:.1f} %")
print(f"RMSE по высоте:   {rmse_y:.0f} м")
print(f"RMSE по скорости: {rmse_v:.2f} м/с")
print(f"δ по скорости: медиана {np.median(delta):.1f} %, среднее {np.mean(delta):.1f} %, "
      f"максимум {delta.max():.0f} % (t = {t[np.argmax(delta)]:.0f} с)")

# ---------- Шаг 5. Графики ----------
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
