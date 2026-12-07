# verification_plots.py — сравнение математической модели с настоящим спуском «Гюйгенса»
#
# Вход:  data/theoretical_trajectory.csv  (descent_model.py)
#        data/real_trajectory.csv         (prepare_real_trajectory.py)
# Выход: data/comparison_titan.png и числа для отчёта (п. 3.4–3.5)
#
# Погрешности (формулы 9 и 10 отчёта):
#     δ(t) = |v_модель(t) − v_миссия(t)| / |v_модель(t)| · 100 %
#     RMSE = √( среднее( (y_модель − y_миссия)² ) )
import numpy as np
import matplotlib.pyplot as plt

# ---------- Шаг 1. Читаем обе таблицы ----------
model = np.loadtxt("data/theoretical_trajectory.csv", delimiter=",", skiprows=1)
t_m, y_m, v_m, phase_m = model[:, 0], model[:, 1], model[:, 2], model[:, 4]

real = np.loadtxt("data/real_trajectory.csv", delimiter=",", skiprows=1)
t_r, y_r, v_r = real[:, 0], real[:, 1], real[:, 2]

# ---------- Шаг 2. Приводим модель к тем же моментам времени, что у миссии ----------
# сравнивать можно только одинаковые моменты, а точки модели и миссии стоят в разное время
common = t_r <= min(t_m[-1], t_r[-1])           # время, где есть обе кривые
t = t_r[common]
y_real, v_real = y_r[common], v_r[common]
y_model = np.interp(t, t_m, y_m)
v_model = np.interp(t, t_m, v_m)

# ---------- Шаг 3. Погрешности ----------
delta = np.abs(v_model - v_real) / np.abs(v_model) * 100        # формула (9), %
rmse_y = np.sqrt(np.mean((y_model - y_real) ** 2))               # формула (10), м
rmse_v = np.sqrt(np.mean((v_model - v_real) ** 2))               # то же для скорости, м/с

# ---------- Шаг 4. Ключевые моменты: модель против миссии ----------
# таблица миссии кончается в 50 м над грунтом; последние метры досчитываем по последней скорости
t_land_real = t_r[-1] + y_r[-1] / abs(v_r[-1])
switch = t_m[np.argmax(phase_m == 3)]           # первый момент этапа 3 — смена купола
shield = t_m[np.argmax(phase_m == 2)]           # первый момент этапа 2 — отстрел щита

print("                          Модель      Миссия")
print(f"Отстрел щита, с          {shield:8.1f}      {32.5:8.1f}")
print(f"Смена купола, мин        {switch / 60:8.1f}      {15.0:8.1f}")
print(f"Время спуска, мин        {t_m[-1] / 60:8.1f}      {t_land_real / 60:8.1f}")
print(f"Скорость посадки, м/с    {abs(v_m[-1]):8.2f}      {abs(v_r[-1]):8.2f}")
print(f"\nРасхождение по времени спуска: {abs(t_m[-1] - t_land_real) / t_land_real * 100:.1f} %")
print(f"RMSE по высоте:   {rmse_y:.0f} м")
print(f"RMSE по скорости: {rmse_v:.2f} м/с")
print(f"δ по скорости: медиана {np.median(delta):.1f} %, среднее {np.mean(delta):.1f} %, "
      f"максимум {delta.max():.0f} % (t = {t[np.argmax(delta)]:.0f} с)")

# ---------- Шаг 5. Графики ----------
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

ax1.plot(t_r / 60, y_r / 1000, color="tab:orange", linewidth=4, alpha=0.5, label="Миссия (HASI)")
ax1.plot(t_m / 60, y_m / 1000, color="tab:blue", label="Модель")
ax1.set_ylabel("Высота, км")
ax1.legend()

ax2.plot(t_r / 60, -v_r, color="tab:orange", linewidth=4, alpha=0.5, label="Миссия (HASI)")
ax2.plot(t_m / 60, -v_m, color="tab:blue", label="Модель")
ax2.set_yscale("log")
ax2.set_ylabel("Скорость снижения, м/с")
ax2.legend()

ax3.plot(t / 60, delta, color="tab:blue")
ax3.set_ylim(0, 30)                     # пик в момент смены купола выше — обрезаем, чтобы видеть остальное
ax3.set_ylabel("Погрешность δ, %")
ax3.set_xlabel("Время от раскрытия основного купола, мин")

for ax in (ax1, ax2, ax3):
    ax.axvline(switch / 60, color="gray", linewidth=0.8)   # смена купола в модели
    ax.grid(True)

plt.tight_layout()
plt.savefig("data/comparison_titan.png", dpi=150)
print("\nГрафик: data/comparison_titan.png")
