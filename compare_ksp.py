# compare_ksp.py — сравнение математической модели с полётом в KSP (Tekto)
#
# Вход:  data/ksp/theoretical_ksp.csv  (ksp_model.py)
#        data/ksp/ksp_game_time.csv    (ksp_model.py: запись KSP в игровом времени)
# Выход: data/ksp/comparison_ksp.png и числа для п. 3.5 отчёта
#
# Погрешности (формулы 9 и 10 отчёта), V — полная скорость:
#     δ(t) = |V_модель(t) − V_KSP(t)| / |V_модель(t)| · 100 %
#     RMSE = √( среднее( (h_модель − h_KSP)² ) )
import numpy as np
import matplotlib.pyplot as plt

# ---------- Шаг 1. Читаем ----------
model = np.loadtxt("data/ksp/theoretical_ksp.csv", delimiter=",", skiprows=1)
t_m, h_m, V_m, stage_m = model[:, 0], model[:, 1], model[:, 4], model[:, 5]
ksp = np.loadtxt("data/ksp/ksp_game_time.csv", delimiter=",", skiprows=1)
t_k, h_k, V_k, stage_k = ksp[:, 0], ksp[:, 1], ksp[:, 4], ksp[:, 5]

# ---------- Шаг 2. Модель — в те же моменты, что запись KSP ----------
common = t_k <= t_m[-1]
t = t_k[common]
h_real, V_real = h_k[common], V_k[common]
h_model = np.interp(t, t_m, h_m)
V_model = np.interp(t, t_m, V_m)

# ---------- Шаг 3. Погрешности ----------
delta = np.abs(V_model - V_real) / np.abs(V_model) * 100       # формула (9), %
rmse_h = np.sqrt(np.mean((h_model - h_real) ** 2))             # формула (10), м
rmse_V = np.sqrt(np.mean((V_model - V_real) ** 2))

# моменты смены этапов
switch_m = [t_m[np.argmax(stage_m == n)] for n in (2, 3)]
switch_k = [t_k[np.argmax(stage_k == n)] for n in (2, 3)]
# участок между полным раскрытием купола в модели и в KSP (+30 с на наполнение купола в игре):
# здесь один аппарат уже под куполом, а другой ещё нет, и скорости отличаются в разы
gap_from, gap_to = min(switch_m[1], switch_k[1]), max(switch_m[1], switch_k[1]) + 30
gap = (t >= gap_from) & (t <= gap_to)

print("                                   Модель        KSP")
print(f"Полураскрытие купола, с         {switch_m[0]:8.0f}   {switch_k[0]:8.0f}")
print(f"Полное раскрытие купола, с      {switch_m[1]:8.0f}   {switch_k[1]:8.0f}")
print(f"Время спуска, с                 {t_m[-1]:8.0f}   {t_k[-1]:8.0f}"
      f"   (расхождение {abs(t_m[-1] - t_k[-1]) / t_k[-1] * 100:.1f} %)")
print(f"Скорость посадки, м/с           {V_m[-1]:8.2f}   {V_k[-1]:8.2f}")
print(f"\nRMSE по высоте:   {rmse_h:.0f} м")
print(f"RMSE по скорости: {rmse_V:.2f} м/с")
print(f"δ по скорости: медиана {np.median(delta):.1f} %, 95 % точек — меньше {np.percentile(delta, 95):.1f} %")
print(f"   без участка несовпадения момента раскрытия ({gap_to - gap_from:.0f} с): "
      f"медиана {np.median(delta[~gap]):.1f} %, максимум {delta[~gap].max():.1f} %")

# ---------- Шаг 4. Графики ----------
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

ax1.plot(t_k / 60, h_k / 1000, color="tab:orange", linewidth=4, alpha=0.5, label="KSP (Tekto)")
ax1.plot(t_m / 60, h_m / 1000, color="tab:blue", label="Модель")
ax1.set_ylabel("Высота над уровнем моря, км")
ax1.legend()

ax2.plot(t_k / 60, V_k, color="tab:orange", linewidth=4, alpha=0.5, label="KSP (Tekto)")
ax2.plot(t_m / 60, V_m, color="tab:blue", label="Модель")
ax2.set_yscale("log")
ax2.set_ylabel("Скорость, м/с")
ax2.legend()

ax3.plot(t / 60, delta, color="tab:blue")
ax3.set_ylim(0, 30)                 # пик при разном моменте раскрытия купола выше — обрезаем
ax3.set_ylabel("Погрешность δ, %")
ax3.set_xlabel("Время от отделения зонда, мин (игровое)")

for ax in (ax1, ax2, ax3):
    for x in switch_k:
        ax.axvline(x / 60, color="gray", linewidth=0.8)     # смена этапов в KSP
    ax.grid(True)

plt.tight_layout()
plt.savefig("data/ksp/comparison_ksp.png", dpi=150)
print("\nГрафик: data/ksp/comparison_ksp.png")
