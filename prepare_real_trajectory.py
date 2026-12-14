# prepare_real_trajectory.py — реальная траектория спуска «Гюйгенса» по измерениям HASI
# Вход:  data/HASI_L4_ALTITUDE_PROFILE.TAB
# Выход: data/real_trajectory.csv — time (с от T0), altitude (м), velocity (м/с)
import numpy as np

# ---------- Шаг 1. Чтение ----------
data = np.loadtxt("data/HASI_L4_ALTITUDE_PROFILE.TAB", delimiter=";")
time_ms = data[:, 0]
height = data[:, 1]

# ---------- Шаг 2. Только спуск на парашютах (после сброса времени) ----------
reset = np.where(np.diff(time_ms) < 0)[0][0]
t = time_ms[reset + 1:] / 1000
h = height[reset + 1:]
print(f"Спуск на парашютах: {len(t)} измерений, от {h[0] / 1000:.1f} км до {h[-1]:.0f} м за {t[-1]:.0f} с")

# ---------- Шаг 3. Равномерная сетка 1 с ----------
t_grid = np.arange(0, t[-1], 1.0)
h_grid = np.interp(t_grid, t, h)

# ---------- Шаг 4. Скорость: центральная разность v(t) = (h(t+7) − h(t−7)) / 14 ----------
step = 7
h_after = np.interp(t_grid + step, t, h)
h_before = np.interp(t_grid - step, t, h)
v_grid = (h_after - h_before) / (2 * step)

# ---------- Шаг 5. Убираем дыры в данных, первые 7 с и последние 50 м ----------
def gap_at(times):
    after = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
    return t[after] - t[after - 1]


# дыры проверяем в самой точке и в точках t − 7 и t + 7, по которым считается скорость
good = (gap_at(t_grid) < 10) & (gap_at(t_grid - step) < 10) & (gap_at(t_grid + step) < 10) \
       & (h_grid > 50) & (t_grid >= step)
t_grid, h_grid, v_grid = t_grid[good], h_grid[good], v_grid[good]
print(f"Убрано точек в дырах данных: {np.sum(~good)}")

# ---------- Шаг 6. Сохранение ----------
with open("data/real_trajectory.csv", "w", encoding="utf-8") as f:
    f.write("time,altitude,velocity\n")
    for ti, hi, vi in zip(t_grid, h_grid, v_grid):
        f.write(f"{ti:.0f},{hi:.1f},{vi:.3f}\n")
print(f"Посадка через {t[-1] / 60:.1f} мин. Сохранено строк: {len(t_grid)} -> data/real_trajectory.csv")
