# prepare_titan_density.py — таблица плотности Титана по измерениям HASI
# Вход:  data/HASI_L4_ATMO_PROFILE_DESCEN.TAB
# Выход: data/titan_density_profile.csv
import numpy as np

# ---------- Шаг 1. Чтение ----------
data = np.loadtxt("data/HASI_L4_ATMO_PROFILE_DESCEN.TAB", delimiter=";")
height = data[:, 1]        # м
density = data[:, 4]       # кг/м³
print("Измерений в файле:", len(height))

# ---------- Шаг 2. Медианы по слоям 1 км ----------
layer = np.floor(height / 1000)
rows = []
for n in np.unique(layer):
    in_layer = layer == n
    rows.append((np.median(height[in_layer]), np.median(density[in_layer])))

lowest = np.argmin(height)
rows.insert(0, (height[lowest], density[lowest]))

# ---------- Шаг 3. Продолжение до 160 км (экспонента по точкам выше 120 км) ----------
top = height > 120_000
k, c = np.polyfit(height[top], np.log(density[top]), 1)
rows.append((160_000, np.exp(c + k * 160_000)))
print(f"Шкала высот над 120 км: H = {-1 / k / 1000:.1f} км")

# ---------- Шаг 4. Сохранение ----------
with open("data/titan_density_profile.csv", "w", encoding="utf-8") as f:
    f.write("# Плотность Титана по HASI_L4_ATMO_PROFILE_DESCEN (NASA PDS), медианы по слоям 1 км;\n")
    f.write("# точка 160 км — продолжение экспоненты по измерениям выше 120 км\n")
    f.write("altitude_m,density_kg_m3\n")
    for h, rho in rows:
        f.write(f"{h:.0f},{rho:.6g}\n")
print("Сохранено строк:", len(rows), "-> data/titan_density_profile.csv")
