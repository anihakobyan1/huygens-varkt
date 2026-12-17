# prepare_titan_density.py — таблица плотности Титана по измерениям HASI
# Вход:  data/HASI_L4_ATMO_PROFILE_DESCEN.TAB
# Выход: data/titan_density_profile.csv
import numpy as np

# ---------- Шаг 1. Чтение и сортировка по возрастанию высоты ----------
data = np.loadtxt("data/HASI_L4_ATMO_PROFILE_DESCEN.TAB", delimiter=";")
height = data[:, 1]        # м
density = data[:, 4]       # кг/м³

order = np.argsort(height)
height = height[order]
density = density[order]
print("Измерений в файле:", len(height))

# ---------- Шаг 2. Продолжение до 160 км (экспонента по точкам выше 120 км) ----------
top = height > 120_000
k, c = np.polyfit(height[top], np.log(density[top]), 1)
h_160 = 160_000.0
rho_160 = np.exp(c + k * h_160)
print(f"Шкала высот над 120 км: H = {-1 / k / 1000:.1f} км")

height_out = np.append(height, h_160)
density_out = np.append(density, rho_160)

# ---------- Шаг 3. Сохранение ----------
with open("data/titan_density_profile.csv", "w", encoding="utf-8") as f:
    f.write("# Плотность Титана по HASI_L4_ATMO_PROFILE_DESCEN (NASA PDS);\n")
    f.write("# точка 160 км — продолжение экспоненты по измерениям выше 120 км\n")
    f.write("altitude_m,density_kg_m3\n")
    for h, rho in zip(height_out, density_out):
        f.write(f"{h:.1f},{rho:.6g}\n")

print("Сохранено строк:", len(height_out), "-> data/titan_density_profile.csv")
