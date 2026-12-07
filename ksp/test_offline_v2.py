"""
test_offline_v2.py: проверки без KSP. Запуск из папки проекта: py test_offline_v2.py
"""
import sys

from autopilot_v8 import (CHUTE_MIN_PRESSURE_PA, chute_altitudes,
                          load_reference, pressure_profile)

failed = 0


def check(name, ok, detail=""):
    global failed
    if not ok:
        failed += 1
    print(("OK   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def interp(xs, ys, x):
    """Линейная интерполяция ys по xs (xs возрастают)."""
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            f = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + f * (ys[i + 1] - ys[i])
    raise ValueError(f"{x} вне профиля")


ref = load_reference()
prof = ref["atmosphere_profile"]
alts = prof["altitude_m"]
rhos = prof["density_kg_m3"]

# 1. Профиль корректен
check("высоты строго возрастают", all(b > a for a, b in zip(alts, alts[1:])))
check("плотность не возрастает с высотой", all(b <= a for a, b in zip(rhos, rhos[1:])))
check("радиус Tekto 280 км", abs(ref["radius"] - 280000.0) < 1.0, f"{ref['radius']}")

# 2. Давление у поверхности разумное
pres = pressure_profile(alts, rhos, ref["gm"], ref["radius"])
check("давление у поверхности 40–90 кПа", 40000 < pres[0] < 90000, f"{pres[0] / 1000:.1f} кПа")

# 3. Высоты раскрытия: что реально управляет поведением
target, gate, eff = chute_altitudes(ref)
check("высота по давлению 0,04 атм в диапазоне 15–30 км", 15000 < gate < 30000, f"{gate / 1000:.2f} км")
check("эффективная высота = min(плотность, давление)", abs(eff - min(target, gate)) < 1e-6,
      f"{eff / 1000:.2f} км")
check("давление ограничивает раскрытие (gate ниже плотностной высоты)", gate < target)

# 4. Авто-раскрытие на 2500 м должно быть при давлении выше порога
p_2500 = interp(alts, pres, 2500.0)
check("давление на 2500 м выше порога 0,04 атм", p_2500 > CHUTE_MIN_PRESSURE_PA,
      f"{p_2500 / 1000:.1f} кПа")

# Информация, не проверка: плотностная высота зависит от того, какой профиль в reference-файле
print(f"INFO плотностная высота (0,00401 кг/м3): {target / 1000:.2f} км "
      "(не влияет на раскрытие, пока давление ограничивает)")

print()
print(f"Ожидаемая высота раскрытия скриптом: {eff / 1000:.2f} км")
print(f"Итог: {'все проверки пройдены' if failed == 0 else f'провалено проверок: {failed}'}")
sys.exit(1 if failed else 0)