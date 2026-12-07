"""
test_ksp_chute_v2.py: проверка в KSP. Запуск: py test_ksp_chute_v2.py

Перед запуском:
  - сейв загружен (можно на стартовой площадке, для этой проверки подходит);
  - в kRPC нажат «Start server».
Только читает состояние, ничего не меняет.
"""
import sys

import krpc

CLOSED = ("stowed", "active")
OPEN = ("semideployed", "deployed")

conn = krpc.connect(name="chute check v2")
sc = conn.space_center
vessel = sc.active_vessel

if vessel is None:
    print("FAIL: нет активного аппарата.")
    print("  Загрузи сейв в полёте (не в главном меню) и проверь, что в kRPC нажат Start server.")
    sys.exit(1)

body = vessel.orbit.body
print(f"INFO аппарат: {vessel.name}")
print(f"INFO масса {vessel.mass:.0f} кг, ситуация {vessel.situation.name.lower()}, тело {body.name}")
print(f"INFO гравитация у поверхности {body.surface_gravity:.2f} м/с²")
if body.name.lower() != "tekto":
    print("INFO тело не Tekto: для проверки парашюта это нормально, для полёта на Tekto — нет")

chutes = list(vessel.parts.parachutes)
if not chutes:
    print("FAIL парашютов у активного аппарата нет.")
    print("  Если зонд уже отстрелен, переключись на зонд или запусти тест до отстрела.")
    sys.exit(1)

all_ok = True
for p in chutes:
    state = p.state.name.lower()          # kRPC отдаёт 'stowed', 'active', ...
    da = p.deploy_altitude
    if state in CLOSED:
        ok = True
    elif state in OPEN:
        ok = False
    else:
        ok = False
    all_ok = all_ok and ok
    print(f"{'OK  ' if ok else 'FAIL'} {p.part.name}: state={state}, авто-раскрытие на {da:.0f} м")
    if state in OPEN:
        print("     парашют уже раскрыт: пересохрани сборку до старта")

print()
if all_ok:
    print("Тест пройден. Парашют в состоянии stowed или active, скрипт сможет им управлять.")
else:
    print("Тест не пройден. Исправь состояние парашюта перед запуском автопилота.")
sys.exit(0 if all_ok else 1)