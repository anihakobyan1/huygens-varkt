"""
autopilot_v8.py: вход «Гюйгенса» на Tekto через kRPC, от телепорта до посадки.

Порядок работы:
  1. Загрузи сейв в полёте, в kRPC нажми Start server.
  2. В Orbit Editor: Mean anomaly = -12.2, Set epoch to now, затем Apply.
     Старт должен быть около 200 км. Если нет, поправь эпоху и Mean anomaly.
  3. Запусти скрипт. Он перечитывает тело (Tekto) и стартует, как только аппарат в полёте.
  4. Разгон включается, только если скорость ниже ENTRY_SPEED_MS * BURN_TRIGGER.
  5. Отстрел ступени двигателей (AG_ENGINE_SEP).
  6. Ниже PROBE_SEP_ALT_M при снижении: отстрел зонда (AG_PROBE_SEP).
  7. Раскрытие парашюта:
     - CHUTE_SCRIPT_DEPLOY = False (по умолчанию): раскрывает игра по deployAltitude,
       который надо поставить в VAB равным ожидаемой высоте (около 22700 м).
       Скрипт только следит за состоянием.
     - CHUTE_SCRIPT_DEPLOY = True: скрипт вызывает deploy() на расчётной высоте.
       По прошлым данным это даёт неполное раскрытие, поэтому по умолчанию выключено.
  8. Состояние парашюта пишется в консоль при каждом изменении и в колонку chute_state телеметрии.

Состояния парашюта в kRPC строчные: stowed, armed, active, semideployed, deployed.

Настройка в VAB:
  - AG_ENGINE_SEP на разделителе ступени двигателей;
  - AG_PROBE_SEP на разделителе Кассини - зонд;
  - парашют на группу не назначать;
  - deployAltitude парашюта = ожидаемая высота (скрипт напечатает её и проверит).

Выходные файлы: data/runs/run_<время>/ (полная копия прогона),
последняя версия в data/: ksp_telemetry.csv, ksp_events.json, ksp_body.json.
"""
import csv
import json
import math
import shutil
import time
from datetime import datetime
from pathlib import Path

import krpc

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUNS = DATA / "runs"
REFERENCE_PATH = DATA / "reference_tekto_profile.json"
DATA.mkdir(exist_ok=True)
RUNS.mkdir(exist_ok=True)

ORBIT_HINT = (
    "Orbit Editor, Tekto: e = 11.97, a = -31006 m, перицентр 340000 m от центра "
    "(60 км над поверхностью); Mean anomaly = -12.2 рад; Set epoch to now перед Apply"
)

# ---- Сценарий ----
ENTRY_SPEED_MS = 2700.0                  # скорость на верхней границе атмосферы, м/с
BURN_TRIGGER = 0.97                      # разгон, только если скорость ниже 97% цели
PROBE_SEP_ALT_M = 200000.0               # отстрел зонда вне атмосферы, м над поверхностью
START_ALT_TOLERANCE_M = 20000.0          # допуск старта от 200 км, иначе предупреждение
CHUTE_MIN_PRESSURE_PA = 0.04 * 101325.0  # minAirPressureToOpen парашюта, Па
TITAN_MAIN_DOME_RHO = 0.004014577471019692  # кг/м3, titan_rho главного купола
CHUTE_SCRIPT_DEPLOY = False              # True: скрипт вызывает deploy(); False: раскрывает игра
CHUTE_DA_TOLERANCE_M = 500.0             # допуск deployAltitude в VAB относительно расчёта

# ---- Action groups (назначить в VAB) ----
AG_ENGINE_SEP = 1
AG_PROBE_SEP = 2
PROBE_CORE_PREFIX = "probeCoreOcto2"

# ---- Состояния парашюта (kRPC отдаёт строчные имена) ----
CHUTE_CLOSED_STATES = ("stowed", "armed", "active")
CHUTE_OPEN_STATES = ("semideployed", "deployed")

BURN_TIMEOUT_S = 600.0
SAS_SETTLE_S = 5.0
WAIT_ORBIT_TIMEOUT_S = 7200.0
WAIT_SEP_TIMEOUT_S = 3600.0
TELEMETRY_DT = 0.1
CONSOLE_DT = 5.0
LAND_HOLD = 2.0
DENSITY_STEP = 500.0

PHASE_DESCENT = 0
PHASE_CHUTE = 1
PHASE_SURFACE = 2
PHASE_NAMES = {
    PHASE_DESCENT: "спуск без парашюта",
    PHASE_CHUTE: "спуск под парашютом",
    PHASE_SURFACE: "на поверхности",
}

FLIGHT_SITUATIONS = ("flying", "sub_orbital", "orbiting")
LANDED_SITUATIONS = ("landed", "splashed")


# ---------- Расчёт высоты парашюта по профилю (чистый Python) ----------

def load_reference():
    if not REFERENCE_PATH.exists():
        raise SystemExit(f"нет {REFERENCE_PATH.name}: скопируй data\\ksp_body.json в "
                         "data\\reference_tekto_profile.json")
    with REFERENCE_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def altitude_where(alts, vals, target):
    """Высота, где значение (убывающее с высотой) равно target: линейная интерполяция."""
    for i in range(len(alts) - 1):
        hi, lo = vals[i], vals[i + 1]
        if hi == lo:
            continue
        if lo <= target <= hi:
            f = (hi - target) / (hi - lo)
            return alts[i] + f * (alts[i + 1] - alts[i])
    raise SystemExit(f"значение {target} не попадает в профиль атмосферы")


def pressure_profile(alts, rhos, gm, radius):
    """Давление по гидростатике, интегрированием сверху вниз; на верхней границе p = 0."""
    n = len(alts)
    g = [gm / (radius + h) ** 2 for h in alts]
    p = [0.0] * n
    for i in range(n - 2, -1, -1):
        dh = alts[i + 1] - alts[i]
        p[i] = p[i + 1] + 0.5 * (rhos[i] * g[i] + rhos[i + 1] * g[i + 1]) * dh
    return p


def chute_altitudes(ref):
    """(высота по плотности Титана, высота по давлению 0,04 атм, эффективная высота раскрытия)."""
    prof = ref["atmosphere_profile"]
    alts = prof["altitude_m"]
    rhos = prof["density_kg_m3"]
    target_alt = altitude_where(alts, rhos, TITAN_MAIN_DOME_RHO)
    pres = pressure_profile(alts, rhos, ref["gm"], ref["radius"])
    gate_alt = altitude_where(alts, pres, CHUTE_MIN_PRESSURE_PA)
    return target_alt, gate_alt, min(target_alt, gate_alt)


# ---------- Работа с KSP ----------

def subtree(part):
    result = []
    stack = list(part.children)
    while stack:
        p = stack.pop()
        result.append(p)
        stack.extend(p.children)
    return result


def find_probe_core(vessel):
    for p in vessel.parts.all:
        if p.name.startswith(PROBE_CORE_PREFIX):
            return p
    return None


def check_probe_has_no_engines(vessel, probe_core):
    probe_dec, best = None, None
    for d in vessel.parts.decouplers:
        below = subtree(d.part)
        if probe_core in below and (best is None or len(below) < best):
            probe_dec, best = d, len(below)
    if probe_dec is None:
        raise SystemExit("разделитель над ядром зонда не найден")
    below = subtree(probe_dec.part)
    names = sorted({e.part.name for e in vessel.parts.engines if e.part in below})
    if names:
        raise SystemExit(f"у зонда есть двигатель(и): {', '.join(names)}. Перенеси их на Кассини.")
    print(f"[проверка] разделитель зонда: {probe_dec.part.name}, двигателей у зонда нет")


def state_name(p):
    return p.state.name.lower()


def chute_state_text(chutes):
    return ",".join(state_name(p) for p in chutes) if chutes else "none"


def check_parachutes(chutes, eff_alt, label):
    """Состояние каждого парашюта. Уже открытый парашют до старта — ошибка сборки."""
    if not chutes:
        raise SystemExit(f"парашютов нет ({label})")
    for p in chutes:
        st = state_name(p)
        da = p.deploy_altitude
        print(f"[парашют {label}] {p.part.name}: state={st}, авто-раскрытие на {da:.0f} м")
        if st in CHUTE_OPEN_STATES:
            raise SystemExit(f"парашют {p.part.name} уже {st} ({label}): пересохрани сборку")
        if st not in CHUTE_CLOSED_STATES:
            raise SystemExit(f"неизвестное состояние парашюта {st}: сообщи, я добавлю его в список")
        if da > eff_alt + 100.0:
            print(f"[ВНИМАНИЕ] авто-раскрытие {da:.0f} м выше расчётной {eff_alt:.0f} м: "
                  "раскроется раньше скрипта. Поставь в VAB deployAltitude около "
                  f"{eff_alt:.0f} м.")
        if not CHUTE_SCRIPT_DEPLOY and abs(da - eff_alt) > CHUTE_DA_TOLERANCE_M:
            print(f"[ВНИМАНИЕ] при CHUTE_SCRIPT_DEPLOY=False deployAltitude {da:.0f} м, "
                  f"ожидается около {eff_alt:.0f} м. Поправь в VAB.")


def chute_open(chutes):
    return any(state_name(p) in CHUTE_OPEN_STATES for p in chutes)


def trigger_ag(vessel, group, label):
    vessel.control.set_action_group(group, True)
    if not vessel.control.get_action_group(group):
        print(f"[ВНИМАНИЕ] группа {group} не включилась при событии «{label}»")
        return False
    print(f"[событие] {label}")
    return True


def wait_for_orbit(vessel):
    print("[ожидание] жду аппарат в полёте (Set epoch to now, затем Apply в Orbit Editor)...")
    t0 = time.time()
    while vessel.situation.name.lower() not in FLIGHT_SITUATIONS:
        if time.time() - t0 > WAIT_ORBIT_TIMEOUT_S:
            raise SystemExit("таймаут: аппарат не перешёл в полёт")
        time.sleep(0.5)
    o = vessel.orbit
    print(f"[орбита] тело {o.body.name}, перицентр {o.periapsis_altitude:.0f} м, "
          f"эксцентриситет {o.eccentricity:.3f}")
    if o.body.name.lower() != "tekto":
        raise SystemExit(f"аппарат на теле {o.body.name}, а не на Tekto: проверь Orbit Editor")
    if abs(o.periapsis_altitude - 60000.0) > 5000.0:
        print("[ВНИМАНИЕ] перицентр не близок к 60 км: проверь элементы в Orbit Editor")


def burn_if_slow(sc, vessel, body):
    frame = body.non_rotating_reference_frame
    v0 = vessel.flight(frame).speed
    if v0 >= ENTRY_SPEED_MS * BURN_TRIGGER:
        print(f"[разгон] скорость {v0:.0f} м/с достаточна (цель {ENTRY_SPEED_MS:.0f}), двигатель не включаю")
        return
    vessel.control.sas = True
    vessel.control.sas_mode = sc.SASMode.prograde
    time.sleep(SAS_SETTLE_S)
    print(f"[разгон] {v0:.0f} -> {ENTRY_SPEED_MS:.0f} м/с, тяга 100%")
    vessel.control.throttle = 1.0
    t0 = time.time()
    try:
        while vessel.flight(frame).speed < ENTRY_SPEED_MS:
            if time.time() - t0 > BURN_TIMEOUT_S:
                print("[ВНИМАНИЕ] таймаут разгона, двигатель выключен")
                break
            time.sleep(0.05)
    finally:
        vessel.control.throttle = 0.0
    print(f"[разгон] стоп: {vessel.flight(frame).speed:.0f} м/с")


def drag_magnitude(flight):
    dx, dy, dz = flight.drag
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def snapshot(name, t, flight, vessel):
    return {
        "event": name,
        "t_s": round(t, 2),
        "altitude_surface_m": round(flight.surface_altitude, 1),
        "altitude_asl_m": round(flight.mean_altitude, 1),
        "speed_ms": round(flight.speed, 3),
        "vertical_speed_ms": round(flight.vertical_speed, 3),
        "horizontal_speed_ms": round(flight.horizontal_speed, 3),
        "mass_kg": round(vessel.mass, 2),
        "density_kgm3": flight.atmosphere_density,
        "throttle": vessel.control.throttle,
    }


def run(sc, vessel, st, eff_alt):
    t0 = st["t0"]

    probe_core = find_probe_core(vessel)
    if probe_core is None:
        raise SystemExit("ядро зонда с префиксом probeCoreOcto2 не найдено")
    if vessel.control.throttle > 0:
        raise SystemExit("двигатель уже работает на старте")
    for g in (AG_ENGINE_SEP, AG_PROBE_SEP):
        if vessel.control.get_action_group(g):
            raise SystemExit(f"группа {g} включена на старте: выключи её в VAB или на сейве")
    check_probe_has_no_engines(vessel, probe_core)
    check_parachutes(list(vessel.parts.parachutes), eff_alt, "до старта")

    print(f"[орбита] ожидаемые элементы: {ORBIT_HINT}")
    wait_for_orbit(vessel)

    body = vessel.orbit.body
    st["body"] = body
    frame = body.reference_frame

    f0 = vessel.flight(frame)
    print(f"[старт] высота {f0.mean_altitude:.0f} м, скорость {f0.speed:.0f} м/с")
    if abs(f0.mean_altitude - PROBE_SEP_ALT_M) > START_ALT_TOLERANCE_M:
        print(f"[ВНИМАНИЕ] старт на {f0.mean_altitude / 1000:.1f} км, а ожидалось около 200 км. "
              "Проверь Set epoch to now и Mean anomaly. Профиль полёта будет другим.")
    st["events"].append(snapshot("start", sc.ut - t0, f0, vessel))

    if f0.mean_altitude >= PROBE_SEP_ALT_M:
        burn_if_slow(sc, vessel, body)
    st["events"].append(snapshot("burn_end", sc.ut - t0, vessel.flight(frame), vessel))

    trigger_ag(vessel, AG_ENGINE_SEP, "отстрел ступени двигателей")
    time.sleep(1.0)
    st["events"].append(snapshot("engine_sep", sc.ut - t0, vessel.flight(frame), vessel))
    vessel.control.sas = True
    vessel.control.sas_mode = sc.SASMode.retrograde

    print(f"[ожидание] отстрел зонда ниже {PROBE_SEP_ALT_M / 1000:.0f} км")
    wait_start = time.time()
    while True:
        flight = vessel.flight(frame)
        if flight.mean_altitude <= PROBE_SEP_ALT_M and flight.vertical_speed < 0:
            break
        if time.time() - wait_start > WAIT_SEP_TIMEOUT_S:
            raise SystemExit("таймаут ожидания отстрела зонда")
        time.sleep(0.05)

    trigger_ag(vessel, AG_PROBE_SEP, f"отстрел зонда на {flight.mean_altitude / 1000:.1f} км")
    time.sleep(1.0)
    vessel = probe_core.vessel
    sc.active_vessel = vessel
    time.sleep(0.3)
    print(f"[инфо] активный аппарат: зонд, масса {vessel.mass:.0f} кг")
    st["events"].append(snapshot("probe_sep", sc.ut - t0, vessel.flight(frame), vessel))

    chutes = list(vessel.parts.parachutes)
    check_parachutes(chutes, eff_alt, "после отстрела")
    mode = "игра по deployAltitude" if not CHUTE_SCRIPT_DEPLOY else "скрипт deploy()"
    print(f"[ожидание] раскрытие парашюта ({mode}): около {eff_alt / 1000:.1f} км, давление >= 0,04 атм")

    airborne = False
    chute_done = False
    last_density_surf = None
    landed_at = None
    last_chute_state = None
    t_desc0 = sc.ut                     # игровое время (не зависит от ускорения игры)
    next_log = 0.0
    next_console = 0.0

    with st["telemetry_path"].open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "t", "altitude_asl_m", "altitude_surface_m", "speed_ms",
            "vertical_speed_ms", "density_kgm3", "dyn_pressure_pa", "drag_n",
            "mass_kg", "phase", "chute_deployed", "shield_on", "throttle", "situation",
            "chute_state",
        ])
        while True:
            now = sc.ut
            t = now - t_desc0
            st["t"] = t
            flight = vessel.flight(frame)
            asl = flight.mean_altitude
            surf = flight.surface_altitude
            vs = flight.vertical_speed
            rho = flight.atmosphere_density
            press = flight.static_pressure
            situation = vessel.situation.name.lower()
            chutes = list(vessel.parts.parachutes)

            if situation in FLIGHT_SITUATIONS:
                airborne = True

            cs = chute_state_text(chutes)
            if cs != last_chute_state:
                print(f"[парашют] состояние {last_chute_state} -> {cs} на {asl:.0f} м, t={t:.1f} с")
                last_chute_state = cs

            opened = chute_open(chutes)
            if not chute_done:
                if opened:
                    chute_done = True
                    st["chute_auto"] = True
                    print(f"[событие] парашют раскрыт игрой на {asl:.0f} м, "
                          f"давление {press:.0f} Па, t={t:.1f} с")
                    st["events"].append(snapshot("chute_auto", now - t0, flight, vessel))
                elif CHUTE_SCRIPT_DEPLOY and chutes and asl <= eff_alt and press >= CHUTE_MIN_PRESSURE_PA:
                    for p in chutes:
                        if state_name(p) in CHUTE_CLOSED_STATES:
                            p.deploy()
                    chute_done = True
                    opened = True
                    print(f"[событие] парашют раскрыт скриптом на {asl / 1000:.2f} км, "
                          f"давление {press:.0f} Па, t={t:.1f} с")
                    st["events"].append(snapshot("chute_deploy", now - t0, flight, vessel))

            if rho > 0 and (last_density_surf is None
                            or abs(surf - last_density_surf) >= DENSITY_STEP):
                st["density"].append((round(surf, 1), rho))
                last_density_surf = surf

            on_ground = situation in LANDED_SITUATIONS
            if airborne and on_ground:
                if landed_at is None:
                    landed_at = t
                    print(f"[событие] посадка, t={t:.1f} с")
                    st["events"].append(snapshot("landing", now - t0, flight, vessel))
                elif t - landed_at >= LAND_HOLD:
                    st["run_ok"] = True
                    break
            else:
                landed_at = None

            if t >= next_log:
                phase = PHASE_SURFACE if on_ground else (PHASE_CHUTE if opened else PHASE_DESCENT)
                w.writerow([
                    f"{t:.2f}", f"{asl:.1f}", f"{surf:.1f}", f"{flight.speed:.2f}",
                    f"{vs:.2f}", f"{rho:.6f}", f"{flight.dynamic_pressure:.3f}",
                    f"{drag_magnitude(flight):.3f}", f"{vessel.mass:.1f}",
                    phase, int(opened), 0, f"{vessel.control.throttle:.3f}", situation, cs,
                ])
                f.flush()
                next_log = t + TELEMETRY_DT

            if t >= next_console:
                descent = max(-vs, 0.05)
                eta_min = surf / descent / 60.0 if surf > 0 else 0.0
                phase_name = PHASE_NAMES[PHASE_CHUTE if opened else PHASE_DESCENT]
                print(f"t={t:7.1f} с | над поверхностью {surf:9.1f} м | "
                      f"скорость {flight.speed:7.2f} м/с | до земли ~{eta_min:6.1f} мин | "
                      f"{phase_name} | {situation}")
                next_console = t + CONSOLE_DT

            time.sleep(0.05)


def save_outputs(st):
    run_dir = st["run_dir"]
    events_path = run_dir / "ksp_events.json"
    with events_path.open("w", encoding="utf-8") as ef:
        json.dump(st["events"], ef, ensure_ascii=False, indent=1)
    shutil.copy(events_path, DATA / "ksp_events.json")

    tel = st["telemetry_path"]
    if tel.exists():
        shutil.copy(tel, DATA / "ksp_telemetry.csv")
    else:
        print("[инфо] телеметрии нет: прогон не дошёл до спуска зонда")

    pts = sorted(st["density"])
    body = st.get("body")
    if body is not None:
        body_info = {
            "name": body.name,
            "gm": body.gravitational_parameter,
            "radius": body.equatorial_radius,
            "source": "KSP, автопилот huygens v8",
            "run_complete": st["run_ok"],
            "chute_auto_opened": st["chute_auto"],
            "chute_script_deploy": CHUTE_SCRIPT_DEPLOY,
            "run_duration_s": round(st["t"], 2),
            "atmosphere_profile": {
                "altitude_m": [round(h, 1) for h, _ in pts],
                "density_kg_m3": [r for _, r in pts],
            },
        }
        body_path = run_dir / "ksp_body.json"
        with body_path.open("w", encoding="utf-8") as bf:
            json.dump(body_info, bf, ensure_ascii=False, indent=1)
        if pts:
            shutil.copy(body_path, DATA / "ksp_body.json")
        else:
            print("[ВНИМАНИЕ] профиль атмосферы пуст: data/ksp_body.json не перезаписан")
    print(f"Сохранено в {run_dir} (run_complete={st['run_ok']})")


def main():
    ref = load_reference()
    target_alt, gate_alt, eff_alt = chute_altitudes(ref)
    print(f"[парашют] по плотности Титана: {target_alt / 1000:.2f} км")
    print(f"[парашют] по давлению 0,04 атм: {gate_alt / 1000:.2f} км")
    print(f"[парашют] ожидаемое раскрытие: {eff_alt / 1000:.2f} км "
          f"({'игра по deployAltitude' if not CHUTE_SCRIPT_DEPLOY else 'скрипт deploy()'})")

    conn = krpc.connect(name="Huygens descent v8")
    sc = conn.space_center
    vessel = sc.active_vessel
    if vessel is None:
        raise SystemExit("нет активного аппарата: загрузи сейв в полёте (не главное меню) и запусти снова")

    run_dir = RUNS / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    st = {
        "events": [], "density": [], "run_ok": False, "t": 0.0,
        "chute_auto": False, "body": None, "t0": sc.ut,
        "run_dir": run_dir, "telemetry_path": run_dir / "ksp_telemetry.csv",
    }
    try:
        run(sc, vessel, st, eff_alt)
    finally:
        save_outputs(st)


if __name__ == "__main__":
    main()