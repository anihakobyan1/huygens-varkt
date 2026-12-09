"""
plot_run.py: графики прогона автопилота «Гюйгенс» на Tekto.

Запуск (из любой папки, в том числе кнопкой Run в VS Code):
  python ksp/plot_run.py                      данные из data/ksp, графики в data/figures
  python ksp/plot_run.py --show               то же и открыть окна с графиками
  python ksp/plot_run.py папка_прогона        другой прогон, графики в папка_прогона/figures

Нужно в папке прогона: ksp_telemetry.csv.
Опционально: ksp_events.json (метки событий), ksp_body.json (профиль атмосферы).
Результат: PNG и summary.txt с ключевыми числами.

Установка один раз: py -m pip install matplotlib
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

CHUTE_GATE_PA = 0.04 * 101325.0

# папка проекта (на уровень выше ksp/) — чтобы запуск работал из любой папки
PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_RUN = PROJECT / "data" / "ksp"
DEFAULT_OUT = PROJECT / "data" / "figures"

# Плотности из event_thresholds.json (titan_rho), для сравнения на профиле Tekto
TITAN_RHO_LINES = [
    ("Титан: главный купол", 0.004014577),
    ("Титан: щит", 0.004801043),
    ("Титан: стаб. купол", 0.016010174),
]

EVENT_RU = {
    "start": "старт",
    "burn_end": "конец разгона",
    "engine_sep": "отстрел двигателя",
    "probe_sep": "отстрел зонда",
    "chute_auto": "раскрытие игрой",
    "chute_deploy": "раскрытие скриптом",
    "landing": "посадка",
}

# kRPC отдаёт 'semi_deployed' (с подчёркиванием), поддерживаем оба варианта
CHUTE_LEVELS = {
    "none": 0, "stowed": 0, "armed": 1, "active": 2,
    "semi_deployed": 3, "semideployed": 3, "deployed": 4, "cut": 5,
}
CHUTE_LEVEL_LABELS = ["stowed", "armed", "active", "semi_deployed", "deployed", "cut"]


def read_telemetry(path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def nums(name):
        out = []
        for r in rows:
            try:
                out.append(float(r[name]))
            except (KeyError, TypeError, ValueError):
                out.append(float("nan"))
        return out

    data = {k: nums(k) for k in (
        "t", "altitude_asl_m", "altitude_surface_m", "speed_ms",
        "vertical_speed_ms", "density_kgm3", "dyn_pressure_pa", "chute_deployed",
    )}
    data["situation"] = [r.get("situation", "") for r in rows]
    data["chute_state"] = [r.get("chute_state", "") for r in rows]
    return data


def read_events(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_body(path):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def aligned_events(events):
    """Времена событий переводим в отсчёт телеметрии: ноль = отстрел зонда."""
    probe = next((e for e in events if e.get("event") == "probe_sep"), None)
    offset = probe["t_s"] if probe else 0.0
    out = []
    for e in events:
        name = e.get("event", "")
        out.append({
            "name": name,
            "label": EVENT_RU.get(name, name),
            "t": e.get("t_s", 0.0) - offset,
            "alt_km": e.get("altitude_surface_m", float("nan")) / 1000.0,
            "speed": e.get("speed_ms", float("nan")),
        })
    return out


def pressure_from_profile(alts, rhos, gm, radius):
    n = len(alts)
    g = [gm / (radius + h) ** 2 for h in alts]
    p = [0.0] * n
    for i in range(n - 2, -1, -1):
        p[i] = p[i + 1] + 0.5 * (rhos[i] * g[i] + rhos[i + 1] * g[i + 1]) * (alts[i + 1] - alts[i])
    return p


def altitude_at(alts, vals, target):
    for i in range(len(alts) - 1):
        a, b = vals[i], vals[i + 1]
        if a == b:
            continue
        if min(a, b) <= target <= max(a, b):
            f = (target - a) / (b - a)
            return alts[i] + f * (alts[i + 1] - alts[i])
    return None


def altitude_value(alts, vals, h):
    """Значение профиля (vals) на высоте h, линейная интерполяция по alts (возрастают)."""
    for i in range(len(alts) - 1):
        if alts[i] <= h <= alts[i + 1]:
            f = (h - alts[i]) / (alts[i + 1] - alts[i])
            return vals[i] + f * (vals[i + 1] - vals[i])
    return None


def mark_events(axes, events):
    top = axes[0]
    ymax = top.get_ylim()[1]
    for e in events:
        if e["t"] < 0:
            continue  # события до отстрела зонда не на оси времени зонда
        for ax in axes:
            ax.axvline(e["t"], ls="--", lw=0.8, color="gray")
        top.annotate(e["label"], xy=(e["t"], ymax), rotation=90, va="top", ha="right",
                     fontsize=8, color="dimgray")


def save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(out_dir / name, dpi=150)
    print(f"сохранено: {name}")


def plot_time(data, events, out_dir):
    t = data["t"]
    alt = [a / 1000.0 for a in data["altitude_surface_m"]]
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    a1.plot(t, alt, color="tab:blue")
    a1.set_ylabel("Высота над поверхностью, км")
    a1.grid(alpha=0.3)
    a2.plot(t, data["speed_ms"], color="tab:red")
    a2.set_ylabel("Скорость, м/с")
    a2.set_xlabel("Время от отстрела зонда, с")
    a2.grid(alpha=0.3)
    mark_events([a1, a2], events)
    save(fig, out_dir, "01_vysota_skorost_vremya.png")
    plt.close(fig)


def plot_speed_altitude(data, out_dir):
    alt = [a / 1000.0 for a in data["altitude_surface_m"]]
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.plot(data["speed_ms"], alt, color="tab:red")
    ax.set_xlabel("Скорость, м/с")
    ax.set_ylabel("Высота над поверхностью, км")
    ax.set_title("Скорость от высоты (спуск зонда)")
    ax.grid(alpha=0.3)
    save(fig, out_dir, "02_skorost_ot_vysoty.png")
    plt.close(fig)


def plot_vs_and_q(data, out_dir):
    alt = [a / 1000.0 for a in data["altitude_surface_m"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    a1.plot(data["vertical_speed_ms"], alt, color="tab:green")
    a1.set_xlabel("Вертикальная скорость, м/с")
    a1.set_ylabel("Высота над поверхностью, км")
    a1.grid(alpha=0.3)
    a2.plot(data["dyn_pressure_pa"], alt, color="tab:purple")
    a2.set_xlabel("Динамическое давление, Па")
    a2.grid(alpha=0.3)
    q = [(q_, h) for q_, h in zip(data["dyn_pressure_pa"], alt) if q_ == q_]
    if q:
        q_max, h_at = max(q)
        a2.annotate(f"max q = {q_max:.0f} Па", xy=(q_max, h_at), fontsize=9)
    save(fig, out_dir, "03_vertikalnaya_skorost_i_q.png")
    plt.close(fig)


def plot_density(data, body, out_dir):
    if body is None:
        print("пропущено: нет ksp_body.json")
        return
    prof = body["atmosphere_profile"]
    alts_km = [h / 1000.0 for h in prof["altitude_m"]]
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.plot(prof["density_kg_m3"], alts_km, label="профиль Tekto (ksp_body.json)")
    alt_meas = [a / 1000.0 for a in data["altitude_surface_m"]]
    ax.scatter(data["density_kgm3"], alt_meas, s=2, color="tab:orange", label="измерено в полёте")
    for name, rho in TITAN_RHO_LINES:
        ax.axvline(rho, ls=":", color="gray", lw=1)
        ax.text(rho, max(alts_km) * 0.95, name, rotation=90, fontsize=7, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("Плотность, кг/м³ (лог.)")
    ax.set_ylabel("Высота над поверхностью, км")
    ax.set_title("Плотность атмосферы Tekto")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    save(fig, out_dir, "04_plotnost_profil.png")
    plt.close(fig)


def plot_pressure(data, body, out_dir):
    if body is None:
        print("пропущено: нет ksp_body.json")
        return
    prof = body["atmosphere_profile"]
    alts = prof["altitude_m"]
    rhos = prof["density_kg_m3"]
    pres = pressure_from_profile(alts, rhos, body["gm"], body["radius"])
    gate_alt = altitude_at(alts, pres, CHUTE_GATE_PA)
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.plot([p / 1000.0 for p in pres], [h / 1000.0 for h in alts], label="расчёт по профилю")
    ax.axvline(CHUTE_GATE_PA / 1000.0, ls="--", color="tab:red",
               label="порог 0,04 атм (4053 Па)")
    if gate_alt is not None:
        ax.axhline(gate_alt / 1000.0, ls=":", color="tab:red")
        ax.text(ax.get_xlim()[1] * 0.5, gate_alt / 1000.0, f" {gate_alt / 1000:.2f} км",
                color="tab:red", va="bottom", fontsize=9)
    opened = [i for i, v in enumerate(data["chute_deployed"]) if v == 1.0]
    if opened:
        h_open = data["altitude_surface_m"][opened[0]]
        p_open = altitude_value(alts, pres, h_open)
        if p_open is not None:
            ax.scatter([p_open / 1000.0], [h_open / 1000.0], color="black", zorder=5,
                       label="раскрытие в полёте")
    ax.set_xlabel("Давление, кПа")
    ax.set_ylabel("Высота над поверхностью, км")
    ax.set_title("Давление по высоте и порог раскрытия парашюта")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, out_dir, "05_davlenie_parashyut.png")
    plt.close(fig)


def plot_chute_states(data, events, out_dir):
    t = data["t"]
    if any(data["chute_state"]):
        levels = [CHUTE_LEVELS.get(s, 0) for s in data["chute_state"]]
    else:
        levels = [int(v) * 4 if v == v else 0 for v in data["chute_deployed"]]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.step(t, levels, where="post", color="tab:purple")
    ax.set_yticks(range(len(CHUTE_LEVEL_LABELS)))
    ax.set_yticklabels(CHUTE_LEVEL_LABELS)
    ax.set_xlabel("Время от отстрела зонда, с")
    ax.set_title("Состояние парашюта")
    ax.grid(alpha=0.3)
    mark_events([ax], events)
    save(fig, out_dir, "06_sostoyanie_parashyuta.png")
    plt.close(fig)


def write_summary(data, events, body, out_dir):
    t = data["t"]
    alt = data["altitude_surface_m"]
    spd = data["speed_ms"]
    lines = []
    lines.append(f"длительность спуска зонда: {t[-1]:.1f} с")

    q_vals = [(q, h) for q, h in zip(data["dyn_pressure_pa"], alt) if q == q]
    if q_vals:
        q_max, h_q = max(q_vals)
        lines.append(f"максимум динамического давления: {q_max:.0f} Па на {h_q / 1000:.2f} км")

    open_idx = [i for i, v in enumerate(data["chute_deployed"]) if v == 1.0]
    if open_idx:
        i = open_idx[0]
        lines.append(f"парашют открыт на {alt[i] / 1000:.2f} км, t={t[i]:.1f} с, "
                     f"скорость {spd[i]:.1f} м/с")
    else:
        lines.append("парашют в телеметрии не открыт")

    land_idx = [i for i, s in enumerate(data["situation"]) if s in ("landed", "splashed")]
    if land_idx:
        lines.append(f"посадка: t={t[land_idx[0]]:.1f} с, скорость {spd[land_idx[0]]:.2f} м/с")

    low = [i for i, h in enumerate(alt) if h == h and h <= 1000.0]
    if low:
        i = low[0]
        lines.append(f"первая точка ниже 1 км: t={t[i]:.1f} с, скорость {spd[i]:.2f} м/с")

    probe = next((e for e in events if e.get("event") == "probe_sep"), None)
    if probe:
        lines.append(f"отстрел зонда: {probe['altitude_surface_m'] / 1000:.2f} км, "
                     f"скорость {probe['speed_ms']:.1f} м/с, масса {probe['mass_kg']:.0f} кг")

    if body is not None:
        lines.append(f"run_complete: {body.get('run_complete')}")
        lines.append(f"авто-раскрытие игрой: {body.get('chute_auto_opened')}")

    text = "\n".join(lines)
    (out_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Графики прогона автопилота «Гюйгенс»")
    ap.add_argument("run_dir", nargs="?", default=None,
                    help="папка прогона (по умолчанию data/ksp)")
    ap.add_argument("--show", action="store_true", help="показать окна с графиками")
    args = ap.parse_args()

    if args.run_dir is None:
        run, out_dir = DEFAULT_RUN, DEFAULT_OUT
    else:
        run = Path(args.run_dir)
        out_dir = run / "figures"
    tel_path = run / "ksp_telemetry.csv"
    if not tel_path.exists():
        raise SystemExit(f"нет {tel_path}: прогон не дошёл до спуска зонда")

    data = read_telemetry(tel_path)
    raw_events = read_events(run / "ksp_events.json")
    events = aligned_events(raw_events)
    body = read_body(run / "ksp_body.json")

    out_dir.mkdir(parents=True, exist_ok=True)

    plot_time(data, events, out_dir)
    plot_speed_altitude(data, out_dir)
    plot_vs_and_q(data, out_dir)
    plot_density(data, body, out_dir)
    plot_pressure(data, body, out_dir)
    plot_chute_states(data, events, out_dir)
    write_summary(data, raw_events, body, out_dir)

    print(f"\nГрафики и summary.txt: {out_dir}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()