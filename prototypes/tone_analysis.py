"""
tone_bandpass_analysis.py

Análisis de multitone con dos configuraciones:
- Modo 'ideal'
- Modo 'prod' (producción)

Uso por consola:
    python tone_bandpass_analysis.py ideal
    python tone_bandpass_analysis.py prod
"""

from __future__ import annotations
from typing import Iterable, Dict, Any, Optional, List
import sys

import numpy as np
import soundfile as sf


# ================================================================
#  PERFILES / CONFIGURACIONES
# ================================================================
FREQS_NOMINAL = (500.0, 1000.0, 2000.0, 7000.0)

# --- Modo IDEAL ---
# Aquí puedes poner valores "teóricos" o de laboratorio.
# Ejemplo: todos alrededor de -15 dBFS (ajusta a lo que te interese).
IDEAL_LEVELS_DBFS: Dict[float, float] = {
    500.0: -15.0,
    1000.0: -15.0,
    2000.0: -15.0,
    7000.0: -15.0,
}

# --- Modo PRODUCCIÓN ---
# Basado en los valores que has medido:
# 500.0 Hz -> -49.17 dBFS, 500.08 Hz
# 1000.0 Hz -> -15.77 dBFS, 1000.13 Hz
# 2000.0 Hz -> -39.06 dBFS, 2000.31 Hz
# 7000.0 Hz -> -41.95 dBFS, 7001.08 Hz
PROD_LEVELS_DBFS: Dict[float, float] = {
    500.0: -49.17,
    1000.0: -15.77,
    2000.0: -39.06,
    7000.0: -41.95,
}

CONFIGS = {
    "ideal": {
        "name": "IDEAL",
        "freqs_nominal": FREQS_NOMINAL,
        "target_levels_dbfs": IDEAL_LEVELS_DBFS,
        "target_tol_db": 7.0,          # ±5 dB respecto al nivel ideal
        "freq_tol_hz": 5.0,            # ±5 Hz
        "freq_tol_rel": 0.005,         # 0.5 %
        "balance_tol_db": 6.0,         # equilibrio respecto a la media
        # En ideal NO usamos patrón de producción
        "ref_balance_levels_dbfs": None,
        "balance_pattern_tol_db": 0.0,  # no se usa
    },
    "prod": {
        "name": "PRODUCCIÓN",
        "freqs_nominal": FREQS_NOMINAL,
        "target_levels_dbfs": PROD_LEVELS_DBFS,
        "target_tol_db": 2.0,          # ±2 dB respecto a tus niveles de prod
        "freq_tol_hz": 1.0,            # ±1 Hz
        "freq_tol_rel": 0.001,         # 0.1 %
        # Este balance_tol_db solo se usa como respaldo genérico
        "balance_tol_db": 6.0,
        # En prod SÍ usamos patrón de producción para el equilibrio
        "ref_balance_levels_dbfs": PROD_LEVELS_DBFS,
        "balance_pattern_tol_db": 2.0,  # ±2 dB respecto al patrón
    },
}


# ================================================================
#  Estimación de picos de frecuencia
# ================================================================
def _estimate_peak_freqs(
    x: np.ndarray,
    fs: int,
    freqs_nominal: Iterable[float],
    search_width_hz: float = 10.0,
) -> List[float]:
    """
    Estima, para cada frecuencia nominal, la frecuencia real del pico más
    cercano en el espectro de la señal.
    """
    x = np.asarray(x, dtype=np.float64)
    N = x.shape[0]

    # Ventana Hann para reducir fugas en la FFT
    window = np.hanning(N)
    xw = x * window

    # FFT real (solo parte positiva)
    X = np.fft.rfft(xw)
    mag = np.abs(X)
    n_bins = mag.shape[0]

    freqs_nominal = [float(f) for f in freqs_nominal]
    freqs_est = []

    eps = 1e-20

    for f0 in freqs_nominal:
        # Banda de búsqueda en Hz
        f_min = max(0.0, f0 - search_width_hz)
        f_max = min(fs / 2.0, f0 + search_width_hz)

        # Índices en la FFT
        k_min = int(np.floor(f_min * N / fs))
        k_max = int(np.ceil(f_max * N / fs))
        k_min = max(0, k_min)
        k_max = min(n_bins - 1, k_max)

        if k_max <= k_min:
            # Ventana degenerada -> usamos el bin más cercano a f0
            k_peak = int(round(f0 * N / fs))
            k_peak = max(0, min(n_bins - 1, k_peak))
            freqs_est.append(k_peak * fs / N)
            continue

        # Máximo de magnitud en la ventana
        mag_slice = mag[k_min : k_max + 1]
        k_peak_local = int(np.argmax(mag_slice))
        k_peak = k_min + k_peak_local

        # Interpolación parabólica alrededor del pico
        if 1 <= k_peak <= n_bins - 2:
            y1 = np.log(mag[k_peak - 1] + eps)
            y2 = np.log(mag[k_peak]     + eps)
            y3 = np.log(mag[k_peak + 1] + eps)

            denom = (y1 - 2.0 * y2 + y3)
            if abs(denom) > 1e-12:
                delta = 0.5 * (y1 - y3) / denom
            else:
                delta = 0.0
            k_ref = k_peak + delta
        else:
            k_ref = float(k_peak)

        f_real = k_ref * fs / N
        freqs_est.append(f_real)

    return freqs_est


# ================================================================
#  Función principal de análisis
# ================================================================
def analyze_multitone_wav(
    input_wav_path: str,
    freqs_nominal: Iterable[float],
    fs_expected: Optional[int] = None,
    channel: Optional[int] = None,
    auto_tune_freqs: bool = True,
    search_width_hz: float = 10.0,
    #
    # parámetros genéricos (amplios)
    rms_min_dbfs: float = -90.0,
    rms_max_dbfs: float = 0.0,
    #
    # específicos por perfil
    balance_tol_db: float = 4.0,
    freq_tol_hz: float = 3.0,
    freq_tol_rel: float = 0.005,
    target_levels_dbfs: Optional[Dict[float, float]] = None,
    target_tol_db: float = 2.0,
    use_target_levels: bool = True,
    # referencia para equilibrio tipo "producción"
    ref_balance_levels_dbfs: Optional[Dict[float, float]] = None,
    balance_pattern_tol_db: float = 2.0,
) -> Dict[str, Any]:

    # 1. Leer WAV
    data, fs_int = sf.read(input_wav_path, always_2d=False)
    fs = float(fs_int)

    if fs_expected is not None and fs != fs_expected:
        raise ValueError(
            f"Frecuencia de muestreo inesperada: {fs} Hz. "
            f"Se esperaba {fs_expected} Hz."
        )

    if np.ndim(data) == 1:
        x = data.astype(np.float64)
    else:
        if channel is not None:
            if channel < 0 or channel >= data.shape[1]:
                raise ValueError(
                    f"Canal {channel} fuera de rango para archivo con "
                    f"{data.shape[1]} canales."
                )
            x = data[:, channel].astype(np.float64)
        else:
            x = np.mean(data, axis=1).astype(np.float64)

    N = x.shape[0]
    if N < 2:
        raise ValueError("La señal es demasiado corta (N < 2).")

    freqs_nominal = [float(f) for f in freqs_nominal]

    # 2. Estimar frecuencias reales
    if auto_tune_freqs:
        freqs_used = _estimate_peak_freqs(
            x, int(fs), freqs_nominal, search_width_hz=search_width_hz
        )
    else:
        freqs_used = freqs_nominal

    # 3. Lock-in por tono
    n = np.arange(N, dtype=np.float64)
    A_list = []
    tones_info: Dict[float, Dict[str, Any]] = {}

    for f_est in freqs_used:
        omega = 2.0 * np.pi * f_est / fs
        cos_ref = np.cos(omega * n)
        sin_ref = np.sin(omega * n)

        I = (2.0 / N) * np.sum(x * cos_ref)
        Q = (2.0 / N) * np.sum(x * sin_ref)

        A = np.hypot(I, Q)          # amplitud pico
        A_rms = A / np.sqrt(2.0)    # RMS
        A_list.append(A_rms)

        tones_info[f_est] = {"f_est": f_est, "A": A, "A_rms": A_rms}

    A_array = np.array(A_list, dtype=np.float64)

    # 4. Amplitud en dBFS
    eps = 1e-20
    A_rms_dbfs = 20.0 * np.log10(A_array + eps)
    amp_abs_ok_flags = (A_rms_dbfs >= rms_min_dbfs) & (A_rms_dbfs <= rms_max_dbfs)

    # 5. Equilibrio entre tonos (dos enfoques)
    # 5.a) Equilibrio genérico (respecto a la media propia)
    A_mean = float(np.mean(A_array))
    if A_mean <= 0:
        A_rel_db = np.full_like(A_array, np.nan)
        amp_balance_ok_flags = np.zeros_like(A_array, dtype=bool)
    else:
        ratios = A_array / A_mean
        A_rel_db = 20.0 * np.log10(ratios + eps)
        amp_balance_ok_flags = np.abs(A_rel_db) <= balance_tol_db

    # 5.b) Equilibrio relativo a patrón de referencia (modo prod)
    balance_pattern_offsets = None
    amp_balance_pattern_ok_flags = None

    if ref_balance_levels_dbfs is not None:
        # Vector de niveles de referencia (en dBFS) en el orden de freqs_nominal
        ref_levels = np.array(
            [ref_balance_levels_dbfs[f] for f in freqs_nominal],
            dtype=np.float64,
        )
        ref_mean = float(np.mean(ref_levels))
        ref_rel = ref_levels - ref_mean          # patrón de offsets de referencia

        meas_levels = A_rms_dbfs                 # niveles medidos
        meas_mean = float(np.mean(meas_levels))
        meas_rel = meas_levels - meas_mean       # offsets medidos

        balance_pattern_offsets = meas_rel - ref_rel  # diferencia de patrón (dB)
        amp_balance_pattern_ok_flags = (
            np.abs(balance_pattern_offsets) <= balance_pattern_tol_db
        )

    # 6. Frecuencia
    freq_ok_flags = []
    delta_f_list = []
    for f0_nom, f_est in zip(freqs_nominal, freqs_used):
        delta_f = f_est - f0_nom
        delta_f_list.append(delta_f)
        tol = max(freq_tol_hz, abs(f0_nom) * freq_tol_rel)
        freq_ok_flags.append(abs(delta_f) <= tol)

    freq_ok_flags = np.array(freq_ok_flags, dtype=bool)
    delta_f_array = np.array(delta_f_list, dtype=np.float64)

    # 7. Construir resultado
    result_tones: Dict[float, Dict[str, Any]] = {}
    overall_ok = True

    for idx, f0_nom in enumerate(freqs_nominal):
        f_est = freqs_used[idx]
        A = tones_info[f_est]["A"]
        A_rms = tones_info[f_est]["A_rms"]
        A_rms_db = float(A_rms_dbfs[idx])
        A_rel = float(A_rel_db[idx])

        amp_abs_ok = bool(amp_abs_ok_flags[idx])

        # Equilibrio genérico (respecto a la media)
        bal_ok_generic = bool(amp_balance_ok_flags[idx])

        # Equilibrio por patrón (si existe)
        if amp_balance_pattern_ok_flags is not None:
            bal_ok = bool(amp_balance_pattern_ok_flags[idx])
            bal_pattern_offset = float(balance_pattern_offsets[idx])
        else:
            bal_ok = bal_ok_generic
            bal_pattern_offset = None

        freq_ok = bool(freq_ok_flags[idx])

        # Chequeo amplitud vs nivel objetivo
        ideal_level = None
        amp_target_ok = None
        if target_levels_dbfs is not None and f0_nom in target_levels_dbfs:
            ideal_level = float(target_levels_dbfs[f0_nom])
            diff_db = A_rms_db - ideal_level
            amp_target_ok = abs(diff_db) <= target_tol_db

        # Lógica final de OK por tono
        if use_target_levels and target_levels_dbfs is not None and f0_nom in target_levels_dbfs:
            # Modo con niveles objetivo:
            # - amplitud cerca del objetivo
            # - frecuencia dentro de tolerancia
            # - equilibrio (genérico o patrón, según modo)
            tone_ok = bool(
                (amp_target_ok is not None and amp_target_ok)
                and freq_ok
                and bal_ok
            )
        else:
            # Respaldo: lógica genérica
            tone_ok = bool(amp_abs_ok and bal_ok_generic and freq_ok)

        overall_ok = overall_ok and tone_ok

        result_tones[f0_nom] = {
            "f_est": float(f_est),
            "delta_f": float(delta_f_array[idx]),
            "freq_tol_hz_used": float(
                max(freq_tol_hz, abs(f0_nom) * freq_tol_rel)
            ),
            "freq_ok": freq_ok,

            "A": float(A),
            "A_rms": float(A_rms),
            "A_rms_dbfs": A_rms_db,
            "amp_abs_ok": amp_abs_ok,

            "A_rel_db": A_rel,
            "balance_tol_db": float(balance_tol_db),
            "amp_balance_ok": bal_ok,  # ya sea genérico o patrón

            "ideal_level_dbfs": ideal_level,
            "target_tol_db": float(target_tol_db) if ideal_level is not None else None,
            "amp_target_ok": amp_target_ok,

            "balance_pattern_offset_db": bal_pattern_offset,
            "balance_pattern_tol_db": float(balance_pattern_tol_db)
                                       if balance_pattern_offsets is not None else None,

            "tone_ok": tone_ok,
        }

    result: Dict[str, Any] = {
        "fs": fs,
        "n_samples": int(N),
        "freqs_nominal": freqs_nominal,
        "freqs_estimated": freqs_used,
        "tones": result_tones,
        "overall_ok": bool(overall_ok),
    }
    return result


# ================================================================
#  MAIN: selección de modo por consola
# ================================================================
if __name__ == "__main__":
    # Ruta al WAV a analizar (CÁMBIALA POR LA TUYA)
    WAV_TEST = r"C:\Users\jesus.garcia\Documents\prueba_sonido\prototypes\audios_rec\sound_bandpass.wav"

    # Leer modo desde línea de comandos
    if len(sys.argv) >= 2:
        mode_arg = sys.argv[1].lower()
    else:
        mode_arg = "ideal"  # por defecto

    if mode_arg not in CONFIGS:
        print("Modo no reconocido. Usa:")
        print("   python tone_bandpass_analysis.py ideal")
        print("   python tone_bandpass_analysis.py prod")
        sys.exit(1)

    cfg = CONFIGS[mode_arg]

    print(f"Modo seleccionado: {cfg['name']}")

    try:
        res = analyze_multitone_wav(
            input_wav_path=WAV_TEST,
            freqs_nominal=cfg["freqs_nominal"],
            fs_expected=None,
            channel=None,
            auto_tune_freqs=True,
            search_width_hz=10.0,
            balance_tol_db=cfg["balance_tol_db"],
            freq_tol_hz=cfg["freq_tol_hz"],
            freq_tol_rel=cfg["freq_tol_rel"],
            target_levels_dbfs=cfg["target_levels_dbfs"],
            target_tol_db=cfg["target_tol_db"],
            use_target_levels=True,
            ref_balance_levels_dbfs=cfg["ref_balance_levels_dbfs"],
            balance_pattern_tol_db=cfg["balance_pattern_tol_db"],
        )

        print("\nResultado por tono:")
        for f0 in res["freqs_nominal"]:
            info = res["tones"][f0]

            amp_db = info["A_rms_dbfs"]
            f_est = info["f_est"]
            tone_ok = info["tone_ok"]

            amp_ok = info["amp_target_ok"]
            freq_ok = info["freq_ok"]
            bal_ok = info["amp_balance_ok"]

            ideal = info["ideal_level_dbfs"]
            tol_db = info["target_tol_db"]
            freq_tol = info["freq_tol_hz_used"]

            print(f"\nTono {f0:.1f} Hz:")
            print(
                f"  Amplitud : {amp_db:7.2f} dBFS "
                f"(objetivo {ideal if ideal is not None else 'N/A'} "
                f"± {tol_db if tol_db is not None else 'N/A'} dB) "
                f"-> {'OK' if amp_ok else 'NOK'}"
            )
            print(
                f"  Frec. est: {f_est:8.2f} Hz "
                f"(Δf = {info['delta_f']:+.2f} Hz, "
                f"tol ±{freq_tol:.2f} Hz) "
                f"-> {'OK' if freq_ok else 'NOK'}"
            )

            # info de equilibrio
            if info["balance_pattern_tol_db"] is not None:
                # modo prod: equilibrio por patrón
                print(
                    f"  Equilibrio (patrón prod): "
                    f"offset = {info['balance_pattern_offset_db']:+.2f} dB "
                    f"(tol ±{info['balance_pattern_tol_db']:.1f} dB) "
                    f"-> {'OK' if bal_ok else 'NOK'}"
                )
            else:
                # modo ideal: equilibrio respecto a la media
                print(
                    f"  Equilibrio (relativo a media): "
                    f"{info['A_rel_db']:+.2f} dB "
                    f"(tol ±{info['balance_tol_db']:.1f} dB) "
                    f"-> {'OK' if bal_ok else 'NOK'}"
                )

            print(f"  Resultado tono: {'OK' if tone_ok else 'NOK'}")

        print(
            "\nResultado global multitone:",
            "OK" if res["overall_ok"] else "NOK",
        )

    except FileNotFoundError:
        print("Cambia WAV_TEST por la ruta real de tu archivo y vuelve a ejecutar.")

