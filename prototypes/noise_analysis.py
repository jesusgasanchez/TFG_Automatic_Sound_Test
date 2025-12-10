"""
thdn_snr_bandpass.py

Calcula THD+N, SNR y THD a partir de:
 - x_passed.wav   (salida del filtro paso banda con las fundamentales)
 - x_rejected.wav (complemento: distorsión + ruido + resto)

Métricas:
 - THD+N (dB y %): 20*log10(RMS(rejected)/RMS(passed))
 - SNR (dB):       20*log10(RMS(passed)/RMS(noise_only))
 - THD (dB y %):   20*log10(RMS(lines_only)/RMS(passed))
   donde:
     * noise_only se obtiene enmascarando picos del espectro de x_rejected
     * lines_only conserva SOLO los picos (armónicos/IMD) de x_rejected

Uso:
  - Ajusta las rutas INPUT_PASSED_WAV y INPUT_REJECTED_WAV.
  - Ajusta los UMBRALES en la sección "UMBRAL OK/NOK".
  - python thdn_snr_bandpass.py
"""

from __future__ import annotations
from typing import Tuple, Dict, Any, Optional, List

import numpy as np
import soundfile as sf

# ================================================================
#  RUTAS (cámbialas a tus ficheros)
# ================================================================
INPUT_PASSED_WAV   = r"C:\Users\jesus.garcia\Documents\prueba_sonido\prototypes\audios_rec\sound_bandpass.wav"
INPUT_REJECTED_WAV = r"C:\Users\jesus.garcia\Documents\prueba_sonido\prototypes\audios_rec\sound_bandstop.wav"

# Guardar ruido-únicamente estimado / líneas-únicamente (opcional: ruta o None)
OUTPUT_NOISE_ONLY_WAV: Optional[str] = None
OUTPUT_LINES_ONLY_WAV: Optional[str] = None

# Frecuencia de muestreo esperada (None para no comprobar)
FS_EXPECTED: Optional[int] = 44100

# ================================================================
#  UMBRAL OK/NOK (modificar aquí de forma sencilla)
# ================================================================
# - THD+N “mejor cuanto más bajo” → OK si ≤ THDN_MAX_DB
# - THD   “mejor cuanto más bajo” → OK si ≤ THD_MAX_DB
# - SNR   “mejor cuanto más alto” → OK si ≥ SNR_MIN_DB
THDN_MAX_DB = -25.0   # p.ej. OK si THD+N ≤ -35 dB (con -25 dB pasa la que capto micrófono con altavoz JBL)
THD_MAX_DB  = -25.0   # p.ej. OK si THD   ≤ -40 dB (con -25 dB pasa la que capto micrófono con altavoz JBL)
SNR_MIN_DB  =  35.0   # p.ej. OK si SNR   ≥  40 dB (con 40 dB pasa de sobra la que capto micrófono con altavoz JBL - Da unos 70.51 dB)

# ================================================================
#  PARÁMETROS DE PROCESADO
# ================================================================
# Time-gate (recorte) para evitar bordes: milisegundos a recortar al inicio y al final
TRIM_START_MS = 100.0
TRIM_END_MS   = 100.0

# Ventana temporal (Hann) para estabilizar espectro (True/False)
USE_HANN_WINDOW = True

# Bandas de análisis (Hz). Si quieres limitar p.ej. 20 Hz - 20 kHz, ajusta aquí.
BAND_LOW_HZ  = 20.0
BAND_HIGH_HZ = None  # None = hasta Nyquist

# Parámetros de enmascarado para separar ruido (noise_only) y líneas (lines_only)
#  - Se calcula la FFT de x_rejected. Se detectan "picos" si
#    mag_db > (median_db + PEAK_MARGIN_DB), y se anulan/guardan ±MASK_HALF_WIDTH_BINS alrededor.
PEAK_MARGIN_DB = 8.0           # margen sobre la mediana espectral para considerar pico (dB)
MASK_HALF_WIDTH_BINS = 3       # enmascarado ±bins alrededor del pico
MIN_BIN_FOR_MASK = 2           # no tocar DC y los primerísimos bins


# ================================================================
#  UTILIDADES
# ================================================================
def _load_mono(path: str, fs_expected: Optional[int] = None) -> Tuple[np.ndarray, int]:
    data, fs = sf.read(path, always_2d=False)
    if fs_expected is not None and fs != fs_expected:
        raise ValueError(f"Frecuencia de muestreo inesperada en {path}: {fs} Hz (esperada {fs_expected} Hz)")
    if data.ndim == 1:
        x = data.astype(np.float64)
    else:
        x = np.mean(data, axis=1).astype(np.float64)
    return x, fs


def _apply_time_gate(x: np.ndarray, fs: int, trim_start_ms: float, trim_end_ms: float) -> np.ndarray:
    n0 = int(max(0.0, trim_start_ms) * 1e-3 * fs)
    n1 = int(max(0.0, trim_end_ms)   * 1e-3 * fs)
    if n0 + n1 >= len(x):
        return x.copy()
    return x[n0:len(x)-n1].copy()


def _apply_hann(x: np.ndarray) -> np.ndarray:
    w = np.hanning(len(x))
    return x * w


def _band_limit(x: np.ndarray, fs: int, f_low: float, f_high: Optional[float]) -> np.ndarray:
    N = len(x)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(N, d=1.0/fs)
    low = max(0.0, f_low)
    high = fs/2.0 if f_high is None else min(fs/2.0, float(f_high))
    mask = (freqs >= low) & (freqs <= high)
    X_band = np.zeros_like(X)
    X_band[mask] = X[mask]
    return np.fft.irfft(X_band, n=N)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def _separate_noise_and_lines(x_rejected: np.ndarray, fs: int,
                              peak_margin_db: float,
                              mask_half_width_bins: int,
                              min_bin_for_mask: int,
                              use_hann_window: bool) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separa desde el residuo: ruido-únicamente y líneas-únicamente.

    - noise_only:      anulamos picos > mediana+margen (quedan “valles” = ruido)
    - lines_only:      conservamos SOLO esos picos (anulamos el resto)
    """
    x = x_rejected
    N = len(x)
    xw = _apply_hann(x) if use_hann_window else x

    X = np.fft.rfft(xw)
    mag = np.abs(X) + 1e-20
    mag_db = 20.0 * np.log10(mag)
    median_db = float(np.median(mag_db))

    is_peak = mag_db > (median_db + float(peak_margin_db))
    is_peak[:max(0, int(min_bin_for_mask))] = False

    # Ruido-only: anula picos
    X_noise = X.copy()
    peak_idxs = np.where(is_peak)[0]
    for k in peak_idxs:
        k0 = max(min_bin_for_mask, k - mask_half_width_bins)
        k1 = min(len(X_noise) - 1, k + mask_half_width_bins)
        X_noise[k0:k1+1] = 0.0 + 0.0j
    noise_only = np.fft.irfft(X_noise, n=N)

    # Líneas-only: anula todo excepto picos
    X_lines = np.zeros_like(X)
    for k in peak_idxs:
        k0 = max(min_bin_for_mask, k - mask_half_width_bins)
        k1 = min(len(X_lines) - 1, k + mask_half_width_bins)
        X_lines[k0:k1+1] = X[k0:k1+1]
    lines_only = np.fft.irfft(X_lines, n=N)

    return noise_only, lines_only


# ================================================================
#  CÁLCULO PRINCIPAL
# ================================================================
def run_thdn_snr_bandpass(
    passed_wav_path: str,
    rejected_wav_path: str,
    fs_expected: Optional[int] = None,
    trim_start_ms: float = TRIM_START_MS,
    trim_end_ms: float = TRIM_END_MS,
    use_hann_window: bool = USE_HANN_WINDOW,
    band_low_hz: float = BAND_LOW_HZ,
    band_high_hz: Optional[float] = BAND_HIGH_HZ,
    peak_margin_db: float = PEAK_MARGIN_DB,
    mask_half_width_bins: int = MASK_HALF_WIDTH_BINS,
    min_bin_for_mask: int = MIN_BIN_FOR_MASK,
) -> Dict[str, Any]:
    """
    Calcula THD+N, SNR y THD a partir de los WAV de paso-banda.
    """
    # 1) Cargar y convertir a mono
    x_passed, fs_p = _load_mono(passed_wav_path, fs_expected=fs_expected)
    x_rej, fs_r    = _load_mono(rejected_wav_path, fs_expected=fs_expected)
    if fs_p != fs_r:
        raise ValueError(f"Fs no coincide entre archivos: {fs_p} vs {fs_r}")
    fs = fs_p

    # 2) Time-gate (recorte bordes)
    xp = _apply_time_gate(x_passed, fs, trim_start_ms, trim_end_ms)
    xr = _apply_time_gate(x_rej,    fs, trim_start_ms, trim_end_ms)

    # 3) Ventana temporal (opcional)
    if use_hann_window:
        xp = _apply_hann(xp)
        xr = _apply_hann(xr)

    # 4) Limitar banda de análisis (opcional, default 20 Hz - Nyquist)
    xp = _band_limit(xp, fs, band_low_hz, band_high_hz)
    xr = _band_limit(xr, fs, band_low_hz, band_high_hz)

    # 5) THD+N (directo)
    rms_passed   = _rms(xp)
    rms_rejected = _rms(xr)

    if rms_passed < 1e-20:
        thdn_db  = float("-inf")
        thdn_pct = float("inf")
    else:
        thdn_db  = 20.0 * np.log10((rms_rejected + 1e-20) / (rms_passed + 1e-20))
        thdn_pct = 100.0 * (10.0 ** (thdn_db / 20.0))

    # 6) Separar ruido-only y líneas-only desde el residuo
    noise_only, lines_only = _separate_noise_and_lines(
        xr, fs,
        peak_margin_db=float(peak_margin_db),
        mask_half_width_bins=int(mask_half_width_bins),
        min_bin_for_mask=int(min_bin_for_mask),
        use_hann_window=bool(use_hann_window),
    )
    rms_noise_only = _rms(noise_only)
    rms_lines_only = _rms(lines_only)

    # 7) SNR y THD
    if rms_noise_only < 1e-20 or rms_passed < 1e-20:
        snr_db = float("inf")
    else:
        snr_db = 20.0 * np.log10(rms_passed / rms_noise_only)

    if rms_passed < 1e-20:
        thd_db  = float("-inf")
        thd_pct = float("inf")
    else:
        thd_db  = 20.0 * np.log10((rms_lines_only + 1e-20) / (rms_passed + 1e-20))
        thd_pct = 100.0 * (10.0 ** (thd_db / 20.0))

    # 8) Guardar WAVs opcionales
    if OUTPUT_NOISE_ONLY_WAV is not None:
        try:
            sf.write(OUTPUT_NOISE_ONLY_WAV, noise_only.astype(np.float32), fs)
        except Exception as e:
            print(f"[Aviso] No se pudo guardar noise_only WAV: {e}")
    if OUTPUT_LINES_ONLY_WAV is not None:
        try:
            sf.write(OUTPUT_LINES_ONLY_WAV, lines_only.astype(np.float32), fs)
        except Exception as e:
            print(f"[Aviso] No se pudo guardar lines_only WAV: {e}")

    # 9) OK/NOK por métrica y global
    ok_thdn = thdn_db <= THDN_MAX_DB
    ok_snr  = snr_db  >= SNR_MIN_DB
    ok_thd  = thd_db  <= THD_MAX_DB
    ok_all  = bool(ok_thdn and ok_snr and ok_thd)

    return {
        "fs": fs,
        "n_passed": int(len(xp)),
        "n_rejected": int(len(xr)),
        "rms_passed": float(rms_passed),
        "rms_rejected": float(rms_rejected),

        "thdn_db": float(thdn_db),
        "thdn_pct": float(thdn_pct),
        "snr_db": float(snr_db),
        "thd_db": float(thd_db),
        "thd_pct": float(thd_pct),

        "ok": {
            "THDN": bool(ok_thdn),
            "SNR":  bool(ok_snr),
            "THD":  bool(ok_thd),
            "OVERALL": ok_all,
        },
        "thresholds": {
            "THDN_MAX_DB": float(THDN_MAX_DB),
            "SNR_MIN_DB":  float(SNR_MIN_DB),
            "THD_MAX_DB":  float(THD_MAX_DB),
        },
        "params": {
            "trim_start_ms": float(trim_start_ms),
            "trim_end_ms": float(trim_end_ms),
            "use_hann_window": bool(use_hann_window),
            "band_low_hz": float(band_low_hz),
            "band_high_hz": None if band_high_hz is None else float(band_high_hz),
            "peak_margin_db": float(peak_margin_db),
            "mask_half_width_bins": int(mask_half_width_bins),
            "min_bin_for_mask": int(min_bin_for_mask),
        },
    }


# ================================================================
#  MAIN
# ================================================================
if __name__ == "__main__":
    import pprint

    res = run_thdn_snr_bandpass(
        passed_wav_path=INPUT_PASSED_WAV,
        rejected_wav_path=INPUT_REJECTED_WAV,
        fs_expected=FS_EXPECTED,
        trim_start_ms=TRIM_START_MS,
        trim_end_ms=TRIM_END_MS,
        use_hann_window=USE_HANN_WINDOW,
        band_low_hz=BAND_LOW_HZ,
        band_high_hz=BAND_HIGH_HZ,
        peak_margin_db=PEAK_MARGIN_DB,
        mask_half_width_bins=MASK_HALF_WIDTH_BINS,
        min_bin_for_mask=MIN_BIN_FOR_MASK,
    )

    # ---- Print resumido con OK/NOK ----
    def tag(ok: bool) -> str:
        return "OK " if ok else "NOK"

    print("\n=== THD+N / SNR / THD (bandpass-based) ===")
    print(f"fs: {res['fs']} Hz | N_passed: {res['n_passed']} | N_rejected: {res['n_rejected']}")
    print(f"THD+N: {res['thdn_db']:.2f} dB  (~ {res['thdn_pct']:.2f} %)   "
          f"[lim ≤ {res['thresholds']['THDN_MAX_DB']:.1f} dB] -> {tag(res['ok']['THDN'])}")
    print(f"SNR:    {res['snr_db']:.2f} dB                   "
          f"[lim ≥ {res['thresholds']['SNR_MIN_DB']:.1f} dB]  -> {tag(res['ok']['SNR'])}")
    print(f"THD:    {res['thd_db']:.2f} dB  (~ {res['thd_pct']:.2f} %)   "
          f"[lim ≤ {res['thresholds']['THD_MAX_DB']:.1f} dB] -> {tag(res['ok']['THD'])}")

    overall = "OK" if res["ok"]["OVERALL"] else "NOK"
    print(f"\nRESULTADO GLOBAL: {overall}")

    # (Si quieres el volcado completo:)
    # pprint.pprint(res)
