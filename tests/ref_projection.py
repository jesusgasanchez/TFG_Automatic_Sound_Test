"""
ref_projection.py

Módulo para proyectar una medición real sobre una referencia completa .wav.

Idea:
- ref_ideal.wav = Sonido_prod_v1.wav (digital ideal)
- meas.wav      = medición del micrófono (resultado real)

Pasos:
1) Alinear ref y meas mediante correlación cruzada (encontrar retardo).
2) Recortar ambas señales al solapamiento común.
3) Calcular la mejor ganancia g (mínimos cuadrados):
       g = sum(ref * meas) / sum(ref^2)
4) Definir:
       clean    = g * ref_alineada
       residual = meas_alineada - clean

Si el sistema reproduce la referencia casi perfecta (cambiando solo ganancia),
el residual será muy pequeño. Si hay ruido/distorsión, aparecerá en el residual.
"""

from __future__ import annotations
from typing import Dict, Any, Optional, Tuple

import numpy as np
import soundfile as sf


# =========================
# CONFIGURACIÓN DE RUTAS
# =========================

# WAV ideal de referencia (digital, sin pasar por altavoz)
REF_WAV_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\bloques_tests\Audios_REC\Sonido_prod_v1.wav"

# WAV de medición (grabado con el micrófono auxiliar)
MEAS_WAV_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\bloques_tests\Audios_REC\REC_1_pantalla_speaker__mic_aux.wav"

# Salidas
CLEAN_OUT_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\KPIs\captura_microf\Results3\sound_clean_refproj_rec.wav"
RESID_OUT_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\KPIs\captura_microf\Results3\sound_residual_refproj_rec.wav"


# =========================
# FUNCIONES AUXILIARES
# =========================

def _load_mono(path: str, fs_expected: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """Carga WAV, lo convierte a mono (si es necesario) y devuelve (x, fs)."""
    data, fs = sf.read(path, always_2d=False)

    if fs_expected is not None and fs != fs_expected:
        raise ValueError(
            f"Frecuencia de muestreo inesperada en {path}: {fs} Hz "
            f"(se esperaba {fs_expected} Hz)"
        )

    if data.ndim == 1:
        x = data.astype(np.float64)
    else:
        # Media de canales: asumimos que todos contienen la misma señal relevante
        x = np.mean(data, axis=1).astype(np.float64)

    return x, fs


def _normalize_for_corr(x: np.ndarray) -> np.ndarray:
    """Normaliza señal para correlación: quita DC y normaliza RMS a 1."""
    x = x.astype(np.float64)
    x = x - np.mean(x)
    rms = np.sqrt(np.mean(x ** 2))
    if rms < 1e-12:
        return np.zeros_like(x)
    return x / rms


def _align_signals(ref: np.ndarray, meas: np.ndarray, fs: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Alinea meas con ref usando correlación cruzada.

    Devuelve ref_aligned, meas_aligned y un dict con info de lag.
    """
    # Para correlación usamos la parte común más corta
    N = min(ref.shape[0], meas.shape[0])
    ref_cut = ref[:N]
    meas_cut = meas[:N]

    ref_n = _normalize_for_corr(ref_cut)
    meas_n = _normalize_for_corr(meas_cut)

    # Correlación cruzada modo 'full'
    r = np.correlate(meas_n, ref_n, mode="full")
    idx_max = int(np.argmax(np.abs(r)))
    # En modo 'full', lag 0 está en índice N-1
    lag_samples = idx_max - (N - 1)
    lag_seconds = lag_samples / fs
    lag_ms = lag_seconds * 1000.0

    # Ahora alineamos usando el lag encontrado
    if lag_samples >= 0:
        # meas va retrasada: recortamos inicio de meas
        start_meas = lag_samples
        start_ref = 0
    else:
        # ref va retrasada: recortamos inicio de ref
        start_meas = 0
        start_ref = -lag_samples

    # Longitud máxima posible manteniendo ambos dentro de rango
    max_len = min(
        ref.shape[0] - start_ref,
        meas.shape[0] - start_meas,
    )
    if max_len <= 0:
        raise RuntimeError("No hay solapamiento válido entre referencia y medición tras alinear.")

    ref_aligned = ref[start_ref:start_ref + max_len]
    meas_aligned = meas[start_meas:start_meas + max_len]

    info = {
        "lag_samples": lag_samples,
        "lag_seconds": lag_seconds,
        "lag_ms": lag_ms,
    }
    return ref_aligned, meas_aligned, info


def _compute_gain(ref: np.ndarray, meas: np.ndarray) -> float:
    """
    Calcula la ganancia óptima g en mínimos cuadrados para aproximar:

        meas ≈ g * ref

    g = sum(ref * meas) / sum(ref^2)
    """
    ref_zm = ref - np.mean(ref)   # opcional: quitar DC
    meas_zm = meas - np.mean(meas)

    num = np.sum(ref_zm * meas_zm)
    den = np.sum(ref_zm ** 2)
    if den < 1e-20:
        return 0.0
    return float(num / den)


def _rms(x: np.ndarray) -> float:
    """RMS de una señal."""
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def _corr_coeff(x: np.ndarray, y: np.ndarray) -> float:
    """Coeficiente de correlación de Pearson entre dos señales."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    x = x - np.mean(x)
    y = y - np.mean(y)
    sx = np.std(x)
    sy = np.std(y)
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.mean(x * y) / (sx * sy))


# =========================
# FUNCIÓN PRINCIPAL
# =========================

def run_ref_projection(
    ref_wav_path: str,
    meas_wav_path: str,
    clean_out_path: Optional[str] = None,
    resid_out_path: Optional[str] = None,
    fs_expected: Optional[int] = 44100,
) -> Dict[str, Any]:
    """
    Proyecta la medición sobre la referencia completa:

    1) Carga ref_wav_path (ideal digital) y meas_wav_path (micro).
    2) Alinea ambas señales (encuentra retardo óptimo por correlación).
    3) Calcula la mejor ganancia g para ref -> meas.
    4) Define:
        clean    = g * ref_alineada
        residual = meas_alineada - clean
    5) (Opcional) guarda clean y residual como WAV.

    Devuelve un diccionario con info de retardo, ganancia, RMS, SNR y correlación.
    """
    # 1) Cargar referencia y medición
    ref, fs_ref = _load_mono(ref_wav_path, fs_expected=fs_expected)
    meas, fs_meas = _load_mono(meas_wav_path, fs_expected=fs_expected)

    if fs_ref != fs_meas:
        raise ValueError(f"fs de ref ({fs_ref}) y meas ({fs_meas}) no coinciden.")

    fs = fs_ref

    # 2) Alineación por correlación
    ref_aligned, meas_aligned, align_info = _align_signals(ref, meas, fs)

    # 3) Ganancia óptima
    g = _compute_gain(ref_aligned, meas_aligned)

    clean = g * ref_aligned
    residual = meas_aligned - clean

    # 4) Guardar WAVs si se ha pedido
    if clean_out_path is not None:
        sf.write(clean_out_path, clean.astype(np.float32), fs)

    if resid_out_path is not None:
        sf.write(resid_out_path, residual.astype(np.float32), fs)

    # 5) Métricas numéricas
    rms_meas = _rms(meas_aligned)
    rms_clean = _rms(clean)
    rms_resid = _rms(residual)

    if rms_resid > 1e-12:
        snr_linear = rms_clean / rms_resid
        snr_db = 20.0 * np.log10(snr_linear)
    else:
        snr_db = 120.0  # “muy alto” si residuo es casi cero

    corr = _corr_coeff(meas_aligned, clean)

    result = {
        "fs": fs,
        "n_samples_aligned": int(ref_aligned.shape[0]),
        "lag_samples": align_info["lag_samples"],
        "lag_seconds": align_info["lag_seconds"],
        "lag_ms": align_info["lag_ms"],
        "gain": g,
        "rms_meas": rms_meas,
        "rms_clean": rms_clean,
        "rms_residual": rms_resid,
        "snr_db": snr_db,
        "corr_coeff": corr,
    }
    return result


# =========================
# EJECUCIÓN COMO SCRIPT
# =========================

if __name__ == "__main__":
    import pprint

    res = run_ref_projection(
        ref_wav_path=REF_WAV_PATH,
        meas_wav_path=MEAS_WAV_PATH,
        clean_out_path=CLEAN_OUT_PATH,
        resid_out_path=RESID_OUT_PATH,
        fs_expected=44100,
    )

    print("\n=== PROYECCIÓN SOBRE REFERENCIA COMPLETA ===")
    pprint.pprint(res)

    print("\nResumen:")
    print(f"  fs:            {res['fs']} Hz")
    print(f"  Muestras alin: {res['n_samples_aligned']}")
    print(f"  Retardo:       {res['lag_ms']:.2f} ms ({res['lag_samples']} muestras)")
    print(f"  Ganancia g:    {res['gain']:.4f}")
    print(f"  RMS meas:      {res['rms_meas']:.6f}")
    print(f"  RMS clean:     {res['rms_clean']:.6f}")
    print(f"  RMS residual:  {res['rms_residual']:.6f}")
    print(f"  SNR (clean/resid): {res['snr_db']:.2f} dB")
    print(f"  Corr(meas,clean):  {res['corr_coeff']:.4f}")
