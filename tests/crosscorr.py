"""
crosscorr.py

Correlación cruzada entre dos WAV:

- REF_WAV_PATH  -> señal de referencia
- TEST_WAV_PATH -> señal procesada (por ejemplo, salida del filtro paso banda)

Calcula:
- coeficiente de correlación máxima (normalizada)
- retardo (lag) en muestras y milisegundos
- posible inversión de polaridad
"""

from __future__ import annotations
from typing import Dict, Any, Optional, Tuple

import numpy as np
import soundfile as sf


# =========================
# CONFIGURACIÓN DE RUTAS
# =========================

# Señal de referencia (ideal)
REF_WAV_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\pruebas\utils\Sonido_prod_v1.wav"

# Señal a comparar (por ejemplo, salida del bandpass)
TEST_WAV_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\KPIs\captura_microf\Results_PasoBanda\sound_bandpass.wav"

# Frecuencia de muestreo esperada (opcional)
FS_EXPECTED: Optional[int] = 44100


# =========================
# FUNCIONES AUXILIARES
# =========================

def _load_mono(path: str, fs_expected: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """Carga un WAV, lo pasa a mono si hace falta y devuelve (señal, fs)."""
    data, fs = sf.read(path, always_2d=False)

    if fs_expected is not None and fs != fs_expected:
        raise ValueError(
            f"Frecuencia de muestreo inesperada en {path}: {fs} Hz "
            f"(se esperaba {fs_expected} Hz)"
        )

    if data.ndim == 1:
        x = data.astype(np.float64)
    else:
        # media de canales -> mono
        x = np.mean(data, axis=1).astype(np.float64)

    return x, fs


def _normalize(sig: np.ndarray) -> np.ndarray:
    """Quita DC y normaliza RMS (Representa su potencia media o volumen real y constante, en lugar de sus picos más altos) a 1 (para correlación)."""
    sig = sig.astype(np.float64)
    sig = sig - np.mean(sig)
    rms = np.sqrt(np.mean(sig ** 2))
    if rms < 1e-12:
        return np.zeros_like(sig)
    return sig / rms


def _crosscorr_fft(x: np.ndarray, y: np.ndarray, fs: int) -> Dict[str, Any]:
    """
    Correlación cruzada normalizada entre dos señales mono x e y usando FFT.

    Replica el comportamiento de np.correlate(x, y, mode="full") de forma
    eficiente:

      r[k] = sum_n x[n] * y[n-k]

    Devuelve:
      - corr_max, abs_corr_max
      - lag_samples, lag_seconds, lag_ms
      - polarity_inverted
      - n_used (muestras usadas)
    """
    # Igualar longitudes
    N = min(x.shape[0], y.shape[0])
    if N <= 0:
        raise ValueError("Las señales no tienen solapamiento válido.")

    x = x[:N]
    y = y[:N]

    x_n = _normalize(x)
    y_n = _normalize(y)

    # Longitud de la correlación "full" = 2N - 1
    M = 2 * N - 1
    # Tamaño FFT (siguiente potencia de 2 >= M, para velocidad)
    n_fft = 1 << ((M - 1).bit_length())

    # FFT de ambas señales
    X = np.fft.fft(x_n, n=n_fft)
    Y = np.fft.fft(y_n, n=n_fft)

    # Correlación vía FFT: ifft( X * conj(Y) )
    R = np.fft.ifft(X * np.conj(Y))

    # Nos quedamos con los primeros M puntos (resto es padding)
    R = R[:M]

    # Reordenar para que el lag 0 esté en el índice N-1 (como np.correlate 'full')
    # Ahora mismo, lag 0 está en el índice 0. Ponemos los negativos delante.
    R_shift = np.concatenate((R[-(N - 1):], R[:N]))
    r_real = R_shift.real  # debe ser casi real por redondeo

    # Índice del máximo en valor absoluto
    k_max = int(np.argmax(np.abs(r_real)))

    # Lag en muestras: lag=0 en índice N-1
    lag_samples = k_max - (N - 1)

    # Coeficiente de correlación máximo aproximado
    corr_max = float(r_real[k_max] / N)
    abs_corr_max = abs(corr_max)

    lag_seconds = lag_samples / fs
    lag_ms = lag_seconds * 1000.0
    polarity_inverted = corr_max < 0.0

    return {
        "n_used": int(N),
        "corr_max": corr_max,
        "abs_corr_max": abs_corr_max,
        "lag_samples": lag_samples,
        "lag_seconds": lag_seconds,
        "lag_ms": lag_ms,
        "polarity_inverted": polarity_inverted,
    }


# =========================
# FUNCIÓN PRINCIPAL
# =========================

def run_crosscorr(
    ref_wav_path: str,
    test_wav_path: str,
    fs_expected: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Calcula la correlación cruzada normalizada entre ref y test (mono),
    usando FFT para acelerar el cálculo.

    Parámetros
    ----------
    ref_wav_path : str
        Ruta del WAV de referencia.
    test_wav_path : str
        Ruta del WAV a comparar.
    fs_expected : int o None
        Si no es None, comprueba que ambos WAV tienen esa fs.

    Returns
    -------
    Dict[str, Any]
        {
          "fs": fs,
          "n_used": N,
          "corr_max": valor (puede ser negativo),
          "abs_corr_max": |corr_max|,
          "lag_samples": lag,
          "lag_seconds": lag / fs,
          "lag_ms": lag / fs * 1000,
          "polarity_inverted": bool
        }
    """
    # 1) Cargar ambas señales
    ref, fs_ref = _load_mono(ref_wav_path, fs_expected=fs_expected)
    test, fs_test = _load_mono(test_wav_path, fs_expected=fs_expected)

    if fs_ref != fs_test:
        raise ValueError(
            f"Las fs no coinciden: ref={fs_ref} Hz, test={fs_test} Hz."
        )

    fs = fs_ref

    # 2) Correlación mediante FFT
    info = _crosscorr_fft(test, ref, fs)

    # Añadimos fs al resultado
    info["fs"] = fs
    return info


# =========================
# USO COMO SCRIPT
# =========================

if __name__ == "__main__":
    import pprint

    res = run_crosscorr(
        ref_wav_path=REF_WAV_PATH,
        test_wav_path=TEST_WAV_PATH,
        fs_expected=FS_EXPECTED,
    )

    print("\n=== CORRELACIÓN CRUZADA ENTRE WAVs (FFT) ===")
    pprint.pprint(res)

    print("\nResumen:")
    print(f"  fs:             {res['fs']} Hz")
    print(f"  Muestras usadas:{res['n_used']}")
    print(f"  Corr máx:       {res['corr_max']:.4f}")
    print(f"  |Corr| máx:     {res['abs_corr_max']:.4f}")
    print(f"  Lag:            {res['lag_ms']:.2f} ms "
          f"({res['lag_samples']} muestras)")
    print(f"  Polaridad inv.: {'SÍ' if res['polarity_inverted'] else 'NO'}")
