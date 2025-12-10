"""
bandpass_multitone.py

Filtro paso banda "multitono" en dominio frecuencia.

- Deja pasar bandas alrededor de unas frecuencias dadas (por defecto
  500, 1000, 2000 y 7000 Hz).
- Genera dos WAV:
    * passed.wav  -> parte filtrada (solo esas bandas)
    * rejected.wav -> resto de la señal (original - filtrada)

Tú defines en el código:
- el WAV de entrada (INPUT_WAV_PATH)
- las rutas de salida (PASSED_WAV_PATH, REJECTED_WAV_PATH)
"""

from __future__ import annotations
from typing import Iterable, Dict, Any, Optional

import numpy as np
import soundfile as sf


# =========================
# CONFIGURACIÓN BÁSICA
# =========================

# WAV de entrada a filtrar (tú lo cambias aquí)
#INPUT_WAV_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\KPIs\iMM-6C_Altavoz_JBL.wav"
INPUT_WAV_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\prototypes\audios_rec\REC_1_pantalla_speaker__mic_aux.wav"

# WAV de salida con lo que pasa el filtro
PASSED_WAV_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\prototypes\audios_rec\sound_bandpass.wav"

# WAV de salida con lo que se rechaza (original - pasado)
REJECTED_WAV_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\prototypes\audios_rec\sound_bandstop.wav"

# Frecuencias centrales de los tonos a dejar pasar
FREQS_TARGET = [500.0, 1000.0, 2000.0, 7000.0]

# Semiancho de la banda en Hz (p.ej. ±20 Hz alrededor de cada tono)
BAND_HALF_WIDTH_HZ = 20.0

# Frecuencia de muestreo esperada (puedes cambiarla si usas otra)
FS_EXPECTED = 44100


# =========================
# FUNCIÓN PRINCIPAL
# =========================

def run_multitone_bandpass(
    input_wav_path: str,
    freqs_target: Iterable[float],
    band_half_width_hz: float,
    fs_expected: Optional[int] = None,
    channel: Optional[int] = None,
    output_passed_path: Optional[str] = None,
    output_rejected_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Aplica un filtro paso banda "multitono" en el dominio de la frecuencia.

    - Calcula la FFT de la señal.
    - Deja pasar solo las frecuencias dentro de ±band_half_width_hz alrededor
      de cada f0 en freqs_target.
    - Reconstruye:
        * x_passed  -> parte filtrada
        * x_rejected -> original - filtrada

    Parámetros
    ----------
    input_wav_path : str
        Ruta del WAV de entrada.
    freqs_target : iterable de float
        Frecuencias centrales de los tonos que queremos dejar pasar.
    band_half_width_hz : float
        Semiancho de la banda en Hz (± alrededor de cada frecuencia).
    fs_expected : int o None
        Si no es None, se comprueba que la fs del archivo coincide.
    channel : int o None
        - Si el WAV es mono, se ignora.
        - Si es estéreo o multicanal:
            * si channel es un entero, se usa solo ese canal (0=primero),
            * si es None, se hace la media de todos los canales.
    output_passed_path : str o None
        Si no es None, guarda el WAV filtrado en esa ruta.
    output_rejected_path : str o None
        Si no es None, guarda el WAV rechazado en esa ruta.

    Returns
    -------
    Dict[str, Any]
        Información básica:
        {
          "fs": fs,
          "n_samples": N,
          "freqs_target": [...],
          "band_half_width_hz": banda,
          "rms_original": ...,
          "rms_passed": ...,
          "rms_rejected": ...
        }
    """
    # 1) Leer WAV (array numpy con las muestras de audio y fs)
    # Siempre como 1D o 2D (canales)
    #Ejemplo de array 1D (mono): [0.1, 0.2, -0.1, ...]
    #Ejemplo de array 2D (estéreo): 
    #[
    #[L1, R1],
    #[L2, R2],
    #[L3, R3],
    #...
    #]

    data, fs = sf.read(input_wav_path, always_2d=False)

    if fs_expected is not None and fs != fs_expected:
        raise ValueError(
            f"Frecuencia de muestreo inesperada: {fs} Hz "
            f"(se esperaba {fs_expected} Hz)"
        )

    # Selección de canal / mezcla a mono
    if data.ndim == 1: # mono
        x = data.astype(np.float64)
    else:
        if channel is not None: # canal existe (CH 0 o CH 1)
            if channel < 0 or channel >= data.shape[1]:
                raise ValueError(
                    f"Canal {channel} fuera de rango para un archivo "
                    f"con {data.shape[1]} canales."
                )
            x = data[:, channel].astype(np.float64)
        else:
            x = np.mean(data, axis=1).astype(np.float64)

    # Número de muestras del audio
    N = x.shape[0]

    # 2) FFT real (amplitud/tiempo -> amplitud y fase / frecuencia)
    X = np.fft.rfft(x) # Cálculo de la FFT real
    freqs_fft = np.fft.rfftfreq(N, d=1.0/fs) # frecuencias asociadas a bins FFT (un bin es un valor de X)

    # 3) Construir máscara de paso
    mask = np.zeros_like(freqs_fft, dtype=bool)
    freqs_target = [float(f) for f in freqs_target]

    for f0 in freqs_target:
        # marcar como True las frecuencias en [f0 - banda, f0 + banda]
        band_min = max(0.0, f0 - band_half_width_hz)
        band_max = min(fs / 2.0, f0 + band_half_width_hz)
        mask |= (freqs_fft >= band_min) & (freqs_fft <= band_max)

    # 4) Aplicar máscara en frecuencia
    X_passed = np.zeros_like(X)
    X_passed[mask] = X[mask]

    X_rejected = X - X_passed  # por coherencia energía

    ##########################################################################
    # --- DEBUG: comprobar nivel dentro/fuera de banda en frecuencia ---
    # magnitud del espectro pasado
    mag = np.abs(X_passed)
    mag_in = mag[mask]
    mag_out = mag[~mask]

    max_in = float(np.max(mag_in)) if mag_in.size > 0 else 0.0
    max_out = float(np.max(mag_out)) if mag_out.size > 0 else 0.0

    if max_in > 0:
        ratio = max_out / max_in
    else:
        ratio = 0.0

    print("\n[DEBUG] Espectro tras aplicar máscara:")
    print("  Máx. magnitud dentro de banda :", max_in)
    print("  Máx. magnitud fuera de banda  :", max_out)
    print("  Relación fuera/dentro         :", ratio)
    ##########################################################################

    # 5) Volver al dominio temporal
    x_passed = np.fft.irfft(X_passed, n=N)
    x_rejected = np.fft.irfft(X_rejected, n=N)

    # 6) Guardar WAVs si procede
    if output_passed_path is not None:
        sf.write(output_passed_path, x_passed.astype(np.float32), fs)

    if output_rejected_path is not None:
        sf.write(output_rejected_path, x_rejected.astype(np.float32), fs)

    # 7) Info básica
    def _rms(sig: np.ndarray) -> float:
        sig = sig.astype(np.float64)
        return float(np.sqrt(np.mean(sig ** 2)))

    info: Dict[str, Any] = {
        "fs": fs,
        "n_samples": int(N),
        "freqs_target": freqs_target,
        "band_half_width_hz": float(band_half_width_hz),
        "rms_original": _rms(x),
        "rms_passed": _rms(x_passed),
        "rms_rejected": _rms(x_rejected),
    }
    return info


# =========================
# USO COMO SCRIPT
# =========================

if __name__ == "__main__":
    import pprint

    res = run_multitone_bandpass(
        input_wav_path=INPUT_WAV_PATH,
        freqs_target=FREQS_TARGET,
        band_half_width_hz=BAND_HALF_WIDTH_HZ,
        fs_expected=FS_EXPECTED,
        channel=None,                   # o 0/1 si quieres un canal concreto
        output_passed_path=PASSED_WAV_PATH,
        output_rejected_path=REJECTED_WAV_PATH,
    )

    print("\n=== FILTRO PASO BANDA MULTITONO ===")
    pprint.pprint(res)