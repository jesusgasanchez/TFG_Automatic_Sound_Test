"""
signal_generator.py
--------------------

Generador de señales de audio para pruebas acústicas.

Permite generar tres tipos de señales:
  1. Ruido rosa
  2. Señal fija multitono con frecuencias configurables
  3. Sweep lineal entre dos frecuencias configurables

USO POR CONSOLA:
    python signal_generator.py 1   -> Genera ruido rosa
    python signal_generator.py 2   -> Genera señal fija multitono
    python signal_generator.py 3   -> Genera un sweep 

El archivo de salida se guarda automáticamente en la ruta configurada en 'ruta_salida'.
"""

import numpy as np
from scipy.io.wavfile import write
import os
import sys

# =======================
# Parámetros generales
# =======================
duracion = 10  # segundos
frecuencia_muestreo = 44100  # Hz

# Carpeta de salida
ruta_salida = r"C:\Users\jesus.garcia\Documents\prueba_sonido\utils\ruido_rosa"

# Parámetros configurables para las señales
multitone_frequencies = [500, 1000, 2000, 7000]  # Hz (configurable)
sweep_start_freq = 500   # Hz (configurable)
sweep_end_freq = 7000    # Hz (configurable)

# =======================
# Funciones de generación
# =======================

def generar_ruido_rosa(n_muestras: int) -> np.ndarray:
    """Genera ruido rosa usando el método de Voss-McCartney."""
    n_filas = 16
    array = np.random.randn(n_filas, n_muestras // n_filas + 1)
    ruido = np.zeros(n_muestras)
    suma = np.zeros(n_filas)
    contador = np.zeros(n_filas)

    for i in range(n_muestras):
        j = 0
        while np.random.rand() < 0.5 and j < n_filas - 1:
            j += 1
        contador[j] += 1
        suma[j] = array[j, int(contador[j] % array.shape[1])]
        ruido[i] = np.sum(suma)

    ruido = ruido / np.max(np.abs(ruido))  # Normalizar
    return ruido


def generar_multitono(duracion: float, fs: int, freqs: list[float]) -> np.ndarray:
    """Genera un multitono fijo con las frecuencias indicadas."""
    t = np.linspace(0, duracion, int(fs * duracion), endpoint=False)
    señal = np.zeros_like(t)
    for f in freqs:
        señal += np.sin(2 * np.pi * f * t)

    señal = señal / np.max(np.abs(señal))
    return señal


def generar_sweep(duracion: float, fs: int, f_start: float, f_end: float) -> np.ndarray:
    """Genera un sweep lineal de frecuencias."""
    t = np.linspace(0, duracion, int(fs * duracion), endpoint=False)
    k = (f_end - f_start) / duracion
    fase = 2 * np.pi * (f_start * t + 0.5 * k * t**2)
    señal = np.sin(fase)

    señal = señal / np.max(np.abs(señal))
    return señal


# =======================
# Programa principal
# =======================

def main():
    if len(sys.argv) < 2:
        print("Uso: python signal_generator.py [1|2|3]")
        print("  1: Ruido rosa")
        print("  2: Multitono fijo")
        print("  3: Sweep de frecuencias")
        sys.exit(1)

    modo = sys.argv[1]
    os.makedirs(ruta_salida, exist_ok=True)
    n_muestras = int(duracion * frecuencia_muestreo)

    if modo == "1":
        señal = generar_ruido_rosa(n_muestras)
        nombre_archivo = "pink_noise.wav"

    elif modo == "2":
        señal = generar_multitono(duracion, frecuencia_muestreo, multitone_frequencies)
        freqs_str = "_".join(str(int(f)) for f in multitone_frequencies)
        nombre_archivo = f"multitone_{freqs_str}.wav"

    elif modo == "3":
        señal = generar_sweep(duracion, frecuencia_muestreo, sweep_start_freq, sweep_end_freq)
        nombre_archivo = f"sweep_{int(sweep_start_freq)}_{int(sweep_end_freq)}.wav"

    else:
        print("Modo no válido. Usa 1, 2 o 3.")
        sys.exit(1)

    señal_int16 = np.int16(señal * 32767)

    ruta_archivo = os.path.join(ruta_salida, nombre_archivo)
    write(ruta_archivo, frecuencia_muestreo, señal_int16)

    print(f"Archivo generado correctamente en: {ruta_archivo}")


if __name__ == "__main__":
    main()

