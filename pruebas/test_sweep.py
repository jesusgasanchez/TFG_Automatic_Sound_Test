import numpy as np
from scipy.signal import chirp
import sounddevice as sd

# Parámetros del sweep
sample_rate = 44100         # Frecuencia de muestreo (Hz)
duration = 2.0              # Duración en segundos (500 ms)
f_start = 200               # Frecuencia inicial del sweep (Hz)
f_end = 6000                # Frecuencia final del sweep (Hz)

# Generar el tiempo
t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

# Generar el sweep (barrido de frecuencias)
sweep = chirp(t, f0=f_start, f1=f_end, t1=duration, method='linear')

# Normalizar para evitar clipping
sweep = sweep / np.max(np.abs(sweep))

# Reproducir el sweep
print("Reproduciendo sweep...")
sd.play(sweep, samplerate=sample_rate)
sd.wait()
print("Fin de reproducción.")
