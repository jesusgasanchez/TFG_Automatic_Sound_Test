import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy.signal import chirp

# Parámetros
duration = 2.0  # segundos
sample_rate = 44100
f_start = 200     # Frecuencia inicial
f_end = 6000      # Frecuencia final

# Generar sweep
t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
sweep = chirp(t, f0=f_start, f1=f_end, t1=duration, method='linear')
sweep = sweep / np.max(np.abs(sweep))  # Normalizar

# Preparar grabación
print("Reproduciendo y grabando...")
recording = sd.playrec(sweep, samplerate=sample_rate, channels=1, dtype='float32')
sd.wait()
print("Grabación finalizada.")

# Mostrar espectrograma
plt.figure(figsize=(10, 4))
plt.specgram(recording[:, 0], Fs=sample_rate, NFFT=1024, noverlap=512, cmap='inferno')
plt.title("Espectrograma de la grabación")
plt.xlabel("Tiempo [s]")
plt.ylabel("Frecuencia [Hz]")
plt.colorbar(label='Intensidad (dB)')
plt.tight_layout()
plt.show()

# Mostrar gráfico de la señal en el tiempo
plt.figure(figsize=(10, 3))
plt.plot(recording)
plt.title("Forma de onda grabada")
plt.xlabel("Muestras")
plt.ylabel("Amplitud")
plt.grid()
plt.tight_layout()
plt.show()
