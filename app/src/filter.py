"""
Módulo de filtrado paso banda multitono (basado en bandpass_multitone.py)

Separa la señal en:
- Señal filtrada (passed): solo las bandas de frecuencias objetivo
- Residuo (rejected): resto de la señal
"""

from typing import Tuple, Dict, Any, List
import numpy as np


class BandpassFilter:
    """Filtro paso banda multitono en dominio frecuencia."""
    
    def __init__(self, config: Dict[str, Any], fs: int):
        """
        Inicializa el filtro.
        
        Args:
            config: Configuración del filtro desde JSON
            fs: Frecuencia de muestreo
        """
        self.fs = fs
        self.freqs_target = config["frecuencias_target"]
        self.band_half_width_hz = config["band_half_width_hz"]
    
    def apply_filter(self, audio_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Aplica filtro paso banda multitono.
        
        Args:
            audio_data: Señal de entrada (1D numpy array)
        
        Returns:
            Tuple[np.ndarray, np.ndarray, Dict]: (passed, rejected, info)
            - passed: señal filtrada (solo bandas objetivo)
            - rejected: residuo (original - filtrada)
            - info: diccionario con información del filtrado
        """
        # Convertir a mono si es necesario
        if audio_data.ndim > 1:
            x = np.mean(audio_data, axis=1).astype(np.float64)
        else:
            x = audio_data.astype(np.float64)
        
        N = x.shape[0]
        
        # FFT real
        X = np.fft.rfft(x)
        freqs_fft = np.fft.rfftfreq(N, d=1.0/self.fs)
        
        # Construir máscara de paso
        mask = np.zeros_like(freqs_fft, dtype=bool)
        freqs_target = [float(f) for f in self.freqs_target]
        
        for f0 in freqs_target:
            band_min = max(0.0, f0 - self.band_half_width_hz)
            band_max = min(self.fs / 2.0, f0 + self.band_half_width_hz)
            mask |= (freqs_fft >= band_min) & (freqs_fft <= band_max)
        
        # Aplicar máscara
        X_passed = np.zeros_like(X)
        X_passed[mask] = X[mask]
        X_rejected = X - X_passed
        
        # Debug: nivel dentro/fuera de banda
        mag = np.abs(X_passed)
        mag_in = mag[mask]
        mag_out = mag[~mask]
        
        max_in = float(np.max(mag_in)) if mag_in.size > 0 else 0.0
        max_out = float(np.max(mag_out)) if mag_out.size > 0 else 0.0
        ratio = max_out / max_in if max_in > 0 else 0.0
        
        #print("\n[FILTRO] Espectro tras aplicar máscara:")
        #print(f"  Máx. magnitud dentro de banda : {max_in:.6f}")
        #print(f"  Máx. magnitud fuera de banda  : {max_out:.6f}")
        #print(f"  Relación fuera/dentro         : {ratio:.6f}")
        
        # Volver al dominio temporal
        x_passed = np.fft.irfft(X_passed, n=N)
        x_rejected = np.fft.irfft(X_rejected, n=N)
        
        # Información
        def _rms(sig: np.ndarray) -> float:
            sig = sig.astype(np.float64)
            return float(np.sqrt(np.mean(sig ** 2)))
        
        info = {
            "fs": self.fs,
            "n_samples": int(N),
            "freqs_target": freqs_target,
            "band_half_width_hz": float(self.band_half_width_hz),
            "rms_original": _rms(x),
            "rms_passed": _rms(x_passed),
            "rms_rejected": _rms(x_rejected),
        }
        
        return x_passed, x_rejected, info
