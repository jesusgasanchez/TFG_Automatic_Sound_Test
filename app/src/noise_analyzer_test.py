"""
Módulo de análisis de ruido y distorsión (basado en thdn_snr_bandpass.py)

Calcula THD+N, SNR y THD a partir de señal filtrada y residuo.
"""

from typing import Tuple, Dict, Any, List
import numpy as np


class NoiseAnalyzer:
    """Analizador de THD+N, SNR y THD."""
    
    def __init__(self, profile_config: Dict[str, Any], fs: int):
        """
        Inicializa el analizador.
        
        Args:
            profile_config: Configuración del perfil desde JSON
            fs: Frecuencia de muestreo
        """
        self.fs = fs
        self.config = profile_config["analisis_ruido"]
        self.profile_name = profile_config["nombre"]
        
        # Obtener frecuencias fundamentales del análisis de tono
        self.fundamental_freqs = profile_config["analisis_tono"]["frecuencias_nominales"]
        
        # Parámetros de procesado
        self.trim_start_ms = self.config["trim_start_ms"]
        self.trim_end_ms = self.config["trim_end_ms"]
        self.use_hann_window = self.config["use_hann_window"]
        self.band_low_hz = self.config["band_low_hz"]
        self.band_high_hz = self.config["band_high_hz"]
        self.peak_margin_db = self.config["peak_margin_db"]
        self.mask_half_width_bins = self.config["mask_half_width_bins"]
        self.min_bin_for_mask = self.config["min_bin_for_mask"]
        
        # Parámetros para detección de armónicos
        self.max_harmonic_order = 10  # Buscar hasta el 10º armónico
        self.harmonic_search_width_hz = 20.0  # Ancho de búsqueda alrededor de cada armónico
        
        # Umbrales
        self.thdn_max_db = self.config["umbrales"]["thdn_max_db"]
        self.thd_max_db = self.config["umbrales"]["thd_max_db"]
        self.snr_min_db = self.config["umbrales"]["snr_min_db"]
    
    def _apply_time_gate(self, x: np.ndarray) -> np.ndarray:
        """Aplica recorte temporal."""
        n0 = int(max(0.0, self.trim_start_ms) * 1e-3 * self.fs)
        n1 = int(max(0.0, self.trim_end_ms) * 1e-3 * self.fs)
        if n0 + n1 >= len(x):
            return x.copy()
        return x[n0:len(x)-n1].copy()
    
    def _apply_hann(self, x: np.ndarray) -> np.ndarray:
        """Aplica ventana Hann."""
        w = np.hanning(len(x))
        return x * w
    
    def _band_limit(self, x: np.ndarray) -> np.ndarray:
        """Limita banda de frecuencias."""
        N = len(x)
        X = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(N, d=1.0/self.fs)
        low = max(0.0, self.band_low_hz)
        high = self.fs/2.0 if self.band_high_hz is None else min(self.fs/2.0, float(self.band_high_hz))
        mask = (freqs >= low) & (freqs <= high)
        X_band = np.zeros_like(X)
        X_band[mask] = X[mask]
        return np.fft.irfft(X_band, n=N)
    
    def _rms(self, x: np.ndarray) -> float:
        """Calcula RMS."""
        return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    
    def _separate_noise_and_lines(self, x_rejected: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        Separa ruido y líneas (armónicos) del residuo.
        
        Busca específicamente armónicos de las frecuencias fundamentales,
        en lugar de detectar picos genéricamente.
        
        Returns:
            Tuple[np.ndarray, np.ndarray, List[Dict]]: (noise_only, lines_only, detected_lines)
        """
        x = x_rejected
        N = len(x)
        
        X = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(N, d=1.0/self.fs)
        mag = np.abs(X) + 1e-20
        mag_db = 20.0 * np.log10(mag)
        
        # Identificar bins de armónicos
        harmonic_bins = set()
        detected_lines = []
        
        # Para cada frecuencia fundamental
        for f0 in self.fundamental_freqs:
            # Buscar armónicos (2º, 3º, 4º, etc.)
            for n in range(2, self.max_harmonic_order + 1):
                f_harmonic = f0 * n
                
                # Solo buscar armónicos dentro del rango Nyquist
                if f_harmonic > self.fs / 2:
                    break
                
                # Encontrar el bin con máxima energía cerca del armónico esperado
                f_min = f_harmonic - self.harmonic_search_width_hz
                f_max = f_harmonic + self.harmonic_search_width_hz
                
                # Convertir a índices de bins
                k_min = int(np.floor(f_min * N / self.fs))
                k_max = int(np.ceil(f_max * N / self.fs))
                k_min = max(self.min_bin_for_mask, k_min)
                k_max = min(len(mag) - 1, k_max)
                
                if k_min >= k_max:
                    continue
                
                # Encontrar pico en la ventana
                mag_slice = mag[k_min:k_max+1]
                k_peak_local = int(np.argmax(mag_slice))
                k_peak = k_min + k_peak_local
                
                # Verificar que el pico sea significativo
                # Usar un threshold más permisivo basado en la magnitud absoluta
                # Si el pico es al menos -60 dB, considerarlo
                if mag_db[k_peak] > -60.0:
                    # Marcar el bin del pico y sus vecinos
                    k0 = max(self.min_bin_for_mask, k_peak - self.mask_half_width_bins)
                    k1 = min(len(X) - 1, k_peak + self.mask_half_width_bins)
                    
                    for k in range(k0, k1 + 1):
                        harmonic_bins.add(k)
                    
                    detected_lines.append({
                        'freq_hz': float(freqs[k_peak]),
                        'magnitude_db': float(mag_db[k_peak]),
                        'fundamental_hz': float(f0),
                        'harmonic_order': int(n),
                        'expected_freq_hz': float(f_harmonic)
                    })
        
        # Construir señales de ruido y líneas
        harmonic_bins_array = np.array(sorted(harmonic_bins))
        
        # Diagnóstico: calcular energía total del residuo y energía de armónicos
        total_power = float(np.sum(mag**2))
        harmonic_power = float(np.sum(mag[harmonic_bins_array]**2)) if len(harmonic_bins_array) > 0 else 0.0
        noise_power = total_power - harmonic_power
        
        print(f"\n  [DEBUG] Composición del residuo:")
        print(f"    Total de bins FFT: {len(mag)}")
        print(f"    Bins marcados como armónicos: {len(harmonic_bins_array)}")
        print(f"    Energía total del residuo: {10*np.log10(total_power + 1e-20):.1f} dB")
        print(f"    Energía en armónicos: {10*np.log10(harmonic_power + 1e-20):.1f} dB ({100*harmonic_power/(total_power+1e-20):.1f}%)")
        print(f"    Energía en ruido: {10*np.log10(noise_power + 1e-20):.1f} dB ({100*noise_power/(total_power+1e-20):.1f}%)")
        
        # Ruido-only: todo excepto los armónicos
        X_noise = X.copy()
        X_noise[harmonic_bins_array] = 0.0 + 0.0j
        noise_only = np.fft.irfft(X_noise, n=N)
        
        # Líneas-only: solo los armónicos
        X_lines = np.zeros_like(X)
        X_lines[harmonic_bins_array] = X[harmonic_bins_array]
        lines_only = np.fft.irfft(X_lines, n=N)
        
        return noise_only, lines_only, detected_lines
    
    def _identify_harmonic(self, freq: float) -> str:
        """Intenta identificar si una frecuencia es armónico de alguna fundamental."""
        for f0 in self.fundamental_freqs:
            ratio = freq / f0
            n = int(round(ratio))
            if n >= 2 and abs(ratio - n) < 0.02:  # Tolerancia 2%
                return f"H{n} de {f0:.0f}Hz"
        return "Espurio"
    
    def analyze(self, audio_passed: np.ndarray, audio_rejected: np.ndarray) -> Dict[str, Any]:
        """
        Analiza THD+N, SNR y THD.
        
        Args:
            audio_passed: Señal filtrada (numpy array 1D)
            audio_rejected: Residuo (numpy array 1D)
        
        Returns:
            Dict con resultados del análisis
        """
        # Convertir a mono si es necesario
        if audio_passed.ndim > 1:
            xp = np.mean(audio_passed, axis=1).astype(np.float64)
        else:
            xp = audio_passed.astype(np.float64)
        
        if audio_rejected.ndim > 1:
            xr = np.mean(audio_rejected, axis=1).astype(np.float64)
        else:
            xr = audio_rejected.astype(np.float64)
        
        # Time-gate
        xp = self._apply_time_gate(xp)
        xr = self._apply_time_gate(xr)
        
        # Ventana temporal
        if self.use_hann_window:
            xp = self._apply_hann(xp)
            xr = self._apply_hann(xr)
        
        # Limitar banda
        xp = self._band_limit(xp)
        xr = self._band_limit(xr)
        
        # THD+N
        rms_passed = self._rms(xp)
        rms_rejected = self._rms(xr)
        
        # RMS original (reconstruir de passed + rejected en potencia)
        rms_original = np.sqrt(rms_passed**2 + rms_rejected**2)
        
        # Métricas de composición respecto a señal original
        signal_purity_pct = 100.0 * (rms_passed**2 / (rms_original**2 + 1e-40))  # % energía útil
        contamination_pct = 100.0 * (rms_rejected**2 / (rms_original**2 + 1e-40))  # % energía residuo
        
        if rms_passed < 1e-20:
            thdn_db = float("-inf")
            thdn_pct = float("inf")
        else:
            thdn_db = 20.0 * np.log10((rms_rejected + 1e-20) / (rms_passed + 1e-20))
            thdn_pct = 100.0 * (10.0 ** (thdn_db / 20.0))
        
        # Separar ruido y líneas
        noise_only, lines_only, detected_lines = self._separate_noise_and_lines(xr)
        rms_noise_only = self._rms(noise_only)
        rms_lines_only = self._rms(lines_only)
        
        # SNR
        if rms_noise_only < 1e-20 or rms_passed < 1e-20:
            snr_db = float("inf")
            snr_pct = 0.0
        else:
            snr_db = 20.0 * np.log10(rms_passed / rms_noise_only)
            # Porcentaje = ruido como % de la señal
            snr_pct = 100.0 * (rms_noise_only / rms_passed)
        
        # THD
        if rms_passed < 1e-20:
            thd_db = float("-inf")
            thd_pct = float("inf")
        else:
            thd_db = 20.0 * np.log10((rms_lines_only + 1e-20) / (rms_passed + 1e-20))
            thd_pct = 100.0 * (10.0 ** (thd_db / 20.0))
        
        # OK/NOK
        ok_thdn = thdn_db <= self.thdn_max_db
        ok_snr = snr_db >= self.snr_min_db
        ok_thd = thd_db <= self.thd_max_db
        ok_all = bool(ok_thdn and ok_snr and ok_thd)
        
        return {
            "perfil": self.profile_name,
            "fs": self.fs,
            "n_passed": int(len(xp)),
            "n_rejected": int(len(xr)),
            "rms_original": float(rms_original),
            "rms_passed": float(rms_passed),
            "rms_rejected": float(rms_rejected),
            "signal_purity_pct": float(signal_purity_pct),
            "contamination_pct": float(contamination_pct),
            "thdn_db": float(thdn_db),
            "thdn_pct": float(thdn_pct),
            "snr_db": float(snr_db),
            "snr_pct": float(snr_pct),
            "thd_db": float(thd_db),
            "thd_pct": float(thd_pct),
            "detected_lines": detected_lines,
            "ok": {
                "THDN": bool(ok_thdn),
                "SNR": bool(ok_snr),
                "THD": bool(ok_thd),
                "OVERALL": ok_all,
            },
            "thresholds": {
                "THDN_MAX_DB": float(self.thdn_max_db),
                "SNR_MIN_DB": float(self.snr_min_db),
                "THD_MAX_DB": float(self.thd_max_db),
            },
        }
    
    def print_results(self, result: Dict[str, Any]):
        """Imprime resultados del análisis."""
        def tag(ok: bool) -> str:
            return "OK " if ok else "NOK"
        
        print(f"\n{'='*60}")
        print(f"ANALISIS DE RUIDO Y DISTORSION - {result['perfil']}")
        print(f"{'='*60}")
        print(f"fs: {result['fs']} Hz | N_passed: {result['n_passed']} | N_rejected: {result['n_rejected']}")
        print(f"\nComposicion de la señal original:")
        print(f"  Pureza (señal útil):    {result['signal_purity_pct']:.1f}%")
        print(f"  Contaminacion (residuo): {result['contamination_pct']:.1f}%")
        print(f"\nMétricas de calidad (referencia: señal útil):")
        print(
            f"THD+N: {result['thdn_db']:.2f} dB  (~ {result['thdn_pct']:.2f} %)   "
            f"[lim <= {result['thresholds']['THDN_MAX_DB']:.1f} dB] -> {tag(result['ok']['THDN'])}"
        )
        print(
            f"SNR:   {result['snr_db']:.2f} dB  (~ {result['snr_pct']:.2f} %)   "
            f"[lim >= {result['thresholds']['SNR_MIN_DB']:.1f} dB]  -> {tag(result['ok']['SNR'])}"
        )
        print(
            f"THD:   {result['thd_db']:.2f} dB  (~ {result['thd_pct']:.2f} %)   "
            f"[lim <= {result['thresholds']['THD_MAX_DB']:.1f} dB] -> {tag(result['ok']['THD'])}"
        )
        
        overall = "OK" if result["ok"]["OVERALL"] else "NOK"
        print(f"\n{'='*60}\nRESULTADO GLOBAL: {overall}\n{'='*60}")
