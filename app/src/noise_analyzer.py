"""
Módulo de análisis de ruido y distorsión (basado en thdn_snr_bandpass.py)

Calcula THD+N, SNR y THD a partir de señal filtrada y residuo.
"""

from typing import Tuple, Dict, Any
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
        
        # Parámetros de procesado
        self.trim_start_ms = self.config["trim_start_ms"]
        self.trim_end_ms = self.config["trim_end_ms"]
        self.use_hann_window = self.config["use_hann_window"]
        self.band_low_hz = self.config["band_low_hz"]
        self.band_high_hz = self.config["band_high_hz"]
        self.peak_margin_db = self.config["peak_margin_db"]
        self.mask_half_width_bins = self.config["mask_half_width_bins"]
        self.min_bin_for_mask = self.config["min_bin_for_mask"]
        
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
    
    def _separate_noise_and_lines(self, x_rejected: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Separa ruido y líneas del residuo.
        
        Returns:
            Tuple[np.ndarray, np.ndarray]: (noise_only, lines_only)
        """
        x = x_rejected
        N = len(x)
        xw = self._apply_hann(x) if self.use_hann_window else x
        
        X = np.fft.rfft(xw)
        mag = np.abs(X) + 1e-20
        mag_db = 20.0 * np.log10(mag)
        median_db = float(np.median(mag_db))
        
        is_peak = mag_db > (median_db + float(self.peak_margin_db))
        is_peak[:max(0, int(self.min_bin_for_mask))] = False
        
        # Ruido-only: anula picos
        X_noise = X.copy()
        peak_idxs = np.where(is_peak)[0]
        for k in peak_idxs:
            k0 = max(self.min_bin_for_mask, k - self.mask_half_width_bins)
            k1 = min(len(X_noise) - 1, k + self.mask_half_width_bins)
            X_noise[k0:k1+1] = 0.0 + 0.0j
        noise_only = np.fft.irfft(X_noise, n=N)
        
        # Líneas-only: conserva solo picos
        X_lines = np.zeros_like(X)
        for k in peak_idxs:
            k0 = max(self.min_bin_for_mask, k - self.mask_half_width_bins)
            k1 = min(len(X_lines) - 1, k + self.mask_half_width_bins)
            X_lines[k0:k1+1] = X[k0:k1+1]
        lines_only = np.fft.irfft(X_lines, n=N)
        
        return noise_only, lines_only
    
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
        
        if rms_passed < 1e-20:
            thdn_db = float("-inf")
            thdn_pct = float("inf")
        else:
            thdn_db = 20.0 * np.log10((rms_rejected + 1e-20) / (rms_passed + 1e-20))
            thdn_pct = 100.0 * (10.0 ** (thdn_db / 20.0))
        
        # Separar ruido y líneas
        noise_only, lines_only = self._separate_noise_and_lines(xr)
        rms_noise_only = self._rms(noise_only)
        rms_lines_only = self._rms(lines_only)
        
        # SNR
        if rms_noise_only < 1e-20 or rms_passed < 1e-20:
            snr_db = float("inf")
        else:
            snr_db = 20.0 * np.log10(rms_passed / rms_noise_only)
        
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
            "rms_passed": float(rms_passed),
            "rms_rejected": float(rms_rejected),
            "thdn_db": float(thdn_db),
            "thdn_pct": float(thdn_pct),
            "snr_db": float(snr_db),
            "thd_db": float(thd_db),
            "thd_pct": float(thd_pct),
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
        print(
            f"THD+N: {result['thdn_db']:.2f} dB  (~ {result['thdn_pct']:.2f} %)   "
            f"[lim <= {result['thresholds']['THDN_MAX_DB']:.1f} dB] -> {tag(result['ok']['THDN'])}"
        )
        print(
            f"SNR:   {result['snr_db']:.2f} dB                   "
            f"[lim >= {result['thresholds']['SNR_MIN_DB']:.1f} dB]  -> {tag(result['ok']['SNR'])}"
        )
        print(
            f"THD:   {result['thd_db']:.2f} dB  (~ {result['thd_pct']:.2f} %)   "
            f"[lim <= {result['thresholds']['THD_MAX_DB']:.1f} dB] -> {tag(result['ok']['THD'])}"
        )
        
        overall = "OK" if result["ok"]["OVERALL"] else "NOK"
        print(f"\n{'='*60}\nRESULTADO GLOBAL: {overall}\n{'='*60}")
