"""
Módulo de análisis de tonos (basado en tone_bandpass_analysis.py)

Analiza la señal filtrada para verificar frecuencias, amplitudes y equilibrio.
"""

from typing import Dict, Any, List, Optional
import numpy as np


class ToneAnalyzer:
    """Analizador de multitono con configuración por perfil."""
    
    def __init__(self, profile_config: Dict[str, Any], fs: int):
        """
        Inicializa el analizador.
        
        Args:
            profile_config: Configuración del perfil desde JSON
            fs: Frecuencia de muestreo
        """
        self.fs = fs
        self.config = profile_config["analisis_tono"]
        self.profile_name = profile_config["nombre"]
        
        # Parámetros
        self.freqs_nominal = self.config["frecuencias_nominales"]
        self.target_levels_dbfs = {float(k): v for k, v in self.config["target_levels_dbfs"].items()}
        self.target_tol_db = self.config["target_tol_db"]
        self.freq_tol_hz = self.config["freq_tol_hz"]
        self.freq_tol_rel = self.config["freq_tol_rel"]
        self.balance_tol_db = self.config["balance_tol_db"]
        self.balance_pattern_tol_db = self.config["balance_pattern_tol_db"]
        self.use_target_levels = self.config["use_target_levels"]
        self.auto_tune_freqs = self.config["auto_tune_freqs"]
        self.search_width_hz = self.config["search_width_hz"]
        self.rms_min_dbfs = self.config["rms_min_dbfs"]
        self.rms_max_dbfs = self.config["rms_max_dbfs"]
        
        # Referencia para equilibrio (modo producción)
        self.ref_balance_levels_dbfs = self.target_levels_dbfs if self.balance_pattern_tol_db > 0 else None
    
    def _estimate_peak_freqs(self, x: np.ndarray) -> List[float]:
        """Estima frecuencias reales de los picos."""
        x = np.asarray(x, dtype=np.float64)
        N = x.shape[0]
        
        # Ventana Hann
        window = np.hanning(N)
        xw = x * window
        
        # FFT real
        X = np.fft.rfft(xw)
        mag = np.abs(X)
        n_bins = mag.shape[0]
        
        freqs_nominal = [float(f) for f in self.freqs_nominal]
        freqs_est = []
        eps = 1e-20
        
        for f0 in freqs_nominal:
            # Banda de búsqueda
            f_min = max(0.0, f0 - self.search_width_hz)
            f_max = min(self.fs / 2.0, f0 + self.search_width_hz)
            
            # Índices FFT
            k_min = int(np.floor(f_min * N / self.fs))
            k_max = int(np.ceil(f_max * N / self.fs))
            k_min = max(0, k_min)
            k_max = min(n_bins - 1, k_max)
            
            if k_max <= k_min:
                k_peak = int(round(f0 * N / self.fs))
                k_peak = max(0, min(n_bins - 1, k_peak))
                freqs_est.append(k_peak * self.fs / N)
                continue
            
            # Máximo en la ventana
            mag_slice = mag[k_min : k_max + 1]
            k_peak_local = int(np.argmax(mag_slice))
            k_peak = k_min + k_peak_local
            
            # Interpolación parabólica
            if 1 <= k_peak <= n_bins - 2:
                y1 = np.log(mag[k_peak - 1] + eps)
                y2 = np.log(mag[k_peak] + eps)
                y3 = np.log(mag[k_peak + 1] + eps)
                
                denom = (y1 - 2.0 * y2 + y3)
                if abs(denom) > 1e-12:
                    delta = 0.5 * (y1 - y3) / denom
                else:
                    delta = 0.0
                k_ref = k_peak + delta
            else:
                k_ref = float(k_peak)
            
            f_real = k_ref * self.fs / N
            freqs_est.append(f_real)
        
        return freqs_est
    
    def analyze(self, audio_passed: np.ndarray) -> Dict[str, Any]:
        """
        Analiza la señal filtrada.
        
        Args:
            audio_passed: Señal filtrada (numpy array 1D)
        
        Returns:
            Dict con resultados del análisis
        """
        x = audio_passed.astype(np.float64)
        N = x.shape[0]
        
        if N < 2:
            raise ValueError("Señal demasiado corta (N < 2)")
        
        freqs_nominal = [float(f) for f in self.freqs_nominal]
        
        # Estimar frecuencias reales
        if self.auto_tune_freqs:
            freqs_used = self._estimate_peak_freqs(x)
        else:
            freqs_used = freqs_nominal
        
        # Lock-in por tono
        n = np.arange(N, dtype=np.float64)
        A_list = []
        tones_info = {}
        
        for f_est in freqs_used:
            omega = 2.0 * np.pi * f_est / self.fs
            cos_ref = np.cos(omega * n)
            sin_ref = np.sin(omega * n)
            
            I = (2.0 / N) * np.sum(x * cos_ref)
            Q = (2.0 / N) * np.sum(x * sin_ref)
            
            A = np.hypot(I, Q)
            A_rms = A / np.sqrt(2.0)
            A_list.append(A_rms)
            
            tones_info[f_est] = {"f_est": f_est, "A": A, "A_rms": A_rms}
        
        A_array = np.array(A_list, dtype=np.float64)
        
        # Amplitud en dBFS
        eps = 1e-20
        A_rms_dbfs = 20.0 * np.log10(A_array + eps)
        amp_abs_ok_flags = (A_rms_dbfs >= self.rms_min_dbfs) & (A_rms_dbfs <= self.rms_max_dbfs)
        
        # Equilibrio genérico
        A_mean = float(np.mean(A_array))
        if A_mean <= 0:
            A_rel_db = np.full_like(A_array, np.nan)
            amp_balance_ok_flags = np.zeros_like(A_array, dtype=bool)
        else:
            ratios = A_array / A_mean
            A_rel_db = 20.0 * np.log10(ratios + eps)
            amp_balance_ok_flags = np.abs(A_rel_db) <= self.balance_tol_db
        
        # Equilibrio por patrón
        balance_pattern_offsets = None
        amp_balance_pattern_ok_flags = None
        
        if self.ref_balance_levels_dbfs is not None:
            ref_levels = np.array(
                [self.ref_balance_levels_dbfs[f] for f in freqs_nominal],
                dtype=np.float64,
            )
            ref_mean = float(np.mean(ref_levels))
            ref_rel = ref_levels - ref_mean
            
            meas_levels = A_rms_dbfs
            meas_mean = float(np.mean(meas_levels))
            meas_rel = meas_levels - meas_mean
            
            balance_pattern_offsets = meas_rel - ref_rel
            amp_balance_pattern_ok_flags = (
                np.abs(balance_pattern_offsets) <= self.balance_pattern_tol_db
            )
        
        # Frecuencia
        freq_ok_flags = []
        delta_f_list = []
        for f0_nom, f_est in zip(freqs_nominal, freqs_used):
            delta_f = f_est - f0_nom
            delta_f_list.append(delta_f)
            tol = max(self.freq_tol_hz, abs(f0_nom) * self.freq_tol_rel)
            freq_ok_flags.append(abs(delta_f) <= tol)
        
        freq_ok_flags = np.array(freq_ok_flags, dtype=bool)
        delta_f_array = np.array(delta_f_list, dtype=np.float64)
        
        # Construir resultado
        result_tones = {}
        overall_ok = True
        
        for idx, f0_nom in enumerate(freqs_nominal):
            f_est = freqs_used[idx]
            A = tones_info[f_est]["A"]
            A_rms = tones_info[f_est]["A_rms"]
            A_rms_db = float(A_rms_dbfs[idx])
            A_rel = float(A_rel_db[idx])
            
            amp_abs_ok = bool(amp_abs_ok_flags[idx])
            bal_ok_generic = bool(amp_balance_ok_flags[idx])
            
            # Equilibrio por patrón
            if amp_balance_pattern_ok_flags is not None:
                bal_ok = bool(amp_balance_pattern_ok_flags[idx])
                bal_pattern_offset = float(balance_pattern_offsets[idx])
            else:
                bal_ok = bal_ok_generic
                bal_pattern_offset = None
            
            freq_ok = bool(freq_ok_flags[idx])
            
            # Nivel objetivo
            ideal_level = None
            amp_target_ok = None
            if f0_nom in self.target_levels_dbfs:
                ideal_level = float(self.target_levels_dbfs[f0_nom])
                diff_db = A_rms_db - ideal_level
                amp_target_ok = abs(diff_db) <= self.target_tol_db
            
            # OK por tono
            if self.use_target_levels and f0_nom in self.target_levels_dbfs:
                tone_ok = bool(
                    (amp_target_ok is not None and amp_target_ok)
                    and freq_ok
                    and bal_ok
                )
            else:
                tone_ok = bool(amp_abs_ok and bal_ok_generic and freq_ok)
            
            overall_ok = overall_ok and tone_ok
            
            result_tones[f0_nom] = {
                "f_est": float(f_est),
                "delta_f": float(delta_f_array[idx]),
                "freq_tol_hz_used": float(max(self.freq_tol_hz, abs(f0_nom) * self.freq_tol_rel)),
                "freq_ok": freq_ok,
                "A": float(A),
                "A_rms": float(A_rms),
                "A_rms_dbfs": A_rms_db,
                "amp_abs_ok": amp_abs_ok,
                "A_rel_db": A_rel,
                "balance_tol_db": float(self.balance_tol_db),
                "amp_balance_ok": bal_ok,
                "ideal_level_dbfs": ideal_level,
                "target_tol_db": float(self.target_tol_db) if ideal_level is not None else None,
                "amp_target_ok": amp_target_ok,
                "balance_pattern_offset_db": bal_pattern_offset,
                "balance_pattern_tol_db": float(self.balance_pattern_tol_db)
                    if balance_pattern_offsets is not None else None,
                "tone_ok": tone_ok,
            }
        
        result = {
            "perfil": self.profile_name,
            "fs": self.fs,
            "n_samples": int(N),
            "freqs_nominal": freqs_nominal,
            "freqs_estimated": freqs_used,
            "tones": result_tones,
            "overall_ok": bool(overall_ok),
        }
        
        return result
    
    def print_results(self, result: Dict[str, Any]):
        """Imprime resultados del análisis."""
        print(f"\n{'='*60}")
        print(f"ANALISIS DE TONOS - {result['perfil']}")
        print(f"{'='*60}")
        
        for f0 in result["freqs_nominal"]:
            info = result["tones"][f0]
            
            amp_db = info["A_rms_dbfs"]
            f_est = info["f_est"]
            tone_ok = info["tone_ok"]
            
            amp_ok = info["amp_target_ok"]
            freq_ok = info["freq_ok"]
            bal_ok = info["amp_balance_ok"]
            
            ideal = info["ideal_level_dbfs"]
            tol_db = info["target_tol_db"]
            freq_tol = info["freq_tol_hz_used"]
            
            print(f"\nTono {f0:.1f} Hz:")
            print(
                f"  Amplitud : {amp_db:7.2f} dBFS "
                f"(objetivo {ideal if ideal is not None else 'N/A'} "
                f"+/- {tol_db if tol_db is not None else 'N/A'} dB) "
                f"-> {'OK' if amp_ok else 'NOK'}"
            )
            print(
                f"  Frec. est: {f_est:8.2f} Hz "
                f"(Delta_f = {info['delta_f']:+.2f} Hz, "
                f"tol +/-{freq_tol:.2f} Hz) "
                f"-> {'OK' if freq_ok else 'NOK'}"
            )
            
            # Equilibrio
            if info["balance_pattern_tol_db"] is not None:
                print(
                    f"  Equilibrio (patron): "
                    f"offset = {info['balance_pattern_offset_db']:+.2f} dB "
                    f"(tol +/-{info['balance_pattern_tol_db']:.1f} dB) "
                    f"-> {'OK' if bal_ok else 'NOK'}"
                )
            else:
                print(
                    f"  Equilibrio (relativo): "
                    f"{info['A_rel_db']:+.2f} dB "
                    f"(tol +/-{info['balance_tol_db']:.1f} dB) "
                    f"-> {'OK' if bal_ok else 'NOK'}"
                )
            
            print(f"  Resultado tono: {'OK' if tone_ok else 'NOK'}")
        
        print(
            f"\n{'='*60}\n"
            f"Resultado global multitono: {'OK' if result['overall_ok'] else 'NOK'}\n"
            f"{'='*60}"
        )
