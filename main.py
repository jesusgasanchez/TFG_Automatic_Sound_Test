"""
main.py - Orquestador del flujo completo de análisis de audio

Ejecuta el flujo completo:
1. Captura de audio (SEQ1 y SEQ2)
2. Filtrado de señales
3. Análisis de tonos
4. Análisis de ruido y distorsión

Uso:
    python main.py [panel_type]
    
    panel_type: z50, z70v2, z100 (opcional, por defecto usa 'base')
    
Ejemplos:
    python main.py          # Usa perfil 'base'
    python main.py z50      # Usa perfil 'z50'
    python main.py z70v2    # Usa perfil 'z70v2'
    python main.py z100     # Usa perfil 'z100'
"""

from __future__ import annotations  # Permite usar type hints sin importar los módulos

import json
import sys
import threading
from pathlib import Path
from typing import Dict, Any, Tuple, TYPE_CHECKING

# Imports solo para type hints (no se ejecutan en runtime)
if TYPE_CHECKING:
    import numpy as np

# Imports pesados se cargan con lazy loading (después de validación)
# numpy, AudioCapture, BandpassFilter, ToneAnalyzer, NoiseAnalyzer


class AudioAnalysisPipeline:
    """Pipeline completo de análisis de audio."""
    
    def __init__(self, panel_type: str = "base"):
        """
        Inicializa el pipeline cargando configuraciones.
        
        Args:
            panel_type: Tipo de panel (z50, z70v2, z100, base). Por defecto 'base'.
        """
        # Lazy imports - cargar módulos pesados solo cuando sea necesario
        global np, AudioCapture, BandpassFilter, ToneAnalyzer, NoiseAnalyzer
        import numpy as np
        sys.path.insert(0, str(Path(__file__).parent / "app" / "src"))
        from app.src.capture import AudioCapture
        from app.src.filter import BandpassFilter
        from app.src.tone_analyzer import ToneAnalyzer
        from app.src.noise_analyzer import NoiseAnalyzer
        
        self.base_dir = Path(__file__).parent / "app" / "config"
        
        # Validar panel_type
        valid_panels = ["z50", "z70v2", "z100", "base"]
        if panel_type not in valid_panels:
            raise ValueError(
                f"Panel type '{panel_type}' no válido. "
                f"Opciones: {', '.join(valid_panels)}"
            )
        
        # Cargar configuraciones
        self.config_general = self._load_json("config_general.json")
        self.config_captura = self._load_json("config_captura.json")
        self.config_filtrado = self._load_json("config_filtrado.json")
        self.config_perfiles = self._load_json("config_perfiles.json")
        
        # Frecuencia de muestreo
        self.fs = self.config_general["frecuencia_muestreo"]
        
        # Perfil activo según panel_type
        self.perfil_activo = panel_type
    
    def _load_json(self, filename: str) -> Dict[str, Any]:
        """Carga archivo JSON. en diccionario de Python"""
        filepath = self.base_dir / filename
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _get_profile_config(self, seq_type: str) -> Dict[str, Any]:
        """
        Obtiene configuración del perfil según tipo de secuencia.
        
        Args:
            seq_type: "SEQ1" o "SEQ2"
            self.perfil_activo: Perfil activo (z50, z70v2, z100, base)
            
        Returns:
            Dict con configuración del perfil
        """
        profile_key = f"{self.perfil_activo}_{seq_type.lower()}"
        if profile_key not in self.config_perfiles:
            raise ValueError(f"Perfil {profile_key} no encontrado en config_perfiles.json")
        return self.config_perfiles[profile_key]
    
    def process_sequence(self, seq_type: str, audio_data: np.ndarray) -> Dict[str, Any]:
        """
        Procesa una secuencia completa: filtrado -> analisis tono -> analisis ruido.
        
        Args:
            seq_type: "SEQ1" o "SEQ2"
            audio_data: Datos de audio capturados
        
        Returns:
            Dict con todos los resultados
        """
        # Obtener configuración del perfil
        profile_config = self._get_profile_config(seq_type)
        
        # 1. FILTRADO
        bandpass = BandpassFilter(self.config_filtrado, self.fs)
        passed, rejected, filter_info = bandpass.apply_filter(audio_data)
        
        # 2. ANÁLISIS DE TONOS
        tone_analyzer = ToneAnalyzer(profile_config, self.fs)
        tone_results = tone_analyzer.analyze(passed)
        
        # 3. ANÁLISIS DE RUIDO
        noise_analyzer = NoiseAnalyzer(profile_config, self.fs)
        noise_results = noise_analyzer.analyze(passed, rejected)
        
        # Resultado consolidado
        overall_ok = tone_results["overall_ok"] and noise_results["ok"]["OVERALL"]
        
        return {
            "seq_type": seq_type,
            "filter_info": filter_info,
            "tone_analysis": tone_results,
            "noise_analysis": noise_results,
            "overall_ok": overall_ok
        }
    
    def run_seq1(self, capture: AudioCapture, results: Dict[str, Any]):
        """Ejecuta SEQ1 (2 variantes) en un hilo."""
        try:
            audio_captures = capture.run_all_sequence_1()
            
            seq1_results = {}
            
            # Procesar señal derecha
            audio_der, fs = audio_captures['der']
            seq1_results['der'] = self.process_sequence("SEQ1", audio_der)
            
            # Procesar señal izquierda
            audio_izq, fs = audio_captures['izq']
            seq1_results['izq'] = self.process_sequence("SEQ1", audio_izq)
            
            # Verificar si todas pasaron
            all_ok = (
                seq1_results['der']['overall_ok'] and
                seq1_results['izq']['overall_ok']
            )
            
            results["SEQ1"] = {
                "der": seq1_results['der'],
                "izq": seq1_results['izq'],
                "overall_ok": all_ok
            }
            results["SEQ1_error"] = None
        except Exception as e:
            print(f"\n[ERROR SEQ1] {str(e)}")
            results["SEQ1"] = None
            results["SEQ1_error"] = str(e)
    
    def run_seq2(self, capture: AudioCapture, results: Dict[str, Any]):
        """Ejecuta SEQ2 en un hilo."""
        try:
            audio_seq2, fs = capture.run_sequence_2()
            result_seq2 = self.process_sequence("SEQ2", audio_seq2)
            
            results["SEQ2"] = result_seq2
            results["SEQ2_error"] = None
        except Exception as e:
            print(f"\n[ERROR SEQ2] {str(e)}")
            results["SEQ2"] = None
            results["SEQ2_error"] = str(e)
    
    def run(self):
        """Ejecuta el flujo completo."""
        # Inicializar módulo de captura
        capture = AudioCapture(self.config_captura, self.fs)
        
        # Esperar a que la pantalla esté realmente accesible por red
        capture.wait_hosts_reachable()

        # Diccionario compartido para resultados
        results = {}
        
        # Crear threads para SEQ1 y SEQ2
        thread_seq1 = threading.Thread(target=self.run_seq1, args=(capture, results))
        thread_seq2 = threading.Thread(target=self.run_seq2, args=(capture, results))
        
        # Ejecutar SEQ1 primero
        thread_seq1.start()
        thread_seq1.join()  # Esperar a que termine SEQ1
        
        # Luego ejecutar SEQ2
        thread_seq2.start()
        thread_seq2.join()  # Esperar a que termine SEQ2
        
        # Resumen final
        self._print_summary(results)
        
        return results
    
    def _print_summary(self, results: Dict[str, Any]):
        """Imprime resumen final de resultados."""
        
        # Imprimir resultados por pantalla según plantilla
        if results.get("SEQ1") and not results.get("SEQ1_error"):
            seq1 = results["SEQ1"]
            
            # ALTAVOZ DERECHO
            print("\n" + "="*24)
            print("ALTAVOZ DERECHO PANTALLA")
            print("="*24)
            der = seq1['der']
            
            # Análisis de tonos
            from app.src.tone_analyzer import ToneAnalyzer
            tone_analyzer = ToneAnalyzer(self._get_profile_config("SEQ1"), self.fs)
            tone_analyzer.print_results(der['tone_analysis'])
            
            # Análisis de ruido
            from app.src.noise_analyzer import NoiseAnalyzer
            noise_analyzer = NoiseAnalyzer(self._get_profile_config("SEQ1"), self.fs)
            noise_analyzer.print_results(der['noise_analysis'])
            
            # Resultado altavoz derecho
            status_der = "OK" if der['overall_ok'] else "NOK"
            print(f"\nRESULTADO ALTAVOZ DERECHO: {status_der}")
            
            # ALTAVOZ IZQUIERDO
            print("\n" + "="*26)
            print("ALTAVOZ IZQUIERDO PANTALLA")
            print("="*26)
            izq = seq1['izq']
            
            # Análisis de tonos
            tone_analyzer.print_results(izq['tone_analysis'])
            
            # Análisis de ruido
            noise_analyzer.print_results(izq['noise_analysis'])
            
            # Resultado altavoz izquierdo
            status_izq = "OK" if izq['overall_ok'] else "NOK"
            print(f"\nRESULTADO ALTAVOZ IZQUIERDO: {status_izq}")
        
        # MICRÓFONO
        if results.get("SEQ2") and not results.get("SEQ2_error"):
            seq2 = results["SEQ2"]
            
            print("\n" + "="*18)
            print("MICROFONO PANTALLA")
            print("="*18)
            
            # Análisis de tonos
            from app.src.tone_analyzer import ToneAnalyzer
            from app.src.noise_analyzer import NoiseAnalyzer
            tone_analyzer = ToneAnalyzer(self._get_profile_config("SEQ2"), self.fs)
            tone_analyzer.print_results(seq2['tone_analysis'])
            
            # Análisis de ruido
            noise_analyzer = NoiseAnalyzer(self._get_profile_config("SEQ2"), self.fs)
            noise_analyzer.print_results(seq2['noise_analysis'], is_microphone=True)
            
            # Resultado micrófono
            status_mic = "OK" if seq2['overall_ok'] else "NOK"
            print(f"\nRESULTADO MICROFONO PANTALLA: {status_mic}")
        
        # RESUMEN FINAL
        print("\n" + "="*70)
        print("RESUMEN FINAL")
        print("="*70)
        
        # SEQ1
        if results.get("SEQ1_error"):
            print(f"\nSEQ1: ERROR - {results['SEQ1_error']}")
        elif results.get("SEQ1"):
            seq1 = results["SEQ1"]
            status = "OK" if seq1["overall_ok"] else "NOK"
            print(f"\nTest Altavoz: {status}")
            
            # Señal derecha
            der = seq1['der']
            status_der = "OK" if der['overall_ok'] else "NOK"
            print(f"\n  SENAL DERECHA: {status_der}")
            print(f"    - Analisis de tonos: {'OK' if der['tone_analysis']['overall_ok'] else 'NOK'}")
            print(f"    - Analisis de ruido: {'OK' if der['noise_analysis']['ok']['OVERALL'] else 'NOK'}")
            
            # Señal izquierda
            izq = seq1['izq']
            status_izq = "OK" if izq['overall_ok'] else "NOK"
            print(f"\n  SENAL IZQUIERDA: {status_izq}")
            print(f"    - Analisis de tonos: {'OK' if izq['tone_analysis']['overall_ok'] else 'NOK'}")
            print(f"    - Analisis de ruido: {'OK' if izq['noise_analysis']['ok']['OVERALL'] else 'NOK'}")
        
        # SEQ2
        if results.get("SEQ2_error"):
            print(f"\nSEQ2: ERROR - {results['SEQ2_error']}")
        elif results.get("SEQ2"):
            seq2 = results["SEQ2"]
            status = "OK" if seq2["overall_ok"] else "NOK"
            print(f"\nTest Microfono: {status}")
            print(f"  - Analisis de tonos: {'OK' if seq2['tone_analysis']['overall_ok'] else 'NOK'}")
            print(f"  - Analisis de ruido: {'OK' if seq2['noise_analysis']['ok']['OVERALL'] else 'NOK'}")
        
        # Resultado global
        all_ok = (
            results.get("SEQ1") and results["SEQ1"]["overall_ok"] and
            results.get("SEQ2") and results["SEQ2"]["overall_ok"] and
            not results.get("SEQ1_error") and not results.get("SEQ2_error")
        )
        
        print("\n" + "="*70)
        if all_ok:
            print("RESULTADO GLOBAL: TODAS LAS PRUEBAS PASARON")
        else:
            print("RESULTADO GLOBAL: ALGUNAS PRUEBAS FALLARON")
        print("="*70)
        
        # JSON FINAL
        self._print_json_output(results)
    
    def _print_json_output(self, results: Dict[str, Any]):
        """Genera y muestra el JSON con los resultados."""
        json_output = {"Tests": []}
        
        # Altavoz Derecho
        if results.get("SEQ1") and not results.get("SEQ1_error"):
            der = results["SEQ1"]['der']
            der_tones = []
            for f0 in der['tone_analysis']['freqs_nominal']:
                tone_info = der['tone_analysis']['tones'][f0]
                der_tones.append({
                    "Frequency_estimated": round(tone_info['f_est'], 2),
                    "Amplitude_dBFS": round(tone_info['A_rms_dbfs'], 2),
                    "Result": "PASS" if tone_info['tone_ok'] else "FAIL"
                })
            
            json_output["Tests"].append({
                "AltavozDerecho": {
                    "Result": "PASS" if der['overall_ok'] else "FAIL",
                    "Tones": der_tones,
                    "QualityMetrics": {
                        "THD+N": {
                            "Value_dB": round(der['noise_analysis']['thdn_db'], 2),
                            "Value_percent": round(der['noise_analysis']['thdn_pct'], 2),
                            "Result": "PASS" if der['noise_analysis']['ok']['THDN'] else "FAIL"
                        },
                        "SNR": {
                            "Value_dB": round(der['noise_analysis']['snr_db'], 2),
                            "Value_percent": round(der['noise_analysis']['snr_pct'], 2),
                            "Result": "PASS" if der['noise_analysis']['ok']['SNR'] else "FAIL"
                        },
                        "THD": {
                            "Value_dB": round(der['noise_analysis']['thd_db'], 2),
                            "Value_percent": round(der['noise_analysis']['thd_pct'], 2),
                            "Result": "PASS" if der['noise_analysis']['ok']['THD'] else "FAIL"
                        }
                    }
                }
            })
            
            # Altavoz Izquierdo
            izq = results["SEQ1"]['izq']
            izq_tones = []
            for f0 in izq['tone_analysis']['freqs_nominal']:
                tone_info = izq['tone_analysis']['tones'][f0]
                izq_tones.append({
                    "Frequency_estimated": round(tone_info['f_est'], 2),
                    "Amplitude_dBFS": round(tone_info['A_rms_dbfs'], 2),
                    "Result": "PASS" if tone_info['tone_ok'] else "FAIL"
                })
            
            json_output["Tests"].append({
                "AltavozIzquierdo": {
                    "Result": "PASS" if izq['overall_ok'] else "FAIL",
                    "Tones": izq_tones,
                    "QualityMetrics": {
                        "THD+N": {
                            "Value_dB": round(izq['noise_analysis']['thdn_db'], 2),
                            "Value_percent": round(izq['noise_analysis']['thdn_pct'], 2),
                            "Result": "PASS" if izq['noise_analysis']['ok']['THDN'] else "FAIL"
                        },
                        "SNR": {
                            "Value_dB": round(izq['noise_analysis']['snr_db'], 2),
                            "Value_percent": round(izq['noise_analysis']['snr_pct'], 2),
                            "Result": "PASS" if izq['noise_analysis']['ok']['SNR'] else "FAIL"
                        },
                        "THD": {
                            "Value_dB": round(izq['noise_analysis']['thd_db'], 2),
                            "Value_percent": round(izq['noise_analysis']['thd_pct'], 2),
                            "Result": "PASS" if izq['noise_analysis']['ok']['THD'] else "FAIL"
                        }
                    }
                }
            })
        
        # Micrófono
        if results.get("SEQ2") and not results.get("SEQ2_error"):
            mic = results["SEQ2"]
            mic_tones = []
            for f0 in mic['tone_analysis']['freqs_nominal']:
                tone_info = mic['tone_analysis']['tones'][f0]
                mic_tones.append({
                    "Frequency_estimated": round(tone_info['f_est'], 2),
                    "Amplitude_dBFS": round(tone_info['A_rms_dbfs'], 2),
                    "Result": "PASS" if tone_info['tone_ok'] else "FAIL"
                })
            
            json_output["Tests"].append({
                "Microfono": {
                    "Result": "PASS" if mic['overall_ok'] else "FAIL",
                    "Tones": mic_tones,
                    "QualityMetrics": {
                        "THD+N": {
                            "Value_dB": round(mic['noise_analysis']['thdn_db'], 2),
                            "Value_percent": round(mic['noise_analysis']['thdn_pct'], 2),
                            "Result": "PASS" if mic['noise_analysis']['ok']['THDN'] else "FAIL"
                        },
                        "SNR": {
                            "Value_dB": round(mic['noise_analysis']['snr_db'], 2),
                            "Value_percent": round(mic['noise_analysis']['snr_pct'], 2),
                            "Result": "PASS" if mic['noise_analysis']['ok']['SNR'] else "FAIL"
                        },
                        "THD": {
                            "Value_dB": round(mic['noise_analysis']['thd_db'], 2),
                            "Value_percent": round(mic['noise_analysis']['thd_pct'], 2),
                            "Result": "PASS" if mic['noise_analysis']['ok']['THD'] else "FAIL"
                        }
                    }
                }
            })
        
        # Overall result
        all_ok = (
            results.get("SEQ1") and results["SEQ1"]["overall_ok"] and
            results.get("SEQ2") and results["SEQ2"]["overall_ok"] and
            not results.get("SEQ1_error") and not results.get("SEQ2_error")
        )
        json_output["OverallResult"] = "PASS" if all_ok else "FAIL"
        
        print("\n" + "="*70)
        print("RESULTADO GLOBAL: JSON")
        print("="*70)
        print("\n" + json.dumps(json_output, separators=(',', ':')))


def main():
    """Función principal."""
    try:
        # Parsear argumentos de línea de comandos
        panel_type = "base"  # Valor por defecto
        if len(sys.argv) > 1:
            panel_type = sys.argv[1].lower()
            
        # Validar que el panel_type es válido
        valid_panels = ["z50", "z70v2", "z100", "base"]
        if panel_type not in valid_panels:
            print(f"\n[ERROR] Panel type '{panel_type}' no válido.")
            print(f"Opciones válidas: {', '.join(valid_panels)}")
            print(f"\nUso: python main.py [panel_type]")
            print(f"Ejemplos:")
            print(f"  python main.py          # Usa perfil 'base'")
            print(f"  python main.py z50      # Usa perfil 'z50'")
            print(f"  python main.py z70v2    # Usa perfil 'z70v2'")
            print(f"  python main.py z100     # Usa perfil 'z100'")
            sys.exit(1)
        
        # Ejecutar pipeline con el panel_type especificado
        pipeline = AudioAnalysisPipeline(panel_type=panel_type)
        results = pipeline.run()
        
        # Código de salida según resultados
        all_ok = (
            results.get("SEQ1") and results["SEQ1"]["overall_ok"] and
            results.get("SEQ2") and results["SEQ2"]["overall_ok"] and
            not results.get("SEQ1_error") and not results.get("SEQ2_error")
        )
        
        sys.exit(0 if all_ok else 1)
        
    except KeyboardInterrupt:
        print("\n\n[INFO] Ejecución interrumpida por el usuario.")
        sys.exit(130)
    except Exception as e:
        print("\n[ERROR FATAL]", file=sys.stderr)
        print(str(e), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
