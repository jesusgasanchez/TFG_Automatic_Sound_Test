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

import json
import sys
import threading
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np

# Imports de módulos propios
sys.path.insert(0, str(Path(__file__).parent / "app" / "src"))
from app.src.capture import AudioCapture
from app.src.filter import BandpassFilter
from app.src.tone_analyzer import ToneAnalyzer
from app.src.noise_analyzer_test import NoiseAnalyzer


class AudioAnalysisPipeline:
    """Pipeline completo de análisis de audio."""
    
    def __init__(self, panel_type: str = "base"):
        """
        Inicializa el pipeline cargando configuraciones.
        
        Args:
            panel_type: Tipo de panel (z50, z70v2, z100, base). Por defecto 'base'.
        """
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
        
        print(f"\n{'='*70}")
        print(f"SISTEMA DE ANÁLISIS DE AUDIO - FLUJO AUTOMATIZADO")
        print(f"{'='*70}")
        print(f"Perfil activo: {self.perfil_activo.upper()}")
        print(f"Frecuencia de muestreo: {self.fs} Hz")
        print(f"{'='*70}\n")
    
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
        print(f"\n{'='*70}")
        print(f"PROCESANDO {seq_type}")
        print(f"{'='*70}")
        
        # Obtener configuración del perfil
        profile_config = self._get_profile_config(seq_type)
        
        # 1. FILTRADO
        print(f"\n[{seq_type}] Paso 1: Filtrado de señal")
        bandpass = BandpassFilter(self.config_filtrado, self.fs)
        passed, rejected, filter_info = bandpass.apply_filter(audio_data)
        print(f"[{seq_type}] Filtrado completado")
        print(f"  RMS original: {filter_info['rms_original']:.6f}")
        print(f"  RMS filtrada: {filter_info['rms_passed']:.6f}")
        print(f"  RMS residuo:  {filter_info['rms_rejected']:.6f}")
        
        # 2. ANÁLISIS DE TONOS
        print(f"\n[{seq_type}] Paso 2: Análisis de tonos")
        tone_analyzer = ToneAnalyzer(profile_config, self.fs)
        tone_results = tone_analyzer.analyze(passed)
        tone_analyzer.print_results(tone_results)
        
        # 3. ANÁLISIS DE RUIDO
        print(f"\n[{seq_type}] Paso 3: Análisis de ruido y distorsión")
        noise_analyzer = NoiseAnalyzer(profile_config, self.fs)
        noise_results = noise_analyzer.analyze(passed, rejected)
        noise_analyzer.print_results(noise_results)
        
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
            print("\n[THREAD SEQ1] Iniciando capturas (2 variantes)...")
            audio_captures = capture.run_all_sequence_1()
            
            print("\n[THREAD SEQ1] Capturas completadas, iniciando procesamientos...")
            
            seq1_results = {}
            
            # Procesar señal derecha
            print("\n[THREAD SEQ1] Procesando señal DERECHA...")
            audio_der, fs = audio_captures['der']
            seq1_results['der'] = self.process_sequence("SEQ1", audio_der)
            
            # Procesar señal izquierda
            print("\n[THREAD SEQ1] Procesando señal IZQUIERDA...")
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
            print("\n[THREAD SEQ2] Iniciando captura...")
            audio_seq2, fs = capture.run_sequence_2()
            
            print("[THREAD SEQ2] Captura completada, iniciando procesamiento...")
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
        
        # Diccionario compartido para resultados
        results = {}
        
        # Crear threads para SEQ1 y SEQ2
        thread_seq1 = threading.Thread(target=self.run_seq1, args=(capture, results))
        thread_seq2 = threading.Thread(target=self.run_seq2, args=(capture, results))
        
        # Iniciar capturas (se ejecutan secuencialmente pero el procesamiento puede solaparse)
        print("\n" + "="*70)
        print("INICIANDO CAPTURAS Y PROCESAMIENTO")
        print("="*70)
        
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
        print("="*70 + "\n")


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
        print(f"\n[ERROR FATAL] {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
