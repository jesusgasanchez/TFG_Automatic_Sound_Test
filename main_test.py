"""
main_test.py - Flujo de análisis de audio con archivos .wav existentes

Ejecuta el mismo flujo que main.py pero usando archivos .wav existentes
en lugar de capturarlos. Omite la fase de captura y ejecuta directamente:
1. Carga de archivos .wav
2. Filtrado de señales
3. Análisis de tonos
4. Análisis de ruido y distorsión

Uso:
    python main_test.py [panel_type]
    
    panel_type: z50, z70v2, z100 (opcional, por defecto usa 'base')
    
Ejemplos:
    python main_test.py          # Usa perfil 'base'
    python main_test.py z50      # Usa perfil 'z50'
    python main_test.py z70v2    # Usa perfil 'z70v2'
    python main_test.py z100     # Usa perfil 'z100'
"""

import json
import sys
from pathlib import Path
from typing import Dict, Any
import numpy as np
import soundfile as sf

# Agregar ruta de módulos
sys.path.insert(0, str(Path(__file__).parent / "app" / "src"))
from app.src.filter import BandpassFilter
from app.src.tone_analyzer import ToneAnalyzer
from app.src.noise_analyzer import NoiseAnalyzer


class AudioAnalysisTestPipeline:
    """Pipeline de análisis de audio usando archivos .wav existentes."""
    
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
        self.config_filtrado = self._load_json("config_filtrado.json")
        self.config_perfiles = self._load_json("config_perfiles.json")
        
        # Frecuencia de muestreo
        self.fs = self.config_general["frecuencia_muestreo"]
        
        # Perfil activo según panel_type
        self.perfil_activo = panel_type
        
        print(f"\n{'='*70}")
        print(f"SISTEMA DE ANÁLISIS DE AUDIO - MODO TEST (ARCHIVOS EXISTENTES)")
        print(f"{'='*70}")
        print(f"Perfil activo: {self.perfil_activo.upper()}")
        print(f"Frecuencia de muestreo: {self.fs} Hz")
        print(f"{'='*70}\n")
    
    def _load_json(self, filename: str) -> Dict[str, Any]:
        """Carga archivo JSON en diccionario de Python."""
        filepath = self.base_dir / filename
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _get_profile_config(self, seq_type: str) -> Dict[str, Any]:
        """
        Obtiene configuración del perfil según tipo de secuencia.
        
        Args:
            seq_type: "SEQ1" o "SEQ2"
            
        Returns:
            Dict con configuración del perfil
        """
        profile_key = f"{self.perfil_activo}_{seq_type.lower()}"
        if profile_key not in self.config_perfiles:
            raise ValueError(f"Perfil {profile_key} no encontrado en config_perfiles.json")
        return self.config_perfiles[profile_key]
    
    def load_wav_file(self, filepath: str) -> np.ndarray:
        """
        Carga un archivo .wav y lo convierte a mono si es necesario.
        
        Args:
            filepath: Ruta al archivo .wav
            
        Returns:
            np.ndarray con los datos de audio
        """
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Archivo no encontrado: {filepath}")
        
        # Leer archivo
        data, fs_file = sf.read(filepath, dtype='float64')
        
        # Verificar frecuencia de muestreo
        if fs_file != self.fs:
            print(f"  [ADVERTENCIA] Frecuencia de muestreo del archivo ({fs_file} Hz) "
                  f"difiere de la configurada ({self.fs} Hz)")
            # Opcionalmente podrías hacer resampling aquí
        
        # Convertir a mono si es estéreo
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        
        print(f"  Archivo cargado: {Path(filepath).name}")
        print(f"  Duración: {len(data)/fs_file:.2f} s")
        print(f"  Frecuencia de muestreo: {fs_file} Hz")
        
        return data
    
    def process_sequence(self, seq_type: str, audio_data: np.ndarray, signal_name: str = "") -> Dict[str, Any]:
        """
        Procesa una secuencia completa: filtrado -> analisis tono -> analisis ruido.
        
        Args:
            seq_type: "SEQ1" o "SEQ2"
            audio_data: Datos de audio cargados
            signal_name: Nombre descriptivo de la señal (opcional)
        
        Returns:
            Dict con todos los resultados
        """
        header = f"{seq_type} - {signal_name}" if signal_name else seq_type
        print(f"\n{'='*70}")
        print(f"PROCESANDO {header}")
        print(f"{'='*70}")
        
        # Obtener configuración del perfil
        profile_config = self._get_profile_config(seq_type)
        
        # 1. FILTRADO
        print(f"\n[{header}] Paso 1: Filtrado de señal")
        bandpass = BandpassFilter(self.config_filtrado, self.fs)
        passed, rejected, filter_info = bandpass.apply_filter(audio_data)
        print(f"[{header}] Filtrado completado")
        print(f"  RMS original: {filter_info['rms_original']:.6f}")
        print(f"  RMS filtrada: {filter_info['rms_passed']:.6f}")
        print(f"  RMS residuo:  {filter_info['rms_rejected']:.6f}")
        
        # 2. ANÁLISIS DE TONOS
        print(f"\n[{header}] Paso 2: Análisis de tonos")
        tone_analyzer = ToneAnalyzer(profile_config, self.fs)
        tone_results = tone_analyzer.analyze(passed)
        tone_analyzer.print_results(tone_results)
        
        # 3. ANÁLISIS DE RUIDO
        print(f"\n[{header}] Paso 3: Análisis de ruido y distorsión")
        noise_analyzer = NoiseAnalyzer(profile_config, self.fs)
        noise_results = noise_analyzer.analyze(passed, rejected)
        noise_analyzer.print_results(noise_results)
        
        # Resultado consolidado
        overall_ok = tone_results["overall_ok"] and noise_results["ok"]["OVERALL"]
        
        return {
            "seq_type": seq_type,
            "signal_name": signal_name,
            "filter_info": filter_info,
            "tone_analysis": tone_results,
            "noise_analysis": noise_results,
            "overall_ok": overall_ok
        }
    
    def run(self, tone_wav_seq1_der: str, tone_wav_seq1_izq: str, tone_wav_seq2: str):
        """
        Ejecuta el flujo completo con archivos .wav existentes.
        
        Args:
            tone_wav_seq1_der: Ruta al archivo .wav de SEQ1 señal derecha
            tone_wav_seq1_izq: Ruta al archivo .wav de SEQ1 señal izquierda
            tone_wav_seq2: Ruta al archivo .wav de SEQ2
        """
        results = {}
        
        print("\n" + "="*70)
        print("CARGANDO ARCHIVOS DE AUDIO")
        print("="*70)
        
        # Cargar archivos
        try:
            print("\n[SEQ1 DERECHA] Cargando archivo...")
            audio_der = self.load_wav_file(tone_wav_seq1_der)
            
            print("\n[SEQ1 IZQUIERDA] Cargando archivo...")
            audio_izq = self.load_wav_file(tone_wav_seq1_izq)
            
            print("\n[SEQ2] Cargando archivo...")
            audio_seq2 = self.load_wav_file(tone_wav_seq2)
            
        except Exception as e:
            print(f"\n[ERROR] Error al cargar archivos: {str(e)}")
            results["load_error"] = str(e)
            return results
        
        # Procesar SEQ1
        try:
            print("\n" + "="*70)
            print("PROCESANDO SEQ1 (TEST ALTAVOCES)")
            print("="*70)
            
            # Procesar señal derecha
            result_der = self.process_sequence("SEQ1", audio_der, "DERECHA")
            
            # Procesar señal izquierda
            result_izq = self.process_sequence("SEQ1", audio_izq, "IZQUIERDA")
            
            # Verificar si todas pasaron
            all_ok = result_der['overall_ok'] and result_izq['overall_ok']
            
            results["SEQ1"] = {
                "der": result_der,
                "izq": result_izq,
                "overall_ok": all_ok
            }
            results["SEQ1_error"] = None
            
        except Exception as e:
            print(f"\n[ERROR SEQ1] {str(e)}")
            results["SEQ1"] = None
            results["SEQ1_error"] = str(e)
        
        # Procesar SEQ2
        try:
            print("\n" + "="*70)
            print("PROCESANDO SEQ2 (TEST MICROFONO)")
            print("="*70)
            
            result_seq2 = self.process_sequence("SEQ2", audio_seq2, "MICROFONO")
            
            results["SEQ2"] = result_seq2
            results["SEQ2_error"] = None
            
        except Exception as e:
            print(f"\n[ERROR SEQ2] {str(e)}")
            results["SEQ2"] = None
            results["SEQ2_error"] = str(e)
        
        # Resumen final
        self._print_summary(results)
        
        return results
    
    def _print_summary(self, results: Dict[str, Any]):
        """Imprime resumen final de resultados."""
        print("\n" + "="*70)
        print("RESUMEN FINAL")
        print("="*70)
        
        # Errores de carga
        if results.get("load_error"):
            print(f"\nERROR DE CARGA: {results['load_error']}")
            return
        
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
            not results.get("SEQ1_error") and not results.get("SEQ2_error") and
            not results.get("load_error")
        )
        
        print("\n" + "="*70)
        if all_ok:
            print("RESULTADO GLOBAL: TODAS LAS PRUEBAS PASARON")
        else:
            print("RESULTADO GLOBAL: ALGUNAS PRUEBAS FALLARON")
        print("="*70 + "\n")


def main():
    """Función principal."""
    
    # ========================================================================
    # CONFIGURACIÓN DE RUTAS DE ARCHIVOS .WAV
    # ========================================================================
    # Modifica estas rutas para apuntar a tus archivos de audio
    
    # SEQ1 - Señal derecha (altavoz derecho)
    TONE_WAV_SEQ1_DER = r"C:\Users\jesus.garcia\Desktop\Gen_2_altavoces\out2\Z50_ALTAVOCES_OK\Altavoz_der_4.wav"
    
    # SEQ1 - Señal izquierda (altavoz izquierdo)
    TONE_WAV_SEQ1_IZQ = r"C:\Users\jesus.garcia\Desktop\Gen_2_altavoces\out2\Z50_ALTAVOCES_OK\Altaviz_izq_4.wav"
    
    # SEQ2 - Micrófono
    TONE_WAV_SEQ2 = r"C:\Users\jesus.garcia\Desktop\Gen_2_altavoces\out2\Z50_MIC_OK_1\MIC_3.wav"
    
    # ========================================================================
    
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
            print(f"\nUso: python main_test.py [panel_type]")
            print(f"Ejemplos:")
            print(f"  python main_test.py          # Usa perfil 'base'")
            print(f"  python main_test.py z50      # Usa perfil 'z50'")
            print(f"  python main_test.py z70v2    # Usa perfil 'z70v2'")
            print(f"  python main_test.py z100     # Usa perfil 'z100'")
            sys.exit(1)
        
        # Ejecutar pipeline con el panel_type especificado
        pipeline = AudioAnalysisTestPipeline(panel_type=panel_type)
        results = pipeline.run(
            tone_wav_seq1_der=TONE_WAV_SEQ1_DER,
            tone_wav_seq1_izq=TONE_WAV_SEQ1_IZQ,
            tone_wav_seq2=TONE_WAV_SEQ2
        )
        
        # Código de salida según resultados
        all_ok = (
            results.get("SEQ1") and results["SEQ1"]["overall_ok"] and
            results.get("SEQ2") and results["SEQ2"]["overall_ok"] and
            not results.get("SEQ1_error") and not results.get("SEQ2_error") and
            not results.get("load_error")
        )
        
        sys.exit(0 if all_ok else 1)


    #Esto se cambió en el main.py    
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
