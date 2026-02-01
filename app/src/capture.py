"""
Módulo de captura de audio (basado en rec.py)

Emisión y captura de sonido desde dispositivos externos.
Devuelve datos en memoria (numpy arrays) en lugar de guardar WAVs.
"""

import socket
import json
import time
from pathlib import Path
from math import gcd
from typing import Tuple, Dict, Any

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

import subprocess
import platform

class AudioCapture:
    """Maneja la captura y emisión de audio para SEQ1 y SEQ2."""
    
    def __init__(self, config: Dict[str, Any], fs: int):
        """
        Inicializa el módulo de captura.
        
        Args:
            config: Configuración de captura desde JSON
            fs: Frecuencia de muestreo
        """
        self.config = config
        self.fs = fs
        
        # Parámetros de configuración
        self.out_dir = config["directorios"]["out_dir"]
        self.pc_tone_wav = config["directorios"]["pc_tone_wav"]
        
        self.screen_tone_uri_der = config["pantalla"]["screen_tone_uri_der"]
        self.screen_tone_uri_izq = config["pantalla"]["screen_tone_uri_izq"]
        self.screen_record_path = config["pantalla"]["screen_record_path"]
        self.screen_play_uri = config["pantalla"]["screen_play_uri"]
        self.hosts = config["pantalla"]["hosts"]
        self.port = config["pantalla"]["port"]
        self.local_port = config["pantalla"]["local_port"]
        
        self.output_device_name = config["dispositivos"]["output_device_name_substr"]
        self.input_device_name = config["dispositivos"]["input_device_name_substr"]
        
        self.screen_play_sec = config["tiempos"]["screen_play_sec"]
        self.pc_tone_sec = config["tiempos"]["pc_tone_sec"]
        self.pre_roll_sec = config["tiempos"]["pre_roll_sec"]
        self.post_roll_sec = config["tiempos"]["post_roll_sec"]
        
        self.record_channels = config["audio"]["record_channels"]
        self.route_mono_to = config["audio"]["route_mono_to"]
        
        # Caché de dispositivos - precalcular índices una sola vez
        self._devices_cache = sd.query_devices()
        self._input_device_idx = None
        self._output_device_idx = None
        
        # Precalcular índices si los nombres están configurados
        if self.input_device_name:
            self._input_device_idx = self._find_device_index(self.input_device_name, want_output=False)
        if self.output_device_name:
            self._output_device_idx = self._find_device_index(self.output_device_name, want_output=True)
    
    @staticmethod
    def to_float32(x: np.ndarray) -> np.ndarray:
        """Convierte array de audio a float32 en rango [-1, 1]."""
        x = np.asarray(x)
        if x.dtype == np.float32:
            return x
        if np.issubdtype(x.dtype, np.floating):
            return x.astype(np.float32, copy=False)
        info = np.iinfo(x.dtype)
        return (x.astype(np.float32) / max(-info.min, info.max))
    
    def resample_to(self, x: np.ndarray, fs_src: int, fs_dst: int) -> np.ndarray:
        """Remuestrea audio de fs_src a fs_dst. Si ya es de 44100 Hz, no hace nada."""
        if fs_src == fs_dst:
            return self.to_float32(x)
        g = gcd(int(fs_src), int(fs_dst))
        up, down = int(fs_dst // g), int(fs_src // g)
        x = self.to_float32(x)
        if x.ndim == 1:
            y = resample_poly(x, up, down)
        else:
            y = np.vstack([resample_poly(x[:, ch], up, down) for ch in range(x.shape[1])]).T
        return y.astype(np.float32, copy=False)
    
    def route_stereo(self, x: np.ndarray, route: str = "both") -> np.ndarray:
        """Convierte mono a estéreo según routing."""
        x = np.asarray(x)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[1] == 1:
            left = x[:, 0]
            right = x[:, 0]
            if route == "left":
                right = np.zeros_like(left)
            elif route == "right":
                left = np.zeros_like(right)
            return np.column_stack([left, right])
        
        if route == "left":
            return np.column_stack([x[:, 0], np.zeros_like(x[:, 0])])
        if route == "right":
            return np.column_stack([np.zeros_like(x[:, 1]), x[:, 1]])
        return x
    
    def _find_device_index(self, name_substr: str, want_output: bool = True) -> int:
        """
        Busca índice de dispositivo por nombre usando caché.
        
        Args:
            name_substr: Subcadena a buscar en el nombre del dispositivo
            want_output: True para dispositivo de salida, False para entrada
        
        Returns:
            int: Índice del dispositivo encontrado
        
        Raises:
            RuntimeError: Si no se encuentra el dispositivo esperado
        """
        if not name_substr:
            device_type = "salida" if want_output else "entrada"
            raise RuntimeError(
                f"[ERROR] No se especifico nombre de dispositivo de {device_type}. "
                f"Verifique la configuracion."
            )
        
        devs = self._devices_cache
        device_type = "salida" if want_output else "entrada"
        
        for i, d in enumerate(devs):
            if name_substr.lower() in d["name"].lower():
                if want_output and d.get("max_output_channels", 0) > 0:
                    return i
                if not want_output and d.get("max_input_channels", 0) > 0:
                    return i
        
        # Si llegamos aquí, no se encontró el dispositivo
        available_devices = []
        for i, d in enumerate(devs):
            if want_output and d.get("max_output_channels", 0) > 0:
                available_devices.append(f"  [{i}] {d['name']} ({d['max_output_channels']} canales)")
            elif not want_output and d.get("max_input_channels", 0) > 0:
                available_devices.append(f"  [{i}] {d['name']} ({d['max_input_channels']} canales)")
        
        error_msg = (
            f"\n[ERROR] Dispositivo de {device_type} esperado no encontrado.\n"
            f"  Buscando: '{name_substr}'\n\n"
            f"Dispositivos de {device_type} disponibles:\n" +
            "\n".join(available_devices) if available_devices else f"  No hay dispositivos de {device_type} disponibles"
        )
        
        raise RuntimeError(error_msg)
    
    def pick_device_index(self, name_substr: str, want_output: bool = True) -> int:
        """
        Retorna índice de dispositivo precalculado o lo busca.
        
        Args:
            name_substr: Subcadena a buscar en el nombre del dispositivo
            want_output: True para dispositivo de salida, False para entrada
        
        Returns:
            int: Índice del dispositivo encontrado
        """
        # Usar caché si coincide con los dispositivos configurados
        if not want_output and name_substr == self.input_device_name and self._input_device_idx is not None:
            return self._input_device_idx
        if want_output and name_substr == self.output_device_name and self._output_device_idx is not None:
            return self._output_device_idx
        
        # Buscar si no está en caché
        return self._find_device_index(name_substr, want_output)
    
    def send_udp_command(self, message_bytes: bytes, host: str):
        """Envía comando UDP a la pantalla."""
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind(("", self.local_port))
            s.sendto(message_bytes, (host, self.port))
            print(f"[UDP] Comando enviado a {host}:{self.port}")
        finally:
            s.close()

    
    def wait_hosts_reachable(self, intervalo_s: float = 1.0, timeout_ping_s: float = 1.0):
        """
        Bloquea la ejecución hasta que TODOS los hosts configurados
        respondan a ping (ICMP echo).
        """
        if getattr(self, "_hosts_ready", False):
            return

        system = platform.system().lower()

        print("[NET] Esperando que los hosts estén accesibles por red...")

        for host in self.hosts:
            print(f"[NET] Esperando respuesta de {host} ...")

            while True:
                if system == "windows":
                    cmd = ["ping", "-n", "1", "-w", str(int(timeout_ping_s * 1000)), host]
                else:
                    cmd = ["ping", "-c", "1", "-W", str(int(timeout_ping_s)), host]
                result = subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )

                if result.returncode == 0:
                    print(f"[NET] Host {host} accesible")
                    break

                time.sleep(intervalo_s)

        self._hosts_ready = True



    def build_cmd_test_speakers(self, uri: str, volume: int = 100) -> Dict[str, Any]:
        """Construye comando para reproducir en altavoces de pantalla."""
        return {
            "cmd-type": "test-speakers",
            "cmd-ver": 1,
            "cmd-args": {
                "uri": uri,
                "volume": volume
            }
        }
    
    def build_cmd_test_mic(self, uri_path: str, level: int = 100, duration_ms: int = 4000) -> Dict[str, Any]:
        """Construye comando para grabar desde micrófono de pantalla."""
        return {
            "cmd-type": "test-mic",
            "cmd-ver": 1,
            "cmd-args": {
                "uri": uri_path,
                "level": level,
                "duration": duration_ms
            }
        }
    
    def play_array_on_output(self, audio_stereo: np.ndarray, fs: int, out_idx: int):
        """Emite audio por dispositivo de salida."""
        audio = audio_stereo.astype(np.float32, copy=False)
        with sd.OutputStream(device=out_idx, samplerate=fs, channels=2, dtype="float32") as stream:
            stream.write(audio)
    

    def run_sequence_1(self, tone_uri: str) -> Tuple[np.ndarray, int]:
        """
        Secuencia 1: Pantalla emite por sus altavoces -> Mic AUX captura.
        
        Args:
            tone_uri: URI del tono a reproducir
        
        Returns:
            Tuple[np.ndarray, int]: (audio_data, sample_rate)
        """
        print(f"\n=== SECUENCIA 1: Pantalla -> Mic AUX - {tone_uri} ===")
        
        in_idx = self.pick_device_index(self.input_device_name, want_output=False)
        print(f"[SEQ1] Dispositivo entrada: {self.input_device_name} -> idx {in_idx}")
        
        total_sec = self.pre_roll_sec + self.screen_play_sec + self.post_roll_sec
        
        # Abrir stream de entrada
        stream = sd.InputStream(
            samplerate=self.fs,
            channels=self.record_channels,
            dtype="float32",
            device=in_idx,
        )
        stream.start()
        buffer = []
        block = int(0.05 * self.fs)

        # Orden a la pantalla para reproducir
        cmd = self.build_cmd_test_speakers(tone_uri, volume=100)
        msg = json.dumps(cmd).encode("utf-8")
        for host in self.hosts:
            self.send_udp_command(msg, host)
            
        
        # Capturar
        start_time = time.time()
        while time.time() - start_time < total_sec:
            data, _ = stream.read(block)
            buffer.append(data)
        
        stream.stop()
        stream.close()
        
        audio = np.concatenate(buffer, axis=0)
        print(f"[SEQ1] Captura completada: {audio.shape[0]} samples")
        
        return audio, self.fs
    
    def run_all_sequence_1(self) -> Dict[str, Tuple[np.ndarray, int]]:
        """
        Ejecuta las 2 variantes de la secuencia 1 (derecha e izquierda).
        
        Returns:
            Dict con claves 'der', 'izq', cada una con (audio_data, sample_rate)
        """
        results = {}

        # Captura 1: Senal derecha
        print("\n[1/2] Capturando senial ALTAVOZ DERECHO...")
        results['der'] = self.run_sequence_1(self.screen_tone_uri_der)
        
        time.sleep(1.0)

        # Captura 2: Senal izquierda
        print("\n[2/2] Capturando senial ALTAVOZ IZQUIERDO...")
        results['izq'] = self.run_sequence_1(self.screen_tone_uri_izq)
        
        return results
    
    def run_sequence_2(self) -> Tuple[np.ndarray, int]:
        """
        Secuencia 2: PC emite -> Mic pantalla -> Altavoces pantalla -> Mic AUX.
        
        Returns:
            Tuple[np.ndarray, int]: (audio_data, sample_rate)
        """
        print("\nCapturando senial MICROFONO...")
        print("\n=== SECUENCIA 2: PC -> Pantalla -> Mic AUX ===")
        
        out_idx = self.pick_device_index(self.output_device_name, want_output=True)
        in_idx = self.pick_device_index(self.input_device_name, want_output=False)
        print(f"[SEQ2] Dispositivo salida: {self.output_device_name} -> idx {out_idx}")
        print(f"[SEQ2] Dispositivo entrada: {self.input_device_name} -> idx {in_idx}")
        
        # 1) Preparar tono del PC
        if not Path(self.pc_tone_wav).exists():
            raise FileNotFoundError(f"No existe: {self.pc_tone_wav}")
        
        data, fs_wav = sf.read(self.pc_tone_wav, dtype="float32", always_2d=False)
        data = self.to_float32(data)
        if fs_wav != self.fs:
            data = self.resample_to(data, fs_wav, self.fs)
            fs_out = self.fs
        else:
            fs_out = fs_wav
        
        n_target = int(round(self.pc_tone_sec * fs_out))
        if data.shape[0] >= n_target:
            data = data[:n_target]
        else:
            data = np.pad(data, (0, n_target - data.shape[0]))
        audio_out = self.route_stereo(data, self.route_mono_to)
        
        # 2) Pantalla graba su micrófono
        mic_window_sec = self.pre_roll_sec + self.pc_tone_sec + self.post_roll_sec
        mic_duration_sec = mic_window_sec + 0.5
        mic_duration_ms = int(round(mic_duration_sec * 1000))
        
        cmd_mic = self.build_cmd_test_mic(self.screen_record_path, level=100, duration_ms=mic_duration_ms)
        msg_mic = json.dumps(cmd_mic).encode("utf-8")
        for host in self.hosts:
            self.send_udp_command(msg_mic, host)
        
        # 3) Esperar pre-roll y emitir
        sd.sleep(int(self.pre_roll_sec * 1000))
        self.play_array_on_output(audio_out, fs_out, out_idx=out_idx)
        sd.sleep(int(self.post_roll_sec * 1000))
        
        # 4) Esperar a que pantalla termine de grabar
        restante = max(0.0, mic_duration_sec - (self.pre_roll_sec + self.pc_tone_sec + self.post_roll_sec))
        sd.sleep(int((restante + 0.3) * 1000))
        
        # 5) Abrir mic AUX para capturar reproducción de pantalla
        total_sec_local = self.pre_roll_sec + self.screen_play_sec + self.post_roll_sec
        stream = sd.InputStream(
            samplerate=self.fs,
            channels=self.record_channels,
            dtype="float32",
            device=in_idx,
        )
        stream.start()
        buffer = []
        block = int(0.05 * self.fs)
        
        # 6) Orden a pantalla para reproducir
        cmd_play = self.build_cmd_test_speakers(self.screen_play_uri, volume=100)
        msg_play = json.dumps(cmd_play).encode("utf-8")
        for host in self.hosts:
            self.send_udp_command(msg_play, host)
        
        # 7) Capturar
        start_time = time.time()
        while time.time() - start_time < total_sec_local:
            data2, _ = stream.read(block)
            buffer.append(data2)
        
        stream.stop()
        stream.close()
        
        audio2 = np.concatenate(buffer, axis=0)
        print(f"[SEQ2] Captura completada: {audio2.shape[0]} samples")
        
        return audio2, self.fs