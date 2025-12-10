"""
rec.py

Uso desde consola:
    python rec.py        → ejecuta secuencia 1 y 2
    python rec.py 1      → solo secuencia 1
    python rec.py 2      → solo secuencia 2

Genera en OUT_DIR:
  - REC_1_pantalla_speaker__mic_aux.wav
  - REC_2_cadena_completa.wav
"""

import socket
import json
import time
import sys
from pathlib import Path
from math import gcd

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

# ==============================
# CONFIGURACIÓN
# ==============================

# NÚMERO DE MUESTRAS A TOMAR
NUM_MUESTRAS = 2  # Configura aquí cuántas muestras quieres tomar

# Carpetas específicas para cada secuencia (se crearán automáticamente)
OUT_DIR_SEQ1 = r"C:\Users\jesus.garcia\Documents\prueba_sonido\bloques_tests\Audios_REC\Secuencia_1"
OUT_DIR_SEQ2 = r"C:\Users\jesus.garcia\Documents\prueba_sonido\bloques_tests\Audios_REC\Secuencia_2"

# WAV ideal que emite el PC en secuencia 2
PC_TONE_WAV = r"C:\Users\jesus.garcia\Documents\prueba_sonido\bloques_tests\audio_files\Audios_REC\Sonido_prod_v1.wav"

# WAV que emite la pantalla en secuencia 1 (ruta interna de la pantalla)
#SCREEN_TONE_URI = "file:///mnt/home/zennio/znp_production_test/vecs/Sonido_prod_v1.wav"
SCREEN_TONE_URI = "file:///mnt/home/zennio/znp_production_test/vecs/Sonido_prod_v1_der.wav"


# Nombres base de los WAV de salida (se añadirá numeración automática)
FILE_SEQ1_BASE = "REC_1_pantalla_speaker__mic_aux"
FILE_SEQ2_BASE = "REC_2_cadena_completa"

# Nombres de dispositivos (substrings)
OUTPUT_DEVICE_NAME_SUBSTR = "2-USB Audio Device"  # altavoces auxiliares
INPUT_DEVICE_NAME_SUBSTR  = "iMM-6C"              # micrófono auxiliar
#INPUT_DEVICE_NAME_SUBSTR  = "UMC"              # micrófono auxiliar
#INPUT_DEVICE_NAME_SUBSTR  = None              # micrófono auxiliar


# Red / pantalla
HOSTS = ["192.168.0.101"]
PORT = 50090
LOCAL_PORT = 61556

# Tiempos
SCREEN_PLAY_SEC = 3.0     # duración aproximada del WAV que emite la pantalla
PC_TONE_SEC     = 3.0     # duración que queremos emitir desde el PC
PRE_ROLL_SEC    = 0.20    # antes de emitir
POST_ROLL_SEC   = 0.50    # después de emitir

# Audio del PC
SAMPLE_RATE_PC  = 44100
RECORD_CHANNELS = 1
ROUTE_MONO_TO   = "both"  # cómo rutar el tono mono a estéreo

# Rutas en la pantalla para la grabación intermedia
SCREEN_RECORD_PATH = "/mnt/log/grab.wav"           # path para test-mic
SCREEN_PLAY_URI    = "file:///mnt/log/grab.wav"    # uri para test-speakers

# ==============================
# FUNCIONES AUXILIARES
# ==============================

# Asegura que el directorio exista
def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

# Convierte cualquier array de audio a float32 en el rango [-1, 1] aprox (Es lo que entiende sounddevice)
def to_float32(x):
    x = np.asarray(x)
    if x.dtype == np.float32:
        return x
    if np.issubdtype(x.dtype, np.floating):
        return x.astype(np.float32, copy=False)
    info = np.iinfo(x.dtype)
    return (x.astype(np.float32) / max(-info.min, info.max))

# Remuestrea un array de audio de fs_src a fs_dst (Por si el WAV no está a 44100 Hz)
def resample_to(x, fs_src, fs_dst):
    if fs_src == fs_dst:
        return to_float32(x)
    g = gcd(int(fs_src), int(fs_dst))
    up, down = int(fs_dst // g), int(fs_src // g)
    x = to_float32(x)
    if x.ndim == 1:
        y = resample_poly(x, up, down)
    else:
        y = np.vstack([resample_poly(x[:, ch], up, down) for ch in range(x.shape[1])]).T
    return y.astype(np.float32, copy=False)

# Convierte un array mono a estéreo según route (both/left/right) y permite silenciar un canal para emitir solo por uno
def route_stereo(x, route="both"):
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] == 1:
        left  = x[:, 0]
        right = x[:, 0]
        if route == "left":
            right = np.zeros_like(left)
        elif route == "right":
            left = np.zeros_like(right)
        return np.column_stack([left, right])
    # ya es estéreo
    if route == "left":
        return np.column_stack([x[:, 0], np.zeros_like(x[:, 0])])
    if route == "right":
        return np.column_stack([np.zeros_like(x[:, 1]), x[:, 1]])
    return x

# Busca el índice de dispositivo cuyo nombre contenga name_substr en la lista de todos los dispositivos
# want_output=True → busca dispositivo de salida (altavoces)
# want_output=False → busca dispositivo de entrada (micrófono)
def pick_device_index(name_substr, want_output=True):
    if not name_substr:
        return None
    devs = sd.query_devices()
    for i, d in enumerate(devs):
        if name_substr.lower() in d["name"].lower():
            if want_output and d.get("max_output_channels", 0) > 0:
                return i
            if not want_output and d.get("max_input_channels", 0) > 0:
                return i
    return None

# Envía un comando UDP a la pantalla
def send_udp_command(message_bytes, host, port, local_port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("", local_port))
        s.sendto(message_bytes, (host, port))
        print(f"[UDP] Enviado a {host}:{port}")
    finally:
        s.close()

# Construye el comando para que la pantalla reproduzca un WAV por sus altavoces
def build_cmd_test_speakers(uri, volume=100):
    return {
        "cmd-type": "test-speakers",
        "cmd-ver": 1,
        "cmd-args": {
            "uri": uri,
            "volume": volume
            # 'duration' la pantalla la ignora para recortar el WAV, así que no es crítica
        }
    }

# Construye el comando para que la pantalla grabe desde su micrófono a un archivo
def build_cmd_test_mic(uri_path, level=100, duration_ms=4000):
    return {
        "cmd-type": "test-mic",
        "cmd-ver": 1,
        "cmd-args": {
            "uri": uri_path,
            "level": level,
            "duration": duration_ms
        }
    }

# Emisión de un array de audio por el dispositivo de salida (altavoces auxiliares)
def play_array_on_output(audio_stereo, fs, out_idx=None):
    audio = audio_stereo.astype(np.float32, copy=False)
    with sd.OutputStream(device=out_idx, samplerate=fs, channels=2, dtype="float32") as stream:
        stream.write(audio)

# ==============================
# SECUENCIA 1
# ==============================

def run_sequence_1(filepath_out: str):
    """
    Secuencia 1:
      - Pantalla emite SCREEN_TONE_URI por sus altavoces.
      - Mic AUX (iMM-6C) lo captura.
      - Se guarda en filepath_out.
    """
    print("\n=== SECUENCIA 1: Pantalla (3 s aprox) → Mic AUX (iMM-6C) ===")

    in_idx = pick_device_index(INPUT_DEVICE_NAME_SUBSTR, want_output=False)
    print(f"[SEQ1] Dispositivo entrada (mic AUX): {INPUT_DEVICE_NAME_SUBSTR} -> idx {in_idx}")

    total_sec = PRE_ROLL_SEC + SCREEN_PLAY_SEC + POST_ROLL_SEC

    # Abrimos stream de entrada
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE_PC,
        channels=RECORD_CHANNELS,
        dtype="float32",
        device=in_idx,
    )
    stream.start()
    buffer = []
    block = int(0.05 * SAMPLE_RATE_PC)  # bloques de 50 ms

    # Orden a la pantalla para reproducir su WAV interno
    cmd = build_cmd_test_speakers(SCREEN_TONE_URI, volume=100)
    msg = json.dumps(cmd).encode("utf-8")
    for host in HOSTS:
        send_udp_command(msg, host, PORT, LOCAL_PORT)

    # Capturamos mientras dura la ventana
    start_time = time.time()
    while time.time() - start_time < total_sec:
        data, _ = stream.read(block)
        buffer.append(data)

    stream.stop()
    stream.close()

    audio = np.concatenate(buffer, axis=0)
    sf.write(filepath_out, audio, SAMPLE_RATE_PC)
    print(f"[SEQ1] Guardado: {filepath_out}")

# ==============================
# SECUENCIA 2
# ==============================

def run_sequence_2(filepath_out: str):
    """
    Secuencia 2:
      - PC emite PC_TONE_WAV (3 s) por altavoces auxiliares (2-USB Audio Device).
      - Pantalla graba eso con su mic en /mnt/log/grab.wav (test-mic).
      - Pantalla reproduce /mnt/log/grab.wav por sus altavoces (test-speakers).
      - Mic AUX (iMM-6C) captura esa reproducción.
      - Se guarda en filepath_out.
    """
    print("\n=== SECUENCIA 2: Aux speakers (PC) → Mic pantalla → Altavoces pantalla → Mic AUX ===")

    out_idx = pick_device_index(OUTPUT_DEVICE_NAME_SUBSTR, want_output=True)
    in_idx  = pick_device_index(INPUT_DEVICE_NAME_SUBSTR,  want_output=False)
    print(f"[SEQ2] Dispositivo salida (altavoces AUX): {OUTPUT_DEVICE_NAME_SUBSTR} -> idx {out_idx}")
    print(f"[SEQ2] Dispositivo entrada (mic AUX): {INPUT_DEVICE_NAME_SUBSTR} -> idx {in_idx}")

    # 1) Preparar el tono ideal del PC, ajustado a 3 s y a SAMPLE_RATE_PC
    if not Path(PC_TONE_WAV).exists():
        raise FileNotFoundError(f"No existe el WAV ideal: {PC_TONE_WAV}")

    data, fs_wav = sf.read(PC_TONE_WAV, dtype="float32", always_2d=False)
    data = to_float32(data)
    if fs_wav != SAMPLE_RATE_PC:
        data = resample_to(data, fs_wav, SAMPLE_RATE_PC)
        fs_out = SAMPLE_RATE_PC
    else:
        fs_out = fs_wav

    n_target = int(round(PC_TONE_SEC * fs_out))
    if data.shape[0] >= n_target:
        data = data[:n_target]
    else:
        data = np.pad(data, (0, n_target - data.shape[0]))
    audio_out = route_stereo(data, ROUTE_MONO_TO)

    # 2) Pantalla comienza a grabar su micrófono a /mnt/log/grab.wav
    mic_window_sec = PRE_ROLL_SEC + PC_TONE_SEC + POST_ROLL_SEC
    mic_duration_sec = mic_window_sec + 0.5     # un poco de margen
    mic_duration_ms  = int(round(mic_duration_sec * 1000))

    cmd_mic = build_cmd_test_mic(SCREEN_RECORD_PATH, level=100, duration_ms=mic_duration_ms)
    msg_mic = json.dumps(cmd_mic).encode("utf-8")
    for host in HOSTS:
        send_udp_command(msg_mic, host, PORT, LOCAL_PORT)

    # 3) Espera pre-roll y emite por altavoces auxiliares
    sd.sleep(int(PRE_ROLL_SEC * 1000))
    play_array_on_output(audio_out, fs_out, out_idx=out_idx)
    sd.sleep(int(POST_ROLL_SEC * 1000))

    # 4) Esperar a que la pantalla termine de grabar y escriba /mnt/log/grab.wav
    restante = max(0.0, mic_duration_sec - (PRE_ROLL_SEC + PC_TONE_SEC + POST_ROLL_SEC))
    sd.sleep(int((restante + 0.3) * 1000))  # margen extra

    # 5) Abrimos el mic AUX para capturar la reproducción desde la pantalla
    total_sec_local = PRE_ROLL_SEC + SCREEN_PLAY_SEC + POST_ROLL_SEC
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE_PC,
        channels=RECORD_CHANNELS,
        dtype="float32",
        device=in_idx,
    )
    stream.start()
    buffer = []
    block = int(0.05 * SAMPLE_RATE_PC)

    # 6) Orden a la pantalla para que reproduzca /mnt/log/grab.wav por sus altavoces
    cmd_play = build_cmd_test_speakers(SCREEN_PLAY_URI, volume=100)
    msg_play = json.dumps(cmd_play).encode("utf-8")
    for host in HOSTS:
        send_udp_command(msg_play, host, PORT, LOCAL_PORT)

    # 7) Capturar durante la ventana de reproducción (~3 s)
    start_time = time.time()
    while time.time() - start_time < total_sec_local:
        data2, _ = stream.read(block)
        buffer.append(data2)

    stream.stop()
    stream.close()

    audio2 = np.concatenate(buffer, axis=0)
    sf.write(filepath_out, audio2, SAMPLE_RATE_PC)
    print(f"[SEQ2] Guardado: {filepath_out}")

# ==============================
# MAIN
# ==============================

if __name__ == "__main__":
    # Asegurar que las carpetas existan
    ensure_dir(OUT_DIR_SEQ1)
    ensure_dir(OUT_DIR_SEQ2)

    arg = sys.argv[1] if len(sys.argv) > 1 else None

    print("=== BLOQUES TEST AUDIO ===")
    print(f"NUM_MUESTRAS   : {NUM_MUESTRAS}")
    print(f"OUT_DIR_SEQ1   : {OUT_DIR_SEQ1}")
    print(f"OUT_DIR_SEQ2   : {OUT_DIR_SEQ2}")
    print(f"PC_TONE_WAV    : {PC_TONE_WAV}")
    print(f"Mic AUX (in)   : {INPUT_DEVICE_NAME_SUBSTR or 'predeterminado'}")
    print(f"Altavoces AUX  : {OUTPUT_DEVICE_NAME_SUBSTR or 'predeterminado'}")

    # Determinar qué secuencias ejecutar
    if arg == "1":
        secuencias = [1]
    elif arg == "2":
        secuencias = [2]
    else:
        secuencias = [1, 2]

    # Tomar las muestras
    for muestra_num in range(1, NUM_MUESTRAS + 1):
        print(f"\n{'='*60}")
        print(f"TOMANDO MUESTRA {muestra_num} DE {NUM_MUESTRAS}")
        print(f"{'='*60}")
        
        for seq in secuencias:
            if seq == 1:
                filename = f"{FILE_SEQ1_BASE}_{muestra_num}.wav"
                path_seq1 = str(Path(OUT_DIR_SEQ1) / filename)
                run_sequence_1(path_seq1)
                # Esperar a que el archivo se haya guardado completamente
                time.sleep(0.5)
                
            elif seq == 2:
                filename = f"{FILE_SEQ2_BASE}_{muestra_num}.wav"
                path_seq2 = str(Path(OUT_DIR_SEQ2) / filename)
                run_sequence_2(path_seq2)
                # Esperar a que el archivo se haya guardado completamente
                time.sleep(0.5)

    print("\n" + "="*60)
    print(f"[FIN] {NUM_MUESTRAS} MUESTRAS COMPLETADAS")
    print("="*60)
    if 1 in secuencias:
        print(f"Secuencia 1 guardada en: {OUT_DIR_SEQ1}")
    if 2 in secuencias:
        print(f"Secuencia 2 guardada en: {OUT_DIR_SEQ2}")

