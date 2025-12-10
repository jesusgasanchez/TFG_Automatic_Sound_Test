# prueba_profesional.py
# Reproduce un WAV por UMC202HD (forzando salida estéreo) y graba el micrófono UMC en mono.
# Prueba host APIs, sample rates, dtype y blocksize arrancando realmente el stream de salida.
# Requisitos: pip install sounddevice soundfile numpy scipy

import sounddevice as sd
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
from datetime import datetime
from pathlib import Path
import sys
from math import gcd

# ========= CONFIG (EDITA SOLO SI CAMBIAN) =========
INPUT_WAV_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\audio_files\Sonido_prod_v1.wav"
OUTPUT_DIR     = r"C:\Users\jesus.garcia\Documents\prueba_sonido\KPIs\captura_microf"

ROUTE_MONO_TO  = "both"   # 'both' | 'left' | 'right'  (cómo rutear el tono mono a la salida estéreo)
PRE_ROLL_SEC   = 0.20
POST_ROLL_SEC  = 0.50
RECORD_CHANNELS = 1       # grabación en mono
# ================================================

# ==== SELECCIÓN SEPARADA (NUEVO) ====
# Preferencias independientes de ALTAVOZ (salida) y MICRÓFONO (entrada).
# Puedes reordenar o añadir substrings (se hace matching por 'in' en el nombre del dispositivo).
OUT_PREF = ["UMC202HD", "Realtek"]   # altavoz (salida)
IN_PREF  = ["iMM-6C", "Realtek"]   # micrófono (entrada)
# Si quieres forzar una combinación concreta primero: pon ese orden en las dos listas.
# Ej: OUT_PREF=["UMC202HD","Realtek"], IN_PREF=["UMC202HD","Realtek"] intenta primero UMC→UMC, luego UMC→Realtek, etc.

# Prioridad de hosts y parámetros a probar
HOSTAPI_PREF_ORDER = ["Windows WASAPI", "Windows DirectSound", "MME", "Windows WDM-KS"]
SR_TRY     = [48000, 44100]        # evitamos 96k porque tu micro no lo acepta
DTYPE_TRY  = ["int16", "float32"]  # muchos drivers van mejor con 16-bit
BLOCKS_TRY = [0, 512, 256, 1024]   # 0 = automática

# ---------- Utilidades ----------
def list_all():
    hostapis = sd.query_hostapis()
    devs = sd.query_devices()
    print("\n=== Host APIs detectadas ===")
    for i, ha in enumerate(hostapis):
        print(f"[{i}] {ha['name']}")
    print("=== Dispositivos ===")
    for i, d in enumerate(devs):
        ha = hostapis[d['hostapi']]['name']
        caps = []
        if d.get("max_input_channels", 0) > 0: caps.append(f"in:{d['max_input_channels']}")
        if d.get("max_output_channels", 0) > 0: caps.append(f"out:{d['max_output_channels']}")
        sr = d.get("default_samplerate", None)
        print(f"[{i:02d}] {d['name']} ({', '.join(caps)}) SR def: {int(sr) if sr else 'N/D'} | {ha}")
    print("=========================================\n")

def to_float32(x):
    x = np.asarray(x)
    if x.dtype == np.float32: return x
    if np.issubdtype(x.dtype, np.floating): return x.astype(np.float32, copy=False)
    info = np.iinfo(x.dtype)
    return (x.astype(np.float32) / max(-info.min, info.max))

def resample_to(x, fs_src, fs_dst):
    if fs_src == fs_dst: return x
    g = gcd(int(fs_src), int(fs_dst))
    up, down = int(fs_dst // g), int(fs_src // g)
    if x.ndim == 1:
        y = resample_poly(x, up, down)
    else:
        y = np.vstack([resample_poly(x[:, ch], up, down) for ch in range(x.shape[1])]).T
    return y.astype(np.float32, copy=False)

def route_stereo(x, route="both"):
    x = np.asarray(x)
    if x.ndim == 1: x = x[:, None]
    if x.shape[1] == 1:
        if route == "left":  return np.column_stack([x[:,0], np.zeros_like(x[:,0])])
        if route == "right": return np.column_stack([np.zeros_like(x[:,0]), x[:,0]])
        return np.repeat(x, 2, axis=1)  # both
    # ya es estéreo
    if route == "left":  return np.column_stack([x[:,0], np.zeros_like(x[:,0])])
    if route == "right": return np.column_stack([np.zeros_like(x[:,1]), x[:,1]])
    return x

def get_candidates(name_substr):
    """Devuelve [(idx, hostapi_name)] que contienen name_substr en salida y entrada, ordenados por prioridad de host API."""
    devs = sd.query_devices()
    hostapis = sd.query_hostapis()
    outs, ins = [], []
    for i, d in enumerate(devs):
        ha = hostapis[d['hostapi']]['name']
        if name_substr.lower() in d['name'].lower():
            if d.get("max_output_channels",0) > 0: outs.append((i, ha))
            if d.get("max_input_channels",0)  > 0: ins.append((i, ha))
    def prio(ha):
        return HOSTAPI_PREF_ORDER.index(ha) if ha in HOSTAPI_PREF_ORDER else 999
    outs.sort(key=lambda t: prio(t[1]))
    ins.sort(key=lambda t: prio(t[1]))
    return ins, outs

def try_open_and_start_output(out_idx, fs, dtype, blocksize, wasapi_exclusive=None):
    """Intenta abrir y ARRANCAR el stream de salida. Devuelve True si empieza bien."""
    kwargs = dict(device=out_idx, samplerate=fs, channels=2, dtype=dtype)
    if wasapi_exclusive is not None:
        kwargs["extra_settings"] = sd.WasapiSettings(exclusive=wasapi_exclusive)  # solo si WASAPI
    if blocksize:
        kwargs["blocksize"] = blocksize
    # abrir y arrancar con un pequeño silencio para validar
    silence = np.zeros((int(fs*0.05), 2), dtype=np.int16 if dtype=="int16" else np.float32)
    with sd.OutputStream(**kwargs) as stream:
        stream.write(silence)
    return True

# ---------- Programa ----------
def main():
    list_all()

    in_path = Path(INPUT_WAV_PATH)
    if not in_path.exists():
        print(f"[ERROR] No encuentro el WAV: {in_path}")
        sys.exit(1)
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Cargar WAV
    data, fs_wav = sf.read(in_path, dtype="float32", always_2d=False)
    data = to_float32(data)

    # === Selección independiente de salida/entrada ===
    # Elegimos MÁS TARDE la mejor entrada según IN_PREF (si no hay, predeterminada).
    # Para la salida, iteramos por OUT_PREF y por sus candidatos ordenados por host API.
    chosen = None
    last_err = None

    # Precalcular la mejor ENTRADA candidata según IN_PREF (primera que exista)
    def best_input_from_prefs():
        for name_substr in IN_PREF:
            ins, _ = get_candidates(name_substr)
            if ins:
                return ins[0]  # (in_idx, in_ha)
        return (None, None)  # default del sistema
    preselected_in_idx, preselected_in_ha = best_input_from_prefs()

    # Probar SALIDA según OUT_PREF y cada combinación de parámetros
    for out_name in OUT_PREF:
        _, out_cand_list = get_candidates(out_name)
        if not out_cand_list:
            continue

        # Entrada fija según IN_PREF (puedes mover esto dentro si quieres que cambie con cada out_name)
        in_idx, in_ha = preselected_in_idx, preselected_in_ha

        for out_idx, out_ha in out_cand_list:
            is_wasapi = ("WASAPI" in out_ha)
            exclusive_opts = [True, False] if is_wasapi else [None]

            # >>> ORDEN INTELIGENTE DE DTYPE SEGÚN HOST API <<<
            dtype_order = ["float32", "int16"] if is_wasapi else ["int16", "float32"]

            for fs in SR_TRY:
                data_fs = resample_to(data, fs_wav, fs)
                data_out = route_stereo(data_fs, ROUTE_MONO_TO)
                for exclusive in exclusive_opts:
                    for dt in dtype_order:          # (pequeño ajuste: usar el orden calculado)
                        for bs in BLOCKS_TRY:
                            try:
                                if try_open_and_start_output(out_idx, fs, dt, bs, wasapi_exclusive=exclusive):
                                    chosen = dict(out_idx=out_idx, out_ha=out_ha, fs=fs, dtype=dt,
                                                  blocksize=bs, exclusive=exclusive, data=data_out,
                                                  in_idx=in_idx, in_ha=in_ha)
                                    raise StopIteration
                            except StopIteration:
                                pass
                            except Exception as e:
                                last_err = e
                                continue
        if chosen:
            break

    if not chosen:
        print("\n[ERROR] No pude abrir/arrancar NINGUNA salida con las combinaciones probadas.")
        if last_err:
            print(last_err)
        print("\nPrueba en Windows → Sonido → Propiedades de la salida preferida:")
        print("  - Formato predeterminado: 2 canales, 16-bit, 48000 Hz (o 44100).")
        print("  - Desmarca temporalmente 'Permitir control exclusivo'.")
        print("Cierra apps que usen audio (Teams/Zoom/DAW/Discord) y reintenta.")
        sys.exit(3)

    # === Config elegida ===
    out_idx = chosen["out_idx"]; out_ha = chosen["out_ha"]
    fs = chosen["fs"]; dtype = chosen["dtype"]; bs = chosen["blocksize"]; exclusive = chosen["exclusive"]
    data_out = chosen["data"]
    in_idx = chosen["in_idx"]; in_ha = chosen["in_ha"]

    dev_out = sd.query_devices(out_idx)
    dev_in  = sd.query_devices(in_idx) if in_idx is not None else None

    print(f"[INFO] SALIDA elegida: '{dev_out['name']}' | {out_ha} | fs={fs} | ch_out=2 | dtype={dtype} | blocksize={bs or 'auto'} | wasapi_exclusive={exclusive}")
    if dev_in:
        print(f"[INFO] ENTRADA elegida: '{dev_in['name']}' | {in_ha}")
    else:
        print("[AVISO] No se encontró entrada para las preferencias; usaré la predeterminada del sistema.")

    # === Preparar grabación ===
    dur_audio_sec = data_out.shape[0] / float(fs)
    total_rec_sec = PRE_ROLL_SEC + dur_audio_sec + POST_ROLL_SEC
    rec_fs = fs
    rec_ch = RECORD_CHANNELS

    # Intentar abrir la entrada con el mismo fs; si falla, reintentar con su SR por defecto
    try:
        recording = sd.rec(frames=int(round(total_rec_sec * rec_fs)),
                           samplerate=rec_fs, channels=rec_ch, dtype="float32", device=in_idx)
    except Exception as e:
        print(f"[AVISO] La ENTRADA no aceptó fs={rec_fs}. Reintentando con su SR por defecto… ({e})")
        if dev_in is None:
            in_idx_use = None
        else:
            in_idx_use = in_idx
        fs_in_def = int(sd.query_devices(in_idx_use).get("default_samplerate", rec_fs) or rec_fs)
        rec_fs = fs_in_def
        recording = sd.rec(frames=int(round(total_rec_sec * rec_fs)),
                           samplerate=rec_fs, channels=rec_ch, dtype="float32", device=in_idx_use)

    # === Ejecutar ===
    sd.sleep(int(PRE_ROLL_SEC * 1000))

    # Abrimos un OutputStream con EXACTAMENTE los parámetros elegidos y escribimos el audio
    out_kwargs = dict(device=out_idx, samplerate=fs, channels=2, dtype=dtype)
    if "WASAPI" in out_ha and exclusive is not None:
        out_kwargs["extra_settings"] = sd.WasapiSettings(exclusive=exclusive)
    if bs:
        out_kwargs["blocksize"] = bs

    # Asegurar tipo de datos a escribir en concordancia con dtype
    if dtype == "int16":
        data_to_write = np.clip(data_out * 32767.0, -32768.0, 32767.0).astype(np.int16, copy=False)
    else:
        data_to_write = data_out.astype(np.float32, copy=False)

    with sd.OutputStream(**out_kwargs) as stream:
        stream.write(data_to_write)

    sd.sleep(int(POST_ROLL_SEC * 1000) + 10)
    sd.stop()

    # Si rec_fs != fs, remuestrear la grabación para guardar homogéneo
    if rec_fs != fs:
        recording = resample_to(recording.squeeze(), rec_fs, fs)[:, None]
        rec_fs = fs

    # Guardar archivos
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_wav = Path(OUTPUT_DIR) / f"captura_micro_{ts}.wav"
    sf.write(out_wav, recording, rec_fs)

    log_txt = Path(OUTPUT_DIR) / f"captura_micro_{ts}.txt"
    with open(log_txt, "w", encoding="utf-8") as f:
        f.write(
            "=== Captura de micro ===\n"
            f"Fecha/Hora: {datetime.now().isoformat()}\n"
            f"Origen reproducido: {Path(INPUT_WAV_PATH)}\n"
            f"Salida: '{dev_out['name']}' | {out_ha} | fs={fs} | ch_out=2 | dtype={dtype} | blocksize={bs or 'auto'} | wasapi_exclusive={exclusive} | ruteo={ROUTE_MONO_TO}\n"
            f"Entrada: '{dev_in['name'] if dev_in else 'predeterminada'}' | {in_ha if dev_in else 'desconocido'} | fs={rec_fs} | ch_in={rec_ch}\n"
            f"Pre-roll: {PRE_ROLL_SEC} s | Post-roll: {POST_ROLL_SEC} s\n"
            f"Duración audio reproducido: {dur_audio_sec:.3f} s | Grabación total: {total_rec_sec:.3f} s\n"
            f"Archivo de salida: {out_wav.name}\n"
        )

    print("\n[OK] Reproducción terminada.")
    print(f"[OK] Grabación guardada en: {out_wav}")

if __name__ == "__main__":
    main()
