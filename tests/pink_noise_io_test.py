# prueba_profesional_pink.py
# Genera 10 s de RUÍDO ROSA, lo reproduce (forzando salida estéreo) y graba el micrófono en mono.
# Mantiene la lógica de prueba de host APIs, sample rates, dtype y blocksize arrancando realmente el stream de salida.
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
OUTPUT_DIR      = r"C:\Users\jesus.garcia\Documents\prueba_sonido\KPIs\captura_micro"

# Guardar también el ruido rosa (lo emitido) como WAV (opcional: pon None para no guardar)
#PINK_WAV_SAVE_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\utils\ruido_rosa\ruido_rosa.wav"
PINK_WAV_SAVE_PATH = r"C:\Users\jesus.garcia\Documents\prueba_sonido\audio_files\Sonido_prod_v1.wav"

ROUTE_MONO_TO   = "both"   # 'both' | 'left' | 'right'  (cómo rutear el tono/ruido mono a la salida estéreo)
PRE_ROLL_SEC    = 0.20
POST_ROLL_SEC   = 0.50
RECORD_CHANNELS = 1        # grabación en mono
PINK_DURATION_S = 10.0     # duración del ruido rosa a emitir
# ================================================

# ==== SELECCIÓN SEPARADA (NUEVO) ====
# Preferencias independientes de ALTAVOZ (salida) y MICRÓFONO (entrada).
OUT_PREF = ["UMC202HD", "Realtek"]   # altavoz (salida)
IN_PREF  = ["iMM-6C", "UMC202HD"]   # micrófono (entrada)
#["Realtek", "UMC202HD"]

# Prioridad de hosts y parámetros a probar
HOSTAPI_PREF_ORDER = ["Windows WASAPI", "Windows DirectSound", "MME", "Windows WDM-KS"]
SR_TRY     = [48000, 44100]        # evitamos 96k si el micro no lo acepta
DTYPE_TRY  = ["int16", "float32"]  # muchos drivers van mejor con 16-bit
BLOCKS_TRY = [0, 512, 256, 1024]   # 0 = automática

# SR base para generar el ruido rosa (luego se remuestrea si hace falta)
FS_GEN = 48000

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
    if fs_src == fs_dst: return x.astype(np.float32, copy=False)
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
    silence = np.zeros((int(fs*0.05), 2), dtype=np.int16 if dtype=="int16" else np.float32)
    with sd.OutputStream(**kwargs) as stream:
        stream.write(silence)
    return True

# ---------- Generación de ruido rosa ----------
def generate_pink_noise(duration_sec, fs):
    """
    Genera ruido rosa (1/f) mediante conformación espectral en el dominio de la frecuencia.
    - Genera ruido blanco
    - FFT, multiplica por 1/sqrt(f) (evita f=0)
    - IFFT y normaliza a [-1, 1]
    """
    n = int(round(duration_sec * fs))
    # ruido blanco
    x = np.random.randn(n).astype(np.float32)
    # FFT
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0/fs)
    # Evitar división por cero en DC
    pink_mask = np.ones_like(freqs)
    nz = freqs > 0
    pink_mask[nz] = 1.0 / np.sqrt(freqs[nz])  # ~1/sqrt(f) -> PSD ~ 1/f
    Xp = X * pink_mask
    y = np.fft.irfft(Xp, n=n).astype(np.float32)
    # Normalizar
    maxabs = np.max(np.abs(y))
    if maxabs > 0:
        y = y / maxabs
    # Pequeño fade in/out para evitar clics
    fade = min(int(fs*0.01), max(1, n//200))
    w = np.linspace(0, 1, fade, dtype=np.float32)
    y[:fade] *= w
    y[-fade:] *= w[::-1]
    return y

# ---------- Programa ----------
def main():
    list_all()

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    if PINK_WAV_SAVE_PATH:
        Path(PINK_WAV_SAVE_PATH).parent.mkdir(parents=True, exist_ok=True)

    # === Generar el ruido rosa base a FS_GEN ===
    data_mono_gen = generate_pink_noise(PINK_DURATION_S, FS_GEN).astype(np.float32, copy=False)

    # === Selección independiente de salida/entrada ===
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

        # Entrada fija según IN_PREF
        in_idx, in_ha = preselected_in_idx, preselected_in_ha

        for out_idx, out_ha in out_cand_list:
            is_wasapi = ("WASAPI" in out_ha)
            exclusive_opts = [True, False] if is_wasapi else [None]

            # Orden sugerido de dtype
            dtype_order = ["float32", "int16"] if is_wasapi else ["int16", "float32"]

            for fs in SR_TRY:
                # Remuestrear el ruido rosa al fs de prueba y rutear a estéreo
                data_fs = resample_to(data_mono_gen, FS_GEN, fs)
                data_out = route_stereo(data_fs, ROUTE_MONO_TO)

                for exclusive in exclusive_opts:
                    for dt in dtype_order:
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

    # Guardar también el ruido rosa emitido (opcional)
    if PINK_WAV_SAVE_PATH:
        try:
            # Guardar en el fs elegido (para que coincida con la reproducción real)
            emitted_mono = data_out[:,0] if data_out.ndim == 2 else data_out
            sf.write(PINK_WAV_SAVE_PATH, emitted_mono, fs)
            print(f"[OK] Ruido rosa emitido guardado en: {PINK_WAV_SAVE_PATH}")
        except Exception as e:
            print(f"[AVISO] No se pudo guardar el WAV del ruido rosa: {e}")

    log_txt = Path(OUTPUT_DIR) / f"captura_micro_{ts}.txt"
    with open(log_txt, "w", encoding="utf-8") as f:
        f.write(
            "=== Captura de micro ===\n"
            f"Fecha/Hora: {datetime.now().isoformat()}\n"
            f"Origen reproducido: RUÍDO ROSA generado internamente ({PINK_DURATION_S:.3f} s)\n"
            f"Salida: '{dev_out['name']}' | {out_ha} | fs={fs} | ch_out=2 | dtype={dtype} | blocksize={bs or 'auto'} | wasapi_exclusive={exclusive} | ruteo={ROUTE_MONO_TO}\n"
            f"Entrada: '{dev_in['name'] if dev_in else 'predeterminada'}' | {in_ha if dev_in else 'desconocido'} | fs={rec_fs} | ch_in={rec_ch}\n"
            f"Pre-roll: {PRE_ROLL_SEC} s | Post-roll: {POST_ROLL_SEC} s\n"
            f"Duración audio reproducido: {dur_audio_sec:.3f} s | Grabación total: {total_rec_sec:.3f} s\n"
            f"Archivo de salida: {out_wav.name}\n"
            f"WAV del ruido rosa emitido: {PINK_WAV_SAVE_PATH or 'no guardado'}\n"
        )

    print("\n[OK] Reproducción terminada.")
    print(f"[OK] Grabación guardada en: {out_wav}")

if __name__ == "__main__":
    main()
