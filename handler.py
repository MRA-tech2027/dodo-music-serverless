"""
Dodo Model v1 — RunPod Serverless Worker (4-LoRA Egyptian Music Engine)
- Cold-starts from RunPod Network Volume (/runpod-volume) or auto-downloads LoRAs from R2
- Supports all 4 specialized Egyptian LoRAs:
    1. mahraganat_lora (151-track Mahraganat 2026 + Mizmar + Maqamat)
    2. final_lora      (100% human-verified Egyptian Pop/Vocal pronunciation)
    3. female_lora     (Egyptian Female & Duet)
    4. maqamat_lora    (Classical Arabic Maqamat: Rast / Hijaz / Saba)
- Applies Golden Studio Mastering EQ (-11 LUFS, 320k/128k MP3) and returns base64 MP3
- Zero idle cost when no users are generating!
"""
import base64
import glob
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import traceback
import urllib.request
from pathlib import Path

# RunPod Global Volume (/runpod-volume) is object-backed and forbids chmod/utime/copystat
sys.dont_write_bytecode = True
shutil.copy2 = shutil.copyfile
shutil.copystat = lambda *a, **kw: None

import runpod

# Always import ACE-Step Python code from fast local container SSD (/workspace/ACE-Step-1.5)
# and load heavy checkpoints + LoRAs from RunPod Global Volume (/runpod-volume/ACE-Step-1.5)
CODE_ROOT = os.environ.get("ACESTEP_ROOT", "/workspace/ACE-Step-1.5")
DATA_ROOT = "/runpod-volume/ACE-Step-1.5" if os.path.exists("/runpod-volume/ACE-Step-1.5/checkpoints") else CODE_ROOT
CKPT = os.path.join(DATA_ROOT, "checkpoints")
LORA_ROOT = os.path.join(DATA_ROOT, "lora_output_egypt")
LORA_BACKUP_URL = os.environ.get("DODO_LORA_BACKUP_URL", "https://audio.mra-tech.shop/_backups/dodo_v1_loras_backup.tar.gz")

sys.path.insert(0, CODE_ROOT)

from acestep.handler import AceStepHandler
from acestep.llm_inference import LLMHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music

# Never attempt to overwrite model .py files inside the read-heavy Global Volume
AceStepHandler._sync_model_code_if_needed = lambda self, *a, **kw: None

dit = None
llm = None
current_lora_mode = None


def _ensure_loras_downloaded():
    if os.path.exists(os.path.join(LORA_ROOT, "final_lora")) and os.path.exists(os.path.join(LORA_ROOT, "mahraganat_lora")):
        return
    os.makedirs(LORA_ROOT, exist_ok=True)
    tmp_tar = "/tmp/dodo_loras.tar.gz"
    print(f"[DODO SERVERLESS] Downloading LoRA pack from {LORA_BACKUP_URL}...", flush=True)
    urllib.request.urlretrieve(LORA_BACKUP_URL, tmp_tar)
    with tarfile.open(tmp_tar, "r:gz") as tf:
        tf.extractall(LORA_ROOT)
    os.remove(tmp_tar)
    print("[DODO SERVERLESS] 4 LoRAs extracted OK!", flush=True)


def _adapter(name: str) -> str:
    p = os.path.join(LORA_ROOT, name)
    return os.path.join(p, "adapter") if os.path.exists(os.path.join(p, "adapter")) else p


def _ensure_lora(mode: str, scale: float):
    global current_lora_mode
    if mode != current_lora_mode:
        if mode == "none":
            dit.set_use_lora(False)
        else:
            d = _adapter(mode)
            if os.path.exists(d):
                dit.load_lora(d)
                dit.set_use_lora(True)
        current_lora_mode = mode
    if mode != "none":
        dit.set_lora_scale(scale)


def _init_models():
    global dit, llm
    if dit is not None and llm is not None:
        return
    _ensure_loras_downloaded()
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=DATA_ROOT, config_path="acestep-v15-sft", device="cuda", offload_to_cpu=False)
    if not ok:
        raise RuntimeError(f"DiT init failed: {msg}")
    llm = LLMHandler()
    msg2, ok2 = llm.initialize(checkpoint_dir=CKPT, lm_model_path="acestep-5Hz-lm-4B", backend="pt", device="cuda", offload_to_cpu=False)
    if not ok2:
        raise RuntimeError(f"LM 4B init failed: {msg2}")
    _ensure_lora("final_lora", 0.85)
    print("=== DODO MODEL V1 SERVERLESS WORKER READY ===", flush=True)


def handler(event):
    _init_models()
    inp = event.get("input", {})
    style = inp.get("style", "Egyptian Arabic Pop")
    lyrics = inp.get("lyrics", "")
    vocal_type = inp.get("vocal_type", "male")
    duration_sec = int(inp.get("duration_sec", 150))
    steps = int(inp.get("steps", 50))
    bitrate = inp.get("bitrate", "320k")
    cover_strength = float(inp.get("cover_strength", 0.55))
    ref_b64 = inp.get("ref_audio_b64", "")

    full_style = f"{style}, {vocal_type} vocals" if vocal_type != "instrumental" else f"{style}, instrumental"
    ly = "[Instrumental]" if vocal_type == "instrumental" else (lyrics or "[Verse]\nDodo Model v1")
    has_ar = bool(re.search(r"[\u0600-\u06FF]", ly))
    sl = full_style.lower()
    is_eg = has_ar or any(k in sl for k in ("egypt", "shaabi", "trap", "arabic", "mahragan", "maqam"))
    is_duet = "duet" in sl
    is_female = ("female" in sl) and not is_duet
    wants_shaabi = any(k in sl for k in ("shaabi", "mahragan", "mizmar", "trap", "chipsy", "moled", "808", "مهرجان", "شعبي", "كابونجا", "مرشدي", "مزمار"))

    if is_eg:
        if is_female:
            _ensure_lora("female_lora", 0.85)
            clean_style = re.sub(r"\b(male|man|rapper)\b", "", full_style, flags=re.I)
            clean_style = re.sub(r"\s*,\s*,+", ", ", clean_style).strip(" ,")
            full_style = f"solo female woman singer, clear high-pitched soprano feminine vocals, NO male voice, egyptian_female_shaabi, {clean_style}"
            ly = re.sub(r"\[(Intro|Verse\s*\d*|Pre-Chorus|Chorus|Bridge|Outro)\]", r"[\1 - Female Vocal]", ly, flags=re.I)
        elif is_duet:
            if wants_shaabi:
                _ensure_lora("mahraganat_lora", 0.60)
                clean_style = re.sub(r"egyptian_shaabi_trap\s*,?\s*", "", full_style, flags=re.I)
                full_style = f"egyptian_mahraganat_2026, energetic vocal duet between female woman singer and male mahraganat singer, alternating woman and man vocals, {clean_style}"
            else:
                _ensure_lora("female_lora", 0.85)
                full_style = f"vocal duet between female soprano woman singer and male singer, alternating woman and man vocals, egyptian_female_shaabi, {full_style}"
            sec_idx = [0]
            def _tag_duet(m):
                sec = m.group(1)
                if "chorus" in sec.lower():
                    return f"[{sec} - Female and Male Duet]"
                role = "Female Vocal" if sec_idx[0] % 2 == 0 else "Male Vocal"
                sec_idx[0] += 1
                return f"[{sec} - {role}]"
            ly = re.sub(r"\[(Intro|Verse\s*\d*|Pre-Chorus|Chorus|Bridge|Outro)\]", _tag_duet, ly, flags=re.I)
        elif wants_shaabi:
            _ensure_lora("mahraganat_lora", 0.65)
            full_style = re.sub(r"egyptian_shaabi_trap\s*,?\s*", "", full_style, flags=re.I)
            if "egyptian_mahraganat_2026" not in full_style.lower():
                full_style = f"egyptian_mahraganat_2026, {full_style}"
        elif any(k in sl for k in ("maqam", "tarab", "oud", "hijaz", "rast", "saba", "bayati", "kurd", "مقام", "طرب", "عود", "موال", "رسمي", "كلاسيك")):
            _ensure_lora("maqamat_lora", 0.85)
        else:
            _ensure_lora("final_lora", 0.85)
    else:
        _ensure_lora("none", 0.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        ref_path = ""
        if ref_b64:
            ref_path = os.path.join(tmpdir, "ref.mp3")
            with open(ref_path, "wb") as f:
                f.write(base64.b64decode(ref_b64))

        lang = "ar" if has_ar else "en"
        pkw = dict(
            task_type="cover" if ref_path else "text2music",
            caption=full_style,
            lyrics=ly,
            vocal_language=lang,
            cot_vocal_language=lang,
            duration=float(duration_sec),
            inference_steps=steps,
            guidance_scale=8.0,
            thinking=not bool(ref_path),
            use_cot_language=False,
        )
        if ref_path:
            pkw["src_audio"] = ref_path
            pkw["audio_cover_strength"] = max(0.3, min(0.95, cover_strength))

        out_dir = os.path.join(tmpdir, "out")
        os.makedirs(out_dir, exist_ok=True)
        res = generate_music(dit, llm, GenerationParams(**pkw), GenerationConfig(batch_size=1, audio_format="wav"), save_dir=out_dir)
        wavs = sorted(glob.glob(os.path.join(out_dir, "**", "*.wav"), recursive=True))
        if not wavs:
            return {"error": f"Generation failed: {res}"}

        out_mp3 = os.path.join(tmpdir, "mastered.mp3")
        filt = "highpass=f=30,equalizer=f=65:t=q:w=1.2:g=3.5,equalizer=f=3200:t=q:w=1.5:g=2.0,equalizer=f=10000:t=q:w=1.0:g=2.0,acompressor=threshold=-14dB:ratio=3:attack=10:release=120:makeup=2,loudnorm=I=-11:TP=-1.0:LRA=7"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", wavs[0], "-af", filt, "-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", bitrate, out_mp3],
            check=True,
        )
        audio_b64 = base64.b64encode(Path(out_mp3).read_bytes()).decode("ascii")
        return {"audio_b64": audio_b64, "content_type": "audio/mpeg", "lora_used": current_lora_mode}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
