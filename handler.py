"""
Dodo Model v1 — RunPod Serverless Worker (4-LoRA Egyptian Music Engine + Demucs + Seed-VC 44.1kHz Human Vocals)
- Cold-starts from RunPod Global Volume (/runpod-volume/ACE-Step-1.5) for checkpoints & 4 Egyptian LoRAs
- Supports all 4 specialized Egyptian LoRAs with clean unload/reload switching:
    1. mahraganat_lora (151-track Mahraganat 2026 + Mizmar + Maqamat)
    2. final_lora      (100% human-verified Egyptian Pop/Vocal pronunciation)
    3. female_lora     (Egyptian Female & Duet)
    4. maqamat_lora    (Classical Arabic Maqamat: Rast / Hijaz / Saba)
- Optional 99% Human Studio Vocal Conversion (Demucs htdemucs -> Seed-VC Singing 44.1kHz F0/RMVPE -> Studio Mix)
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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import runpod
import torch

# Always import ACE-Step Python code from fast local container SSD (/workspace/ACE-Step-1.5)
# and load heavy checkpoints + LoRAs from RunPod Global Volume (/runpod-volume/ACE-Step-1.5)
CODE_ROOT = os.environ.get("ACESTEP_ROOT", "/workspace/ACE-Step-1.5")
SEED_VC_ROOT = os.environ.get("SEED_VC_ROOT", "/workspace/seed-vc")
DATA_ROOT = "/runpod-volume/ACE-Step-1.5" if os.path.exists("/runpod-volume/ACE-Step-1.5/checkpoints") else CODE_ROOT
CKPT = os.path.join(DATA_ROOT, "checkpoints")
LORA_ROOT = os.path.join(DATA_ROOT, "lora_output_egypt")
LORA_BACKUP_URL = os.environ.get("DODO_LORA_BACKUP_URL", "https://audio.mra-tech.shop/_backups/dodo_v1_loras_backup.tar.gz")
STUDIO_VOICE_BASE_URL = os.environ.get("DODO_STUDIO_VOICES_URL", "https://audio.mra-tech.shop/_studio_voices")
STUDIO_VOICE_CACHE = "/tmp/studio_voices"

sys.path.insert(0, CODE_ROOT)

from acestep.handler import AceStepHandler
from acestep.llm_inference import LLMHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music

# Never attempt to overwrite model .py files or re-download unused turbo/1.7B models on 20GB NVMe
AceStepHandler._sync_model_code_if_needed = lambda self, *a, **kw: None
for _mod_name in (
    "acestep.model_downloader",
    "acestep.core.generation.handler.init_service_downloads",
    "acestep.core.generation.handler.init_service_orchestrator",
):
    try:
        import importlib
        _m = importlib.import_module(_mod_name)
        for _fn in ("check_main_model_exists", "check_model_exists"):
            if hasattr(_m, _fn):
                setattr(_m, _fn, lambda *a, **kw: True)
        for _fn in ("ensure_main_model", "ensure_dit_model", "ensure_lm_model"):
            if hasattr(_m, _fn):
                setattr(_m, _fn, lambda *a, **kw: (True, "local NVMe ready"))
    except Exception:
        pass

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
        try:
            dit.unload_lora()
        except Exception:
            pass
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


def _patch_decoder_batch_guard():
    """Guard against ACE-Step 1.5 SFT cover-mode CFG double-batching of context_latents (4 vs 2 / 8 vs 4)."""
    try:
        dec = getattr(getattr(dit, "model", None), "decoder", None)
        if dec is None:
            return
        # Unwrap PEFT wrapper if present so we guard the actual AceStepDiTModel.forward directly
        while hasattr(dec, "base_model") and hasattr(dec.base_model, "model"):
            dec = dec.base_model.model
        if getattr(dec, "_mra_ctx_guard", False):
            return
        orig_fwd = dec.forward

        def _guarded_forward(*args, **kwargs):
            hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
            if hs is not None and hasattr(hs, "shape"):
                b = hs.shape[0]
                for k in (
                    "context_latents",
                    "encoder_hidden_states",
                    "encoder_attention_mask",
                    "attention_mask",
                    "timestep",
                    "timestep_r",
                ):
                    t = kwargs.get(k)
                    if t is not None and hasattr(t, "shape") and t.ndim >= 1 and t.shape[0] != b:
                        if t.shape[0] > b:
                            kwargs[k] = t[:b]
                        else:
                            rep = (b + t.shape[0] - 1) // t.shape[0]
                            kwargs[k] = t.repeat(rep, *([1] * (t.ndim - 1)))[:b]
            return orig_fwd(*args, **kwargs)

        dec.forward = _guarded_forward
        dec._mra_ctx_guard = True
        print("[DODO] Decoder context_latents batch guard active!", flush=True)
    except Exception as e:
        print(f"[DODO] Decoder guard note: {e}", flush=True)


def _patch_acestep_non_cover_bug():
    """
    Fix upstream ACE-Step 1.5 SFT bug in modeling_acestep_v15_base.py where `audio_cover_strength < 1.0`
    repeatedly doubles `encoder_hidden_states_non_cover` on every denoising step >= cover_steps (1->2->4->...->512 -> OOM!).
    """
    search_roots = ["/workspace/hf_cache", CKPT, CODE_ROOT]
    patched_any = 0
    for root in search_roots:
        if not os.path.exists(root):
            continue
        for py_path in glob.glob(os.path.join(root, "**", "modeling_acestep_v15_base.py"), recursive=True):
            try:
                src = Path(py_path).read_text(encoding="utf-8")
                if "mra_non_cover_guard" in src:
                    continue
                # Guard any `if do_cfg_guidance:` / `if do_classifier_free_guidance:` immediately before
                # `encoder_hidden_states_non_cover = torch.cat(` so it only concatenates ONCE!
                new_src, n = re.subn(
                    r"(if\s+(do_cfg_guidance|do_classifier_free_guidance)\s*:)(\s*\n\s*encoder_hidden_states_non_cover\s*=\s*torch\.cat\()",
                    r"if \2 and encoder_hidden_states_non_cover.shape[0] < encoder_hidden_states.shape[0]:  # mra_non_cover_guard\3",
                    src,
                )
                if n > 0:
                    Path(py_path).write_text(new_src, encoding="utf-8")
                    patched_any += 1
                    print(f"[DODO] Patched upstream non-cover CFG doubling bug ({n}x) in {py_path}", flush=True)
            except Exception as e:
                print(f"[DODO] Non-cover patch note for {py_path}: {e}", flush=True)
    return patched_any


def _init_models():
    global dit, llm
    if dit is not None and llm is not None:
        return
    _ensure_loras_downloaded()
    _patch_acestep_non_cover_bug()
    # Load 4B LM FIRST while GPU has full 22+ GB free (avoids FP32->BF16 22.1GB peak OOM on 22GB 4090s!)
    llm = LLMHandler()
    msg2, ok2 = llm.initialize(checkpoint_dir=CKPT, lm_model_path="acestep-5Hz-lm-4B", backend="pt", device="cuda", offload_to_cpu=False)
    if not ok2:
        raise RuntimeError(f"LM 4B init failed: {msg2}")
    torch.cuda.empty_cache()
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=DATA_ROOT, config_path="acestep-v15-sft", device="cuda", offload_to_cpu=False)
    if not ok:
        raise RuntimeError(f"DiT init failed: {msg}")
    torch.cuda.empty_cache()
    _patch_decoder_batch_guard()
    _ensure_lora("final_lora", 0.85)
    _patch_decoder_batch_guard()
    print("=== DODO MODEL V1 SERVERLESS WORKER READY ===", flush=True)


def _resolve_studio_voice(voice_id: str, voice_ref_b64: str, tmpdir: str, voice_ref_url: str = "") -> str:
    """Resolve either user-uploaded custom voice (URL or base64) or a built-in Egyptian Studio Voice."""
    if voice_ref_url or voice_ref_b64:
        p = os.path.join(tmpdir, "custom_voice_ref.wav")
        raw = os.path.join(tmpdir, "custom_voice_raw")
        if voice_ref_url:
            req = urllib.request.Request(voice_ref_url, headers={"User-Agent": "MRA-Dodo-Worker/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(raw, "wb") as f:
                f.write(resp.read())
        else:
            with open(raw, "wb") as f:
                f.write(base64.b64decode(voice_ref_b64))
        # Normalize & trim to 25s max mono/44.1kHz clean WAV for Seed-VC
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", raw, "-t", "25", "-ar", "44100", "-ac", "1", p],
            check=True,
        )
        return p

    if not voice_id or voice_id in ("none", "default", "auto"):
        return ""

    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", voice_id)
    if not safe_id:
        return ""

    # 1. Check built-in container studio_voices & Global Volume first
    os.makedirs(STUDIO_VOICE_CACHE, exist_ok=True)
    cached = os.path.join(STUDIO_VOICE_CACHE, f"{safe_id}.wav")
    if os.path.exists(cached) and os.path.getsize(cached) > 10000:
        return cached

    for base_dir in ("/workspace/studio_voices", "/runpod-volume/studio_voices"):
        for ext in ("wav", "mp3"):
            local_p = os.path.join(base_dir, f"{safe_id}.{ext}")
            if os.path.exists(local_p):
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", local_p, "-t", "25", "-ar", "44100", "-ac", "1", cached],
                    check=True,
                )
                return cached

    # 2. Fallback: fetch from Cloudflare R2 (~50ms)

    for ext in ("wav", "mp3"):
        url = f"{STUDIO_VOICE_BASE_URL}/{safe_id}.{ext}"
        dl_p = os.path.join(STUDIO_VOICE_CACHE, f"{safe_id}_dl.{ext}")
        try:
            urllib.request.urlretrieve(url, dl_p)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", dl_p, "-t", "25", "-ar", "44100", "-ac", "1", cached],
                check=True,
            )
            os.remove(dl_p)
            print(f"[DODO STUDIO VOICE] Cached '{safe_id}' from R2 OK!", flush=True)
            return cached
        except Exception as e:
            print(f"[DODO STUDIO VOICE] Fetch {url} skipped: {e}", flush=True)
    return ""


def _apply_human_voice_conversion(song_wav: str, target_voice_wav: str, tmpdir: str, semi_tone_shift: int = 0) -> str:
    """
    99% Human Studio Vocal Pipeline:
      1. Demucs (htdemucs, 2-stems) separates vocals + instrumental bed (~1.5s on GPU)
      2. Seed-VC Singing 44.1kHz (--f0-condition True, RMVPE pitch) converts vocals to real human voice (~5s)
      3. FFmpeg studio vocal chain + mix back onto instrumental bed
    Returns path to mixed WAV (or original song_wav on fallback).
    """
    try:
        torch.cuda.empty_cache()
        sep_dir = os.path.join(tmpdir, "demucs_out")
        print("[DODO HUMAN VC] Step 1/3: Separating vocals with Demucs (htdemucs)...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "demucs",
                "-n", "htdemucs",
                "--two-stems=vocals",
                "-d", "cuda",
                "-o", sep_dir,
                song_wav,
            ],
            check=True,
        )
        vocals_list = glob.glob(os.path.join(sep_dir, "**", "vocals.wav"), recursive=True)
        inst_list = glob.glob(os.path.join(sep_dir, "**", "no_vocals.wav"), recursive=True)
        if not vocals_list or not inst_list:
            raise RuntimeError("Demucs did not produce vocals.wav / no_vocals.wav")
        vocals_wav, inst_wav = vocals_list[0], inst_list[0]

        vc_out_dir = os.path.join(tmpdir, "seed_vc_out")
        os.makedirs(vc_out_dir, exist_ok=True)
        print(f"[DODO HUMAN VC] Step 2/3: Converting vocals with Seed-VC 44.1kHz (shift={semi_tone_shift})...", flush=True)
        subprocess.run(
            [
                sys.executable, os.path.join(SEED_VC_ROOT, "inference.py"),
                "--source", vocals_wav,
                "--target", target_voice_wav,
                "--output", vc_out_dir,
                "--f0-condition", "True",
                "--diffusion-steps", "30",
                "--inference-cfg-rate", "0.7",
                "--semi-tone-shift", str(semi_tone_shift),
                "--fp16", "True",
            ],
            cwd=SEED_VC_ROOT,
            check=True,
        )
        vc_wavs = sorted(glob.glob(os.path.join(vc_out_dir, "**", "*.wav"), recursive=True))
        if not vc_wavs:
            raise RuntimeError("Seed-VC did not produce an output WAV")
        human_vocals = vc_wavs[0]

        mixed_wav = os.path.join(tmpdir, "human_mixed.wav")
        print("[DODO HUMAN VC] Step 3/3: Mixing 99% human vocals + commercial studio chain onto music bed...", flush=True)
        filter_complex = (
            "[0:a]highpass=f=85,equalizer=f=260:t=q:w=1.3:g=-1.8,"
            "equalizer=f=3400:t=q:w=1.4:g=2.5,equalizer=f=11500:t=q:w=1.1:g=2.2,"
            "acompressor=threshold=-16dB:ratio=2.8:attack=6:release=85:makeup=1.8,"
            "aecho=0.82:0.86:38|64:0.15|0.10,volume=1.08[vox];"
            "[1:a]volume=0.93[inst];"
            "[vox][inst]amix=inputs=2:duration=longest:normalize=0[out]"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", human_vocals,
                "-i", inst_wav,
                "-filter_complex", filter_complex,
                "-map", "[out]",
                "-ar", "48000", "-ac", "2",
                mixed_wav,
            ],
            check=True,
        )
        print("[DODO HUMAN VC] 99% Human Studio Vocal pipeline complete!", flush=True)
        return mixed_wav
    except Exception as e:
        print(f"[DODO HUMAN VC] Fallback to original Dodo vocals due to error: {e}", flush=True)
        traceback.print_exc()
        return song_wav


def _prepare_remix_stems(ref_path: str, tmpdir: str):
    """
    Separate uploaded song via Demucs (4-stems in 1 GPU pass):
      - no_drums.wav (vocals + bass + melody, ZERO old drums -> no double-drums clash)
      - orig_vocals.wav (pure original singer, if vocals are present above -42dB RMS)
    """
    try:
        import numpy as np
        import soundfile as sf
        torch.cuda.empty_cache()
        sep_dir = os.path.join(tmpdir, "remix_demucs")
        print("[DODO DJ REMIX] Separating 4 stems with Demucs (htdemucs)...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "demucs",
                "-n", "htdemucs",
                "-d", "cuda",
                "-o", sep_dir,
                ref_path,
            ],
            check=True,
        )
        voc_l = glob.glob(os.path.join(sep_dir, "**", "vocals.wav"), recursive=True)
        bass_l = glob.glob(os.path.join(sep_dir, "**", "bass.wav"), recursive=True)
        other_l = glob.glob(os.path.join(sep_dir, "**", "other.wav"), recursive=True)
        if not (voc_l and bass_l and other_l):
            return ref_path, ""

        voc_wav, bass_wav, other_wav = voc_l[0], bass_l[0], other_l[0]
        no_drums_wav = os.path.join(tmpdir, "no_drums.wav")
        bass_other_wav = os.path.join(tmpdir, "bass_other.wav")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", voc_wav, "-i", bass_wav, "-i", other_wav,
                "-filter_complex", "[0:a][1:a][2:a]amix=inputs=3:duration=longest:normalize=0[out]",
                "-map", "[out]", "-ar", "44100", "-ac", "2",
                no_drums_wav,
            ],
            check=True,
        )
        # Pure harmonic bed (NO old singer vocals, NO old drums) for remixes with NEW lyrics
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", bass_wav, "-i", other_wav,
                "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=longest:normalize=0[out]",
                "-map", "[out]", "-ar", "44100", "-ac", "2",
                bass_other_wav,
            ],
            check=True,
        )
        # Check if original song actually contains singing vocals (RMS > 0.008 ~ -42dB)
        data, _ = sf.read(voc_wav, dtype="float32")
        rms = float(np.sqrt(np.mean(np.square(data)))) if data.size else 0.0
        has_voc = rms > 0.008
        print(f"[DODO DJ REMIX] Stems ready! vocals_rms={rms:.4f} (has_vocals={has_voc})", flush=True)
        return no_drums_wav, bass_other_wav, (voc_wav if has_voc else "")
    except Exception as e:
        print(f"[DODO DJ REMIX] Stem separation fallback to original audio: {e}", flush=True)
        return ref_path, ref_path, ""


def _mix_dj_remix_vocals(remix_bed_wav: str, orig_vocals_wav: str, tmpdir: str) -> str:
    """Layer original singer's crystal-clear vocals onto the newly generated instrumental remix beat."""
    try:
        mixed_wav = os.path.join(tmpdir, "dj_remix_mixed.wav")
        print("[DODO DJ REMIX] Mixing original vocals onto new remix arrangement with vocal-pocket EQ...", flush=True)
        filter_complex = (
            "[0:a]highpass=f=90,equalizer=f=260:t=q:w=1.3:g=-1.5,"
            "equalizer=f=3400:t=q:w=1.4:g=2.5,equalizer=f=11000:t=q:w=1.1:g=2.0,"
            "acompressor=threshold=-15dB:ratio=2.8:attack=6:release=80:makeup=2.0,"
            "aecho=0.82:0.86:40|66:0.16|0.10,volume=1.12[vox];"
            "[1:a]equalizer=f=3000:t=q:w=1.2:g=-2.0,volume=0.88[inst];"
            "[vox][inst]amix=inputs=2:duration=shortest:normalize=0[out]"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", orig_vocals_wav,
                "-i", remix_bed_wav,
                "-filter_complex", filter_complex,
                "-map", "[out]",
                "-ar", "48000", "-ac", "2",
                mixed_wav,
            ],
            check=True,
        )
        return mixed_wav
    except Exception as e:
        print(f"[DODO DJ REMIX] Mix fallback to remix bed: {e}", flush=True)
        return remix_bed_wav


def _handle_separate_stems(inp: dict) -> dict:
    """Fast 4-stem AI separation (vocals, drums, bass, other) via Demucs without loading ACE-Step models!"""
    audio_url = inp.get("audio_url", "")
    audio_b64 = inp.get("audio_b64", "")
    if not audio_url and not audio_b64:
        return {"error": "audio_url or audio_b64 is required"}

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "input_audio")
        if audio_url:
            req = urllib.request.Request(audio_url, headers={"User-Agent": "MRA-Dodo-Worker/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp, open(src_path, "wb") as f:
                f.write(resp.read())
        else:
            with open(src_path, "wb") as f:
                f.write(base64.b64decode(audio_b64))

        # Probe duration so all 4 MP3 stems stay safely under RunPod's 20MB JSON response limit
        dur_sec = 180.0
        try:
            pr = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", src_path],
                capture_output=True, text=True, timeout=15,
            )
            val = float((pr.stdout or "").strip())
            if val > 0:
                dur_sec = val
        except Exception:
            pass
        stem_br = "128k" if dur_sec > 150 else "160k"

        sep_dir = os.path.join(tmpdir, "demucs_4stems")
        print(f"[DODO STEMS] Separating 4 stems (dur={dur_sec:.1f}s, br={stem_br}) with Demucs htdemucs...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "demucs",
                "-n", "htdemucs",
                "-d", "cuda",
                "-o", sep_dir,
                src_path,
            ],
            check=True,
        )
        stems_out = {}
        for stem_name in ("vocals", "drums", "bass", "other"):
            found = glob.glob(os.path.join(sep_dir, "**", f"{stem_name}.wav"), recursive=True)
            if not found:
                continue
            mp3_p = os.path.join(tmpdir, f"{stem_name}.mp3")
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", found[0], "-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", stem_br, mp3_p],
                check=True,
            )
            stems_out[f"{stem_name}_b64"] = base64.b64encode(Path(mp3_p).read_bytes()).decode("ascii")

        if not stems_out:
            return {"error": "Demucs produced no stems"}
        print(f"[DODO STEMS] Done! Returned {len(stems_out)} stems OK!", flush=True)
        return {"stems": stems_out, "duration": dur_sec}


def handler(event):
    inp = event.get("input", {})
    if inp.get("task") == "separate_stems":
        return _handle_separate_stems(inp)
    _init_models()
    style = inp.get("style", "Egyptian Arabic Pop")
    lyrics = inp.get("lyrics", "")
    vocal_type = inp.get("vocal_type", "male")
    duration_sec = int(inp.get("duration_sec", 150))
    steps = int(inp.get("steps", 50))
    bitrate = inp.get("bitrate", "320k")
    cover_strength = float(inp.get("cover_strength", 0.55))
    ref_b64 = inp.get("ref_audio_b64", "")
    ref_url = inp.get("ref_audio_url", "")
    studio_voice = inp.get("studio_voice", "none")
    voice_ref_b64 = inp.get("voice_ref_b64", "")
    voice_ref_url = inp.get("voice_ref_url", "")
    semi_tone_shift = int(inp.get("semi_tone_shift", 0))
    batch_size = max(1, min(2, int(inp.get("batch_size", 1))))

    has_ref_audio = bool(ref_url or ref_b64)
    # Strip zero-width chars and any "Exclude:" / "Negative:" block BEFORE LoRA routing or sending to ACE-Step!
    # (ACE-Step treats every word in caption as a POSITIVE instruction, so "Exclude: Mahraganat, rap" previously
    # triggered mahraganat_lora AND injected rap/mahraganat into romantic songs!)
    raw_style = re.sub(r"[\u200b-\u200f\ufeff]", "", str(style or "")).strip()
    clean_pos_style = re.split(r"(?i)\b(?:exclude|negative(?:\s+prompt)?|avoid|no\s+style)\s*[:：]|بدون\s*[:：]", raw_style, maxsplit=1)[0].strip(" ,\n\r\t")
    if not clean_pos_style:
        clean_pos_style = "Egyptian Arabic Pop"
    full_style = f"{clean_pos_style}, {vocal_type} vocals" if vocal_type != "instrumental" else f"{clean_pos_style}, instrumental"

    clean_lyrics = re.sub(r"[\u200b-\u200f\ufeff]", "", str(lyrics or "")).strip()
    # Remove [End] tag and non-structural descriptive bracket lines (e.g. [soft oud pluck, subtle riser...])
    # that confuse the DiT vocal aligner in cover/remix mode; keep standard section tags!
    _struct_re = re.compile(
        r"^\[\s*(?:intro|verse|pre-?chorus|chorus|hook|bridge|outro|drop|break|solo|instrumental|mawwal|refrain)\b",
        re.I,
    )
    cleaned_lines = []
    for _ln in clean_lyrics.splitlines():
        _s = _ln.strip()
        if not _s:
            continue
        if re.match(r"^\[\s*end\s*\]$", _s, re.I):
            continue
        if _s.startswith("[") and _s.endswith("]") and not _struct_re.match(_s):
            continue
        cleaned_lines.append(_s)
    clean_lyrics = "\n".join(cleaned_lines).strip()
    ly = "[Instrumental]" if vocal_type == "instrumental" else (clean_lyrics if clean_lyrics else ("" if has_ref_audio else "[Verse]\nDodo Model v1"))
    has_ar = bool(re.search(r"[\u0600-\u06FF]", ly))
    sl = full_style.lower()
    is_eg = has_ar or any(k in sl for k in ("egypt", "shaabi", "trap", "arabic", "mahragan", "maqam", "oriental"))
    is_electronic_club = any(k in sl for k in ("afro-house", "house", "edm", "techno", "synthwave")) and not any(k in sl for k in ("arabic", "oriental", "egypt", "oud", "violin", "maqam"))
    is_duet = "duet" in sl
    is_female = ("female" in sl) and not is_duet
    # Separate street Mizmar/Moled Mahraganat (mahraganat_lora) from clean commercial Pop-Trap/Shaabi (final_lora)
    wants_mahraganat = any(k in sl for k in (
        "mahragan", "mizmar", "chipsy", "moled", "moulid", "morshedy", "kabonga",
        "مهرجان", "مزمار", "مولد", "كابونجا", "مرشدي", "شيبسي", "اورج"
    ))

    # In cover/remix mode, use gentler LoRA scale (0.60) so LoRA enhances Egyptian vocals without fighting reference latents
    _eg_scale = 0.60 if has_ref_audio else 0.85
    if is_electronic_club and not wants_mahraganat:
        # Pure Club / Afro-House / Lo-Fi production without Shaabi LoRA fighting the genre
        _ensure_lora("none", 0.0)
    elif is_eg:
        if is_female:
            _ensure_lora("female_lora", _eg_scale)
            clean_style = re.sub(r"\b(male|man|rapper)\b", "", full_style, flags=re.I)
            clean_style = re.sub(r"\s*,\s*,+", ", ", clean_style).strip(" ,")
            full_style = f"solo female woman singer, clear high-pitched soprano feminine vocals, NO male voice, egyptian_female_shaabi, {clean_style}"
            ly = re.sub(r"\[(Intro|Verse\s*\d*|Pre-Chorus|Chorus|Bridge|Outro)\]", r"[\1 - Female Vocal]", ly, flags=re.I)
        elif is_duet:
            if wants_mahraganat:
                _ensure_lora("mahraganat_lora", 0.55 if has_ref_audio else 0.60)
                clean_style = re.sub(r"egyptian_shaabi_trap\s*,?\s*", "", full_style, flags=re.I)
                full_style = f"egyptian_mahraganat_2026, energetic vocal duet between female woman singer and male mahraganat singer, alternating woman and man vocals, {clean_style}"
            else:
                _ensure_lora("female_lora", _eg_scale)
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
        elif wants_mahraganat:
            _ensure_lora("mahraganat_lora", 0.55 if has_ref_audio else 0.60)
            full_style = re.sub(r"egyptian_shaabi_trap\s*,?\s*", "", full_style, flags=re.I)
            if "egyptian_mahraganat_2026" not in full_style.lower():
                full_style = f"egyptian_mahraganat_2026, {full_style}"
        elif any(k in sl for k in ("maqam", "tarab", "hijaz", "rast", "saba", "bayati", "kurd", "مقام", "طرب", "موال", "رسمي", "كلاسيك")):
            _ensure_lora("maqamat_lora", _eg_scale)
        else:
            # Clean commercial Egyptian Pop, Trap, Shaabi, Oriental Remix -> final_lora for crystal-clear Arabic pronunciation
            _ensure_lora("final_lora", _eg_scale)
    else:
        _ensure_lora("none", 0.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        ref_path = ""
        if ref_url:
            ref_path = os.path.join(tmpdir, "ref.mp3")
            print(f"[DODO REMIX] Downloading reference audio from URL...", flush=True)
            req = urllib.request.Request(ref_url, headers={"User-Agent": "MRA-Dodo-Worker/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp, open(ref_path, "wb") as f:
                f.write(resp.read())
        elif ref_b64:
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
        orig_vocals_wav = ""
        dj_vocal_lock = False
        if ref_path:
            has_new_lyrics = bool(clean_lyrics) and vocal_type != "instrumental"
            gen_fields = getattr(GenerationParams, "__dataclass_fields__", {})
            pkw["guidance_scale"] = 7.0

            # Always strip old drums via Demucs so the brand-new remix beat NEVER clashes with old drums!
            no_drums_wav, _bass_other_wav, orig_vocals_wav = _prepare_remix_stems(ref_path, tmpdir)
            pkw["src_audio"] = no_drums_wav

            if has_new_lyrics:
                # NEW LYRICS REMIX (True ACE-Step Restyle):
                # With the upstream non-cover CFG bug patched, audio_cover_strength ~ 0.35-0.50 lets the first ~40%
                # of denoising steps capture the original melody/vibe, then cleanly switches to the new style & lyrics
                # for the remaining ~60% — ZERO double-audio clash, ZERO distortion!
                eff_cover = round(max(0.25, min(0.50, cover_strength * 0.82)), 2)
                pkw["audio_cover_strength"] = eff_cover
                if "cover_noise_strength" in gen_fields:
                    pkw["cover_noise_strength"] = 0.0
                print(f"[DODO REMIX] Clean restyle remix: no_drums_wav + audio_cover_strength={eff_cover}, cover_noise_strength=0.0, guidance_scale=7.0", flush=True)
            else:
                # DJ VOCAL-LOCK REMIX (no new lyrics) or INSTRUMENTAL REMIX:
                eff_cover = round(max(0.40, min(0.65, cover_strength)), 2)
                pkw["audio_cover_strength"] = eff_cover
                if "cover_noise_strength" in gen_fields:
                    pkw["cover_noise_strength"] = 0.0

                # DJ Vocal-Lock Mode: when user uploads a full song with vocals & leaves lyrics empty (not instrumental),
                # generate a 100% pure instrumental new arrangement locked to the original song, then overlay the
                # crystal-clear original singer's vocals on top!
                if orig_vocals_wav and vocal_type != "instrumental":
                    dj_vocal_lock = True
                    pkw["lyrics"] = "[Instrumental]"
                    pkw["caption"] = f"{full_style}, pure instrumental beat and new arrangement, no vocals, no singing"
                    print(f"[DODO DJ REMIX] DJ Vocal-Lock active (audio_cover_strength={eff_cover}): generating pure instrumental remix bed for original singer!", flush=True)

        out_dir = os.path.join(tmpdir, "out")
        os.makedirs(out_dir, exist_ok=True)
        wavs = []
        # In cover/remix mode (src_audio), ACE-Step SFT with batch_size>1 + CFG can mismatch context_latents (8 vs 4),
        # so run sequential batch_size=1 when ref_path is active (or on any batch tensor mismatch / OOM).
        run_sequential = bool(ref_path) and batch_size > 1
        if not run_sequential:
            try:
                res = generate_music(dit, llm, GenerationParams(**pkw), GenerationConfig(batch_size=batch_size, audio_format="wav"), save_dir=out_dir)
                wavs = sorted(glob.glob(os.path.join(out_dir, "**", "*.wav"), recursive=True))
                if not wavs and batch_size > 1 and "Sizes of tensors must match" in str(res):
                    print("[DODO BATCH] Tensor batch mismatch detected, retrying sequentially with batch_size=1...", flush=True)
                    run_sequential = True
            except (torch.cuda.OutOfMemoryError, RuntimeError) as batch_err:
                print(f"[DODO BATCH] Batch error ({batch_err}), falling back to sequential batch_size=1...", flush=True)
                torch.cuda.empty_cache()
                run_sequential = True

        if run_sequential:
            wavs = []
            for seq_i in range(batch_size):
                seq_dir = os.path.join(out_dir, f"seq_{seq_i}")
                os.makedirs(seq_dir, exist_ok=True)
                res = generate_music(dit, llm, GenerationParams(**pkw), GenerationConfig(batch_size=1, audio_format="wav"), save_dir=seq_dir)
                wavs.extend(sorted(glob.glob(os.path.join(seq_dir, "**", "*.wav"), recursive=True)))

        if not wavs:
            return {"error": f"Generation failed: {res}"}

        target_voice = ""
        if vocal_type != "instrumental" and not is_duet:
            target_voice = _resolve_studio_voice(studio_voice, voice_ref_b64, tmpdir, voice_ref_url)

        # Keep RunPod JSON response strictly under 20MB when returning 2 tracks
        eff_bitrate = bitrate
        if len(wavs) > 1 and bitrate == "320k":
            if duration_sec > 210:
                eff_bitrate = "192k"
            elif duration_sec > 150:
                eff_bitrate = "256k"

        filt = (
            "highpass=f=28,"
            "equalizer=f=60:t=q:w=1.2:g=3.2,"
            "equalizer=f=250:t=q:w=1.4:g=-1.0,"
            "equalizer=f=3400:t=q:w=1.5:g=2.2,"
            "equalizer=f=11000:t=q:w=1.0:g=2.2,"
            "acompressor=threshold=-13dB:ratio=2.8:attack=8:release=110:makeup=2,"
            "loudnorm=I=-10.5:TP=-1.0:LRA=7"
        )
        tracks_b64 = []
        vc_applied_any = False
        for idx, raw_wav in enumerate(wavs[:batch_size]):
            final_wav = raw_wav
            track_tmp = os.path.join(tmpdir, f"trk_{idx}")
            os.makedirs(track_tmp, exist_ok=True)
            if dj_vocal_lock and orig_vocals_wav:
                # Overlay 100% real original singer's vocals onto the brand new instrumental remix beat!
                final_wav = _mix_dj_remix_vocals(final_wav, orig_vocals_wav, track_tmp)
            elif target_voice:
                converted = _apply_human_voice_conversion(final_wav, target_voice, track_tmp, semi_tone_shift)
                if converted != final_wav:
                    vc_applied_any = True
                final_wav = converted

            out_mp3 = os.path.join(tmpdir, f"mastered_{idx}.mp3")
            # Keep long remixes/songs comfortably under RunPod's 20MB JSON response limit
            mp3_br = "192k" if (duration_sec > 140 or has_ref_audio) else eff_bitrate
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", final_wav, "-af", filt, "-ac", "2", "-ar", "48000", "-c:a", "libmp3lame", "-b:a", mp3_br, out_mp3],
                check=True,
            )
            tracks_b64.append(base64.b64encode(Path(out_mp3).read_bytes()).decode("ascii"))

        # Never duplicate tracks_b64[0] in audio_b64 (acestep.ts reads tracks_b64 first; avoids >20MB RunPod limit on 3-4min remixes!)
        return {
            "tracks_b64": tracks_b64,
            "count": len(tracks_b64),
            "content_type": "audio/mpeg",
            "lora_used": current_lora_mode,
            "studio_voice_applied": vc_applied_any,
        }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
