FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    HF_HOME=/workspace/hf_cache \
    TORCH_HOME=/workspace/torch_cache \
    ACESTEP_ROOT=/workspace/ACE-Step-1.5 \
    SEED_VC_ROOT=/workspace/seed-vc

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git curl libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# 1. Install PyTorch 2.7.1 + CUDA 12.8 (supports ALL GPUs: RTX 4090, A40, L40S, RTX 5090 & Blackwell!)
RUN pip install --no-cache-dir \
      "torch==2.7.1" "torchvision==0.22.1" "torchaudio==2.7.1" \
      --index-url https://download.pytorch.org/whl/cu128

# 2. Clone ACE-Step 1.5 + Seed-VC (Singing 44.1kHz) & install exact compatible dependencies
RUN git clone --depth 1 https://github.com/ace-step/ACE-Step-1.5.git /workspace/ACE-Step-1.5 && \
    git clone --depth 1 https://github.com/Plachtaa/seed-vc.git /workspace/seed-vc && \
    pip install --no-cache-dir \
      "transformers==4.57.3" "huggingface-hub<1.0" "diffusers==0.35.2" \
      "lycoris-lora<4.0" peft librosa soundfile scipy pydub runpod requests \
      loguru einops omegaconf safetensors accelerate vector-quantize-pytorch \
      diskcache toml lightning mutagen py3langid hangul-romanize pypinyin \
      demucs munch pyyaml hydra-core

# 3. Pre-download Demucs htdemucs model (~80MB) & verify all imports at build time
RUN python3 -c "from demucs.pretrained import get_model; get_model('htdemucs'); print('=== DEMUCS HTDEMUCS CACHED OK! ===')" && \
    PYTHONPATH=/workspace/ACE-Step-1.5:/workspace/seed-vc python3 -c "from acestep.handler import AceStepHandler; from acestep.llm_inference import LLMHandler; from acestep.inference import generate_music; import modules.commons; print('=== DODO + SEED-VC IMPORT SMOKE TEST OK! ===')"

COPY handler.py /workspace/handler.py
COPY studio_voices /workspace/studio_voices

CMD ["python3", "-u", "/workspace/handler.py"]
