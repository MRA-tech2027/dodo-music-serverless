FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    HF_HOME=/workspace/hf_cache \
    ACESTEP_ROOT=/workspace/ACE-Step-1.5

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git curl libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# 1. Clone ACE-Step 1.5 & install exact pinned compatible dependencies
RUN git clone --depth 1 https://github.com/ace-step/ACE-Step-1.5.git /workspace/ACE-Step-1.5 && \
    pip install --no-cache-dir \
      "transformers==4.57.3" "huggingface-hub<1.0" "diffusers==0.35.2" \
      peft lycoris-lora librosa soundfile scipy pydub runpod requests \
      loguru einops omegaconf safetensors accelerate vector-quantize-pytorch \
      diskcache toml lightning mutagen py3langid hangul-romanize pypinyin

# 2. Pre-download ACE-Step 1.5 SFT + 4B LM checkpoints into the image (or mount Network Volume at /runpod-volume)
# Note: For ultra-fast cold starts (<20s), keep checkpoints on a RunPod Network Volume (/runpod-volume/ACE-Step-1.5)
COPY handler.py /workspace/handler.py

CMD ["python3", "-u", "/workspace/handler.py"]
