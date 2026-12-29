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

# 1. Install matching PyTorch + TorchAudio + TorchVision (CUDA 12.4)
RUN pip install --no-cache-dir \
      "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" \
      --index-url https://download.pytorch.org/whl/cu124

# 2. Clone ACE-Step 1.5 & install exact compatible dependencies (lycoris-lora<4.0 for torch 2.6)
RUN git clone --depth 1 https://github.com/ace-step/ACE-Step-1.5.git /workspace/ACE-Step-1.5 && \
    pip install --no-cache-dir \
      "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" \
      "transformers==4.57.3" "huggingface-hub<1.0" "diffusers==0.35.2" \
      "lycoris-lora<4.0" peft librosa soundfile scipy pydub runpod requests \
      loguru einops omegaconf safetensors accelerate vector-quantize-pytorch \
      diskcache toml lightning mutagen py3langid hangul-romanize pypinyin

# 3. Build-time smoke test (guarantees zero import crashes before any GPU worker boots!)
RUN PYTHONPATH=/workspace/ACE-Step-1.5 python3 -c "from acestep.handler import AceStepHandler; from acestep.llm_inference import LLMHandler; from acestep.inference import generate_music; print('=== DODO IMPORT SMOKE TEST OK! ===')"

COPY handler.py /workspace/handler.py

CMD ["python3", "-u", "/workspace/handler.py"]
