#!/usr/bin/env python3
"""
Collects a clean, deduplicated catalog of 2,400-3,200 open-weight / local AI models
from the live Hugging Face API (https://huggingface.co/api/models) across all 22+
pipeline_tag categories, outputting build/raw_hf.json matching CONTRACT.md.

Python 3 standard library only (zero pip installs).
Optional environment variable: HF_TOKEN (works 100% free without keys).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "build" / "raw_hf.json"
ORG_ALIASES_PATH = PROJECT_ROOT / "overrides" / "org-aliases.json"

HF_API_BASE = "https://huggingface.co/api/models"

EXPAND_FIELDS = [
    "author",
    "baseModels",
    "cardData",
    "config",
    "createdAt",
    "downloads",
    "gated",
    "gguf",
    "lastModified",
    "library_name",
    "likes",
    "pipeline_tag",
    "safetensors",
    "tags",
]

CANONICAL_CATEGORIES = {
    "llm",
    "reasoning",
    "coding",
    "multimodal_vlm",
    "image_generation",
    "image_editing",
    "video_generation",
    "audio_tts",
    "audio_stt",
    "audio_music",
    "audio_realtime",
    "audio_classification",
    "embeddings",
    "rerank",
    "translation",
    "ocr_document",
    "classification",
    "vision_detection",
    "vision_segmentation",
    "vision_depth",
    "model_3d",
    "moderation_safety",
    "search_agent",
}

VALID_MODALITIES = {
    "text",
    "image",
    "audio",
    "video",
    "file",
    "3d",
    "embedding",
    "code",
    "depth",
    "mask",
    "bbox",
    "label",
}

# ---------------------------------------------------------------------------
# Per-pipeline_tag fetch plan:
# (pipeline_tag, downloads_pages, likes_pages, clean_target_budget)
# ---------------------------------------------------------------------------

PIPELINE_PLAN: List[Tuple[str, int, int, int]] = [
    ("text-generation", 15, 4, 520),
    ("image-text-to-text", 8, 2, 210),
    ("any-to-any", 2, 1, 45),
    ("text-to-image", 9, 2, 220),
    ("image-to-image", 4, 1, 105),
    ("text-to-video", 4, 1, 75),
    ("image-to-video", 3, 1, 60),
    ("text-to-speech", 4, 1, 115),
    ("automatic-speech-recognition", 4, 1, 135),
    ("text-to-audio", 2, 1, 75),
    ("audio-to-audio", 2, 0, 35),
    ("feature-extraction", 4, 1, 135),
    ("sentence-similarity", 3, 1, 120),
    ("text-ranking", 2, 1, 65),
    ("translation", 5, 0, 180),
    ("image-to-text", 3, 1, 95),
    ("document-question-answering", 2, 0, 45),
    ("zero-shot-classification", 2, 0, 55),
    ("text-classification", 4, 1, 155),
    ("object-detection", 2, 1, 75),
    ("image-segmentation", 2, 1, 80),
    ("depth-estimation", 2, 0, 55),
    ("text-to-3d", 2, 1, 25),
    ("image-to-3d", 2, 1, 35),
    ("audio-classification", 2, 1, 75),
]

# Targeted search queries so flagship local/edge/Ukrainian/multimodal models are never missed
TARGETED_SEARCHES: List[Tuple[str, int, Optional[str]]] = [
    ("Phi-4", 25, "text-generation"),
    ("gemma-3", 25, None),
    ("gemma-4", 25, None),
    ("SmolLM", 25, "text-generation"),
    ("TinyLlama", 15, "text-generation"),
    ("Qwen2.5-Coder", 20, "text-generation"),
    ("Llama-3.2", 25, None),
    ("Llama-3.3", 15, "text-generation"),
    ("Llama-4", 20, None),
    ("Ministral", 20, None),
    ("Devstral", 15, None),
    ("Codestral", 15, None),
    ("granite-3", 25, None),
    ("granite-4", 20, None),
    ("opus-mt-en-uk", 10, "translation"),
    ("opus-mt-uk-", 15, "translation"),
    ("opus-mt-ru-uk", 10, "translation"),
    ("opus-mt-en-pl", 10, "translation"),
    ("opus-mt-pl-en", 10, "translation"),
    ("nllb-200", 15, "translation"),
    ("madlad400", 10, "translation"),
    ("seamless-m4t", 10, None),
    ("F5-TTS", 15, None),
    ("parakeet-tdt", 15, "automatic-speech-recognition"),
    ("canary-1b", 10, None),
    ("moonshine", 15, "automatic-speech-recognition"),
    ("faster-whisper", 20, "automatic-speech-recognition"),
    ("ACE-Step", 15, None),
    ("stable-audio-open", 10, None),
    ("GOT-OCR", 10, None),
    ("PaddleOCR", 15, None),
    ("TripoSR", 10, None),
    ("InstantMesh", 10, None),
    ("Llama-Guard", 15, None),
    ("shieldgemma", 15, None),
    ("Qwen3Guard", 15, None),
    ("Qwen3-Embedding", 15, None),
    ("Qwen3-Reranker", 15, None),
    ("snowflake-arctic-embed", 15, None),
    ("nomic-embed", 15, None),
    ("ModernBERT", 15, None),
]

# Explicit flagship canonical model IDs guaranteed to be fetched directly
FLAGSHIP_REPO_IDS: List[str] = [
    # Flagship LLMs / Reasoning / Coding / Edge
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-70B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.2-11B-Vision-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "Qwen/Qwen2.5-Coder-32B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen2.5-VL-72B-Instruct",
    "Qwen/Qwen2.5-Omni-7B",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen3-235B-A22B",
    "Qwen/QwQ-32B",
    "Qwen/Qwen3-Embedding-0.6B",
    "Qwen/Qwen3-Embedding-4B",
    "Qwen/Qwen3-Embedding-8B",
    "Qwen/Qwen3-Reranker-0.6B",
    "Qwen/Qwen3-Reranker-4B",
    "Qwen/Qwen3-Reranker-8B",
    "deepseek-ai/DeepSeek-R1",
    "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/DeepSeek-V3-0324",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
    "google/gemma-3-1b-it",
    "google/gemma-3-4b-it",
    "google/gemma-3-12b-it",
    "google/gemma-3-27b-it",
    "google/gemma-4-E2B-it",
    "google/gemma-4-E4B-it",
    "google/gemma-2-2b-it",
    "google/gemma-2-9b-it",
    "google/shieldgemma-2b",
    "google/shieldgemma-9b",
    "microsoft/phi-4",
    "microsoft/Phi-4-mini-instruct",
    "microsoft/Phi-4-multimodal-instruct",
    "microsoft/Phi-4-reasoning",
    "microsoft/Phi-3.5-mini-instruct",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "HuggingFaceTB/SmolLM3-3B",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "mistralai/Mistral-Nemo-Instruct-2407",
    "mistralai/Mistral-Small-24B-Instruct-2501",
    "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    "mistralai/Ministral-8B-Instruct-2410",
    "mistralai/Codestral-22B-v0.1",
    "mistralai/Devstral-Small-2505",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "bigcode/starcoder2-15b",
    "bigcode/starcoder2-7b",
    "bigcode/starcoder2-3b",
    "01-ai/Yi-Coder-9B-Chat",
    "01-ai/Yi-Coder-1.5B-Chat",
    "ByteDance-Seed/Seed-Coder-8B-Instruct",
    "ibm-granite/granite-20b-code-instruct",
    "Qwen/Qwen2.5-Coder-14B-Instruct",
    "Qwen/Qwen2.5-Coder-3B-Instruct",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "meetkai/functionary-medium-v3.2",
    "ByteDance-Seed/UI-TARS-72B-SFT",
    "Salesforce/Llama-xLAM-2-8b-fc-r",
    "Salesforce/xLAM-2-32b-fc-r",
    "allenai/wildguard",
    "ProtectAI/deberta-v3-base-prompt-injection-v2",
    "unitary/toxic-bert",
    "ibm-granite/granite-3.3-8b-instruct",
    "ibm-granite/granite-3.3-2b-instruct",
    "ibm-granite/granite-guardian-3.2-5b",
    "meta-llama/Llama-Guard-3-8B",
    "meta-llama/Llama-Guard-3-1B",
    "allenai/OLMo-2-1124-7B-Instruct",
    "allenai/OLMo-2-1124-13B-Instruct",
    "zai-org/GLM-4-9B-0414",
    "zai-org/GLM-OCR",
    "moonshotai/Kimi-K2-Instruct",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    # Image & Video Generation
    "black-forest-labs/FLUX.1-dev",
    "black-forest-labs/FLUX.1-schnell",
    "black-forest-labs/FLUX.1-Kontext-dev",
    "stabilityai/stable-diffusion-xl-base-1.0",
    "stabilityai/stable-diffusion-3.5-large",
    "stabilityai/stable-diffusion-3.5-medium",
    "stabilityai/stable-diffusion-3.5-large-turbo",
    "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
    "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
    "Kwai-Kolors/Kolors-diffusers",
    "fal/AuraFlow-v0.3",
    "playgroundai/playground-v2.5-1024px-aesthetic",
    "Wan-AI/Wan2.1-T2V-14B",
    "Wan-AI/Wan2.1-T2V-1.3B",
    "Wan-AI/Wan2.1-I2V-14B-720P",
    "Wan-AI/Wan2.2-TI2V-5B",
    "Wan-AI/Wan2.2-T2V-A14B",
    "Wan-AI/Wan2.2-I2V-A14B",
    "Lightricks/LTX-Video",
    "tencent/HunyuanVideo",
    "THUDM/CogVideoX-5b",
    "genmo/mochi-1-preview",
    "stabilityai/stable-video-diffusion-img2vid-xt",
    # Audio / TTS / STT / Music / Realtime
    "hexgrad/Kokoro-82M",
    "coqui/XTTS-v2",
    "suno/bark",
    "nari-labs/Dia-1.6B",
    "canopylabs/orpheus-3b-0.1-ft",
    "SWivid/F5-TTS",
    "ResembleAI/chatterbox",
    "parler-tts/parler-tts-mini-v1",
    "fishaudio/fish-speech-1.5",
    "openai/whisper-large-v3",
    "openai/whisper-large-v3-turbo",
    "openai/whisper-medium",
    "openai/whisper-small",
    "Systran/faster-whisper-large-v3",
    "Systran/faster-whisper-medium",
    "nvidia/canary-1b",
    "nvidia/parakeet-tdt-0.6b-v2",
    "UsefulSensors/moonshine-base",
    "UsefulSensors/moonshine-tiny",
    "FunAudioLLM/SenseVoiceSmall",
    "facebook/musicgen-medium",
    "facebook/musicgen-large",
    "facebook/musicgen-small",
    "facebook/audiogen-medium",
    "ACE-Step/ACE-Step-v1-3.5B",
    "stabilityai/stable-audio-open-1.0",
    "m-a-p/YuE-s1-7B-anneal-en-cot",
    "cvssp/audioldm2",
    "kyutai/moshiko-pytorch-bf16",
    "fixie-ai/ultravox-v0_5-llama-3_2-1b",
    # Embeddings / Rerank / Translation / OCR / Classification / Vision / 3D
    "BAAI/bge-m3",
    "BAAI/bge-large-en-v1.5",
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-reranker-v2-m3",
    "BAAI/bge-reranker-large",
    "intfloat/multilingual-e5-large",
    "intfloat/multilingual-e5-large-instruct",
    "Alibaba-NLP/gte-Qwen2-7B-instruct",
    "Alibaba-NLP/gte-multilingual-base",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "nomic-ai/nomic-embed-text-v1.5",
    "jinaai/jina-embeddings-v3",
    "jinaai/jina-reranker-v2-base-multilingual",
    "Snowflake/snowflake-arctic-embed-l-v2.0",
    "Helsinki-NLP/opus-mt-en-uk",
    "Helsinki-NLP/opus-mt-uk-en",
    "Helsinki-NLP/opus-mt-ru-uk",
    "Helsinki-NLP/opus-mt-uk-ru",
    "Helsinki-NLP/opus-mt-en-de",
    "Helsinki-NLP/opus-mt-de-en",
    "Helsinki-NLP/opus-mt-en-fr",
    "Helsinki-NLP/opus-mt-fr-en",
    "Helsinki-NLP/opus-mt-en-es",
    "Helsinki-NLP/opus-mt-es-en",
    "Helsinki-NLP/opus-mt-en-pl",
    "Helsinki-NLP/opus-mt-pl-en",
    "facebook/nllb-200-distilled-600M",
    "facebook/nllb-200-3.3B",
    "facebook/m2m100_418M",
    "facebook/m2m100_1.2B",
    "google/madlad400-3b-mt",
    "facebook/seamless-m4t-v2-large",
    "Unbabel/TowerInstruct-7B-v0.2",
    "stepfun-ai/GOT-OCR2_0",
    "microsoft/trocr-base-printed",
    "microsoft/trocr-large-handwritten",
    "naver-clova-ix/donut-base-finetuned-docvqa",
    "microsoft/Florence-2-large",
    "microsoft/Florence-2-base",
    "facebook/nougat-base",
    "vikp/surya_rec2",
    "answerdotai/ModernBERT-base",
    "answerdotai/ModernBERT-large",
    "facebook/bart-large-mnli",
    "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    "ProsusAI/finbert",
    "facebook/sam2-hiera-large",
    "facebook/sam2.1-hiera-large",
    "ZhengPeng7/BiRefNet",
    "depth-anything/Depth-Anything-V2-Large-hf",
    "depth-anything/Depth-Anything-V2-Small-hf",
    "prs-eth/marigold-depth-v1-0",
    "IDEA-Research/grounding-dino-base",
    "PekingU/rtdetr_r101vd_coco_o365",
    "microsoft/TRELLIS-image-large",
    "microsoft/TRELLIS-text-xlarge",
    "microsoft/TRELLIS.2-4B",
    "stabilityai/TripoSR",
    "tencent/Hunyuan3D-2",
    "stabilityai/stable-fast-3d",
    "TencentARC/InstantMesh",
    "laion/clap-htsat-fused",
    "MIT/ast-finetuned-audioset-10-10-0.4593",
    "microsoft/wavlm-base-plus",
]

# ---------------------------------------------------------------------------
# Built-in Provider Aliases, Repackers & Creator Orgs
# (also dynamically merged with overrides/org-aliases.json when present)
# ---------------------------------------------------------------------------

DEFAULT_ORG_ALIASES: Dict[str, str] = {
    "meta-llama": "meta",
    "facebook": "meta",
    "facebookai": "meta",
    "google": "google",
    "google-t5": "google",
    "google-bert": "google",
    "deepmind": "google",
    "qwen": "alibaba",
    "alibaba-nlp": "alibaba",
    "wan-ai": "alibaba",
    "funaudiollm": "alibaba",
    "tongyi-zhiwen": "alibaba",
    "zai-org": "zhipu",
    "thudm": "zhipu",
    "z-ai": "zhipu",
    "openai": "openai",
    "openai-community": "openai",
    "mistralai": "mistral",
    "xai-org": "xai",
    "x-ai": "xai",
    "black-forest-labs": "bfl",
    "stabilityai": "stability",
    "deepseek-ai": "deepseek",
    "moonshotai": "moonshot",
    "anthropic": "anthropic",
    "microsoft": "microsoft",
    "nvidia": "nvidia",
    "huggingfacetb": "huggingface",
    "huggingfacem4": "huggingface",
    "huggingface": "huggingface",
    "huggingfaceh4": "huggingface",
    "bytedance": "bytedance",
    "bytedance-seed": "bytedance",
    "tencent": "tencent",
    "tencenthunyuan": "tencent",
    "tencentarc": "tencent",
    "baidu": "baidu",
    "paddlepaddle": "baidu",
    "minimaxai": "minimax",
    "01-ai": "zeroone",
    "cohereforai": "cohere",
    "coherelabs": "cohere",
    "cohere": "cohere",
    "allenai": "allenai",
    "eleutherai": "eleutherai",
    "baai": "baai",
    "helsinki-nlp": "helsinki-nlp",
    "sentence-transformers": "sentence-transformers",
    "lightricks": "lightricks",
    "systran": "systran",
    "hexgrad": "hexgrad",
    "coqui": "coqui",
    "ibm-granite": "ibm",
    "ibm": "ibm",
    "apple": "apple",
    "amazon": "amazon",
    "ai21labs": "ai21",
    "tiiuae": "tii",
    "bigcode": "bigcode",
    "bigscience": "bigscience",
    "salesforce": "salesforce",
    "snowflake": "snowflake",
    "nomic-ai": "nomic",
    "jinaai": "jina",
    "mixedbread-ai": "mixedbread",
    "intfloat": "intfloat",
    "stepfun-ai": "stepfun",
    "internlm": "shanghai-ai-lab",
    "opengvlab": "shanghai-ai-lab",
    "openbmb": "openbmb",
    "nousresearch": "nousresearch",
    "liquidai": "liquid",
    "arcee-ai": "arcee",
    "kyutai": "kyutai",
    "suno": "suno",
    "fishaudio": "fishaudio",
    "resembleai": "resembleai",
    "nari-labs": "nari-labs",
    "canopylabs": "canopylabs",
    "ace-step": "ace-step",
    "swivid": "swivid",
    "usefulsensors": "usefulsensors",
    "answerdotai": "answerdotai",
    "depth-anything": "depth-anything",
    "idea-research": "idea-research",
    "ultralytics": "ultralytics",
    "laion": "laion",
    "mit": "mit",
    "intel": "intel",
    "amd": "amd",
    "kwai-kolors": "kuaishou",
    "kwaipilot": "kuaishou",
    "playgroundai": "playground",
    "pixart-alpha": "pixart",
    "genmo": "genmo",
    "briaai": "bria",
    "naver-clova-ix": "naver",
    "unbabel": "unbabel",
    "lgai-exaone": "lg",
    "upstage": "upstage",
    "meituan": "meituan",
    "xiaomimimo": "xiaomi",
    "service-now": "servicenow",
    "servicenow-ai": "servicenow",
    "tinyllama": "tinyllama",
    "distilbert": "huggingface",
    "cross-encoder": "sentence-transformers",
}

DEFAULT_REPACKERS: Set[str] = {
    "unsloth",
    "bartowski",
    "mradermacher",
    "quantstack",
    "lmstudio-community",
    "mlx-community",
    "onnx-community",
    "xenova",
    "comfy-org",
    "thebloke",
    "maziyarpanahi",
    "ggml-org",
    "atomicchat",
    "sc117",
    "argmaxinc",
    "audio-cpp",
    "city96",
    "calcuis",
    "kijai",
    "bullerwins",
    "hugging-quants",
    "casperhansen",
    "turboderp",
    "lonestriker",
    "second-state",
    "tensorblock",
    "triangle104",
    "gguf-org",
    "apple-mlx",
    "coreml-community",
    "coreml-projects",
    "onnx-models",
    "optimum",
    "noctrex",
    "openuncensored",
    "huihui-ai",
    "mlabonne",
    "failspy",
    "davidau",
    "ycros",
    "mungert",
    "ubergarm",
    "nightmedia",
    "cpatonn",
    "gaunernst",
    "vrgamedevgirl84",
    "comfyanonymous",
    "drbaph",
    "lightx2v",
    "sandlogic",
    "richardergo",
    "legraphista",
    "neuralmagic",
    "redhatai",
    "quantfactory",
    "bartowski-gguf",
    "unsloth-gguf",
    "prithivmlmods-gguf",
    "mlx-models",
    "mlx-quant",
    "onnxruntime",
    "openvino",
    "sherpa-onnx",
    "csukuangfj",
    "k2-fsa",
    "litert-community",
    "google-litert",
    "executorch-community",
    "webml-community",
    "transformers-js",
    "tjs-community",
    "fblgit",
    "jackrong",
    "aifeifei798",
    "ericzzz",
    "crow-ai",
    "ego-ai",
    "hauhaucs",
    "v2ray",
    "lewis-gguf",
}

OFFICIAL_CREATOR_ORGS: Set[str] = {
    "qwen", "meta-llama", "facebook", "facebookai", "google", "google-t5", "google-bert",
    "deepmind", "deepseek-ai", "mistralai", "black-forest-labs", "stabilityai", "wan-ai",
    "microsoft", "nvidia", "baai", "openai", "openai-community", "apple", "ibm-granite",
    "zai-org", "thudm", "lightricks", "tencent", "tencenthunyuan", "tencentarc", "bytedance",
    "bytedance-seed", "alibaba-nlp", "sentence-transformers", "cross-encoder", "helsinki-nlp",
    "hexgrad", "coqui", "depth-anything", "allenai", "cohereforai", "coherelabs", "minimaxai",
    "moonshotai", "01-ai", "huggingfacetb", "huggingfacem4", "huggingfaceh4", "salesforce",
    "systran", "laion", "mit", "zhengpeng7", "pekingu", "stepfun-ai", "baidu", "paddlepaddle",
    "internlm", "opengvlab", "openbmb", "nousresearch", "tiiuae", "bigcode", "eleutherai",
    "liquidai", "arcee-ai", "kyutai", "suno", "fishaudio", "resembleai", "nari-labs",
    "canopylabs", "ace-step", "swivid", "usefulsensors", "funaudiollm", "answerdotai",
    "idea-research", "ultralytics", "snowflake", "nomic-ai", "jinaai", "mixedbread-ai",
    "intfloat", "playgroundai", "pixart-alpha", "efficient-large-model", "kwai-kolors",
    "genmo", "briaai", "naver-clova-ix", "unbabel", "lgai-exaone", "upstage", "xiaomimimo",
    "tinyllama", "distilbert", "prs-eth", "parler-tts", "m-a-p", "cvssp", "fixie-ai",
    "moritzlaurer", "prosusai", "impira", "vikp", "fal", "ai21labs", "servicenow-ai",
    "kwaipilot", "xai-org",
}

# Family detection rules (ordered most specific first)
FAMILY_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(deepseek[-_ ]?r1|deepseek[-_ ]?v3|deepseek[-_ ]?v2|deepseek[-_ ]?coder|deepseek)\b", "deepseek"),
    (r"\b(qwen[-_ ]?image|qwen[-_ ]?omni|qwen[-_ ]?vl|qwen[-_ ]?coder|qwen[-_ ]?4|qwen[-_ ]?3\.5|qwen[-_ ]?3|qwen[-_ ]?2\.5|qwen[-_ ]?2|qwen|qwq|qvq)\b", "qwen"),
    (r"\b(wan[-_ ]?2\.2|wan[-_ ]?2\.1|wan[-_ ]?2|wan)\b", "wan"),
    (r"\b(llama[-_ ]?guard|llama[-_ ]?4|llama[-_ ]?3\.3|llama[-_ ]?3\.2|llama[-_ ]?3\.1|llama[-_ ]?3|llama[-_ ]?2|codellama|tinyllama|llama)\b", "llama"),
    (r"\b(gemma[-_ ]?4|gemma[-_ ]?3|gemma[-_ ]?2|shieldgemma|codegemma|translategemma|paligemma|gemma)\b", "gemma"),
    (r"\b(phi[-_ ]?4|phi[-_ ]?3\.5|phi[-_ ]?3|phi[-_ ]?2)\b", "phi"),
    (r"\b(codestral|devstral|ministral|pixtral|magistral|mixtral|mistral)\b", "mistral"),
    (r"\b(flux\.?2|flux\.?1|flux[-_ ]?3|flux)\b", "flux"),
    (r"\b(stable[-_ ]?diffusion[-_ ]?3\.5|stable[-_ ]?diffusion[-_ ]?3|sdxl|stable[-_ ]?diffusion[-_ ]?xl|stable[-_ ]?diffusion|sd[-_ ]?3\.5|sd[-_ ]?1\.5|svd|stable[-_ ]?video)\b", "sd"),
    (r"\b(stable[-_ ]?audio)\b", "stable-audio"),
    (r"\b(whisper|faster[-_ ]?whisper|whisperkit|distil[-_ ]?whisper)\b", "whisper"),
    (r"\b(gpt[-_ ]?oss|gpt2|gpt[-_ ]?2|gpt[-_ ]?neo|gpt[-_ ]?j)\b", "gpt"),
    (r"\b(kokoro)\b", "kokoro"),
    (r"\b(xtts)\b", "xtts"),
    (r"\b(bark)\b", "bark"),
    (r"\b(f5[-_ ]?tts)\b", "f5-tts"),
    (r"\b(orpheus)\b", "orpheus"),
    (r"\b(chatterbox)\b", "chatterbox"),
    (r"\b(parler[-_ ]?tts)\b", "parler-tts"),
    (r"\b(fish[-_ ]?speech)\b", "fish-speech"),
    (r"\b(musicgen|audiogen)\b", "musicgen"),
    (r"\b(ace[-_ ]?step)\b", "ace-step"),
    (r"\b(audioldm)\b", "audioldm"),
    (r"\b(wav2vec2|wav2vec)\b", "wav2vec2"),
    (r"\b(wavlm)\b", "wavlm"),
    (r"\b(parakeet)\b", "parakeet"),
    (r"\b(canary)\b", "canary"),
    (r"\b(moonshine)\b", "moonshine"),
    (r"\b(sensevoice)\b", "sensevoice"),
    (r"\b(clap)\b", "clap"),
    (r"\b(ltx[-_ ]?video|ltxv)\b", "ltx-video"),
    (r"\b(hunyuan3d|hunyuan[-_ ]?3d)\b", "hunyuan3d"),
    (r"\b(hunyuan[-_ ]?video|hunyuanvideo|hunyuan)\b", "hunyuan"),
    (r"\b(cogvideox|cogvideo)\b", "cogvideo"),
    (r"\b(mochi)\b", "mochi"),
    (r"\b(animatediff)\b", "animatediff"),
    (r"\b(glm[-_ ]?ocr|glm[-_ ]?4|chatglm|glm)\b", "glm"),
    (r"\b(kimi)\b", "kimi"),
    (r"\b(minimax)\b", "minimax"),
    (r"\b(granite)\b", "granite"),
    (r"\b(smollm|smolvlm|smoldocling)\b", "smollm"),
    (r"\b(command[-_ ]?r|command[-_ ]?a|aya)\b", "command"),
    (r"\b(olmo|olmoe|molmo)\b", "olmo"),
    (r"\b(internlm|internvl)\b", "internlm"),
    (r"\b(minicpm)\b", "minicpm"),
    (r"\b(nemotron)\b", "nemotron"),
    (r"\b(yi[-_ ]?1\.5|yi[-_ ]?coder|yi[-_ ]?vl)\b", "yi"),
    (r"\b(falcon)\b", "falcon"),
    (r"\b(starcoder)\b", "starcoder"),
    (r"\b(bge[-_ ]?reranker|bge)\b", "bge"),
    (r"\b(multilingual[-_ ]?e5|e5[-_ ]?mistral|e5)\b", "e5"),
    (r"\b(gte)\b", "gte"),
    (r"\b(minilm)\b", "minilm"),
    (r"\b(nomic[-_ ]?embed|nomic)\b", "nomic"),
    (r"\b(jina[-_ ]?embed|jina[-_ ]?reranker|jina)\b", "jina"),
    (r"\b(arctic[-_ ]?embed|arctic)\b", "arctic"),
    (r"\b(opus[-_ ]?mt)\b", "opus-mt"),
    (r"\b(nllb)\b", "nllb"),
    (r"\b(m2m100)\b", "m2m100"),
    (r"\b(madlad)\b", "madlad"),
    (r"\b(seamless[-_ ]?m4t)\b", "seamless"),
    (r"\b(flan[-_ ]?t5|mt5|byt5|t5)\b", "t5"),
    (r"\b(deberta)\b", "deberta"),
    (r"\b(modernbert)\b", "modernbert"),
    (r"\b(xlm[-_ ]?roberta|roberta)\b", "roberta"),
    (r"\b(distilbert|finbert|bert)\b", "bert"),
    (r"\b(bart)\b", "bart"),
    (r"\b(trocr)\b", "trocr"),
    (r"\b(got[-_ ]?ocr)\b", "got-ocr"),
    (r"\b(paddleocr)\b", "paddleocr"),
    (r"\b(florence)\b", "florence"),
    (r"\b(blip)\b", "blip"),
    (r"\b(donut)\b", "donut"),
    (r"\b(layoutlm)\b", "layoutlm"),
    (r"\b(nougat)\b", "nougat"),
    (r"\b(surya)\b", "surya"),
    (r"\b(yolo)\b", "yolo"),
    (r"\b(rt[-_ ]?detr|rtdetr|detr)\b", "detr"),
    (r"\b(grounding[-_ ]?dino|dinov2|dino)\b", "dino"),
    (r"\b(sam[-_ ]?2|sam2|segment[-_ ]?anything|sam)\b", "sam"),
    (r"\b(birefnet)\b", "birefnet"),
    (r"\b(segformer)\b", "segformer"),
    (r"\b(depth[-_ ]?anything)\b", "depth-anything"),
    (r"\b(marigold)\b", "marigold"),
    (r"\b(trellis)\b", "trellis"),
    (r"\b(triposr|tripo)\b", "tripo"),
    (r"\b(instantmesh)\b", "instantmesh"),
    (r"\b(pixart)\b", "pixart"),
    (r"\b(sana)\b", "sana"),
    (r"\b(kolors)\b", "kolors"),
    (r"\b(auraflow)\b", "auraflow"),
    (r"\b(playground)\b", "playground"),
    (r"\b(kandinsky)\b", "kandinsky"),
    (r"\b(hidream)\b", "hidream"),
    (r"\b(controlnet)\b", "controlnet"),
    (r"\b(moshi|moshiko)\b", "moshi"),
    (r"\b(ultravox)\b", "ultravox"),
    (r"\b(dolphin)\b", "dolphin"),
    (r"\b(hermes)\b", "hermes"),
    (r"\b(exaone)\b", "exaone"),
    (r"\b(seed|doubao)\b", "doubao"),
    (r"\b(mimo)\b", "mimo"),
    (r"\b(lfm)\b", "lfm"),
    (r"\b(llava)\b", "llava"),
    (r"\b(clip|siglip)\b", "clip"),
]

# Known parameter counts (in Billions) when safetensors.total is absent and ID lacks explicit size
KNOWN_MODEL_PARAMS: List[Tuple[str, Tuple[float, Optional[float], bool]]] = [
    # (regex on lower repo_id, (total_b, active_b, is_moe))
    (r"deepseek[-_ ]?v3\.2", (685.0, 37.0, True)),
    (r"deepseek[-_ ]?v3(?!.*(?:lite|\d+b))", (671.0, 37.0, True)),
    (r"deepseek[-_ ]?r1(?!.*(?:distill|zero|qwen|llama|\d+b))", (671.0, 37.0, True)),
    (r"deepseek[-_ ]?r1[-_ ]?zero(?!.*(?:qwen|llama|\d+b))", (671.0, 37.0, True)),
    (r"deepseek[-_ ]?v2\.5", (236.0, 21.0, True)),
    (r"deepseek[-_ ]?v2[-_ ]?lite", (15.7, 2.4, True)),
    (r"mixtral[-_ ]?8x7b", (46.7, 12.9, True)),
    (r"mixtral[-_ ]?8x22b", (141.0, 39.0, True)),
    (r"llama[-_ ]?4[-_ ]?scout", (109.0, 17.0, True)),
    (r"llama[-_ ]?4[-_ ]?maverick", (400.0, 17.0, True)),
    (r"kimi[-_ ]?k2", (1000.0, 32.0, True)),
    (r"gpt[-_ ]?oss[-_ ]?120b", (117.0, 5.1, True)),
    (r"gpt[-_ ]?oss[-_ ]?20b", (21.0, 3.6, True)),
    (r"glm[-_ ]?4\.5[-_ ]?air", (106.0, 12.0, True)),
    (r"glm[-_ ]?4\.5(?!.*air)", (355.0, 32.0, True)),
    (r"minimax[-_ ]?m1", (456.0, 45.9, True)),
    (r"qwen1\.5[-_ ]?moe[-_ ]?a2\.7b", (14.3, 2.7, True)),
    (r"olmoe[-_ ]?1b[-_ ]?7b", (6.9, 1.3, True)),
    (r"wan[-_ ]?2\.2.*a14b", (27.0, 14.0, True)),
    (r"dbrx", (132.0, 36.0, True)),
    (r"jamba", (52.0, 12.0, True)),
    # Non-MoE well-known sizes
    (r"phi[-_ ]?4[-_ ]?mini", (3.8, None, False)),
    (r"phi[-_ ]?4[-_ ]?multimodal", (5.6, None, False)),
    (r"microsoft/phi[-_ ]?4($|[-_ ]?reasoning)", (14.7, None, False)),
    (r"phi[-_ ]?3\.5[-_ ]?mini", (3.8, None, False)),
    (r"phi[-_ ]?3\.5[-_ ]?vision", (4.2, None, False)),
    (r"phi[-_ ]?3\.5[-_ ]?moe", (41.9, 6.6, True)),
    (r"mistral[-_ ]?nemo", (12.2, None, False)),
    (r"devstral[-_ ]?small", (24.0, None, False)),
    (r"flux\.?1[-_ ]?(dev|schnell|kontext|fill|depth|canny|redux)", (12.0, None, False)),
    (r"flux\.?2", (12.0, None, False)),
    (r"stable[-_ ]?diffusion[-_ ]?3\.5[-_ ]?large", (8.1, None, False)),
    (r"stable[-_ ]?diffusion[-_ ]?3\.5[-_ ]?medium", (2.5, None, False)),
    (r"stable[-_ ]?diffusion[-_ ]?3[-_ ]?medium", (2.0, None, False)),
    (r"stable[-_ ]?diffusion[-_ ]?xl|sdxl", (3.5, None, False)),
    (r"stable[-_ ]?diffusion[-_ ]?2", (1.2, None, False)),
    (r"stable[-_ ]?diffusion[-_ ]?v?1", (1.07, None, False)),
    (r"playground[-_ ]?v2\.5", (3.5, None, False)),
    (r"kolors", (3.5, None, False)),
    (r"auraflow", (6.8, None, False)),
    (r"pixart", (0.61, None, False)),
    (r"ltx[-_ ]?video", (2.0, None, False)),
    (r"hunyuanvideo", (13.0, None, False)),
    (r"mochi[-_ ]?1", (10.0, None, False)),
    (r"stable[-_ ]?video[-_ ]?diffusion|svd", (1.5, None, False)),
    (r"whisper[-_ ]?large[-_ ]?v3[-_ ]?turbo", (0.809, None, False)),
    (r"whisper[-_ ]?large", (1.55, None, False)),
    (r"whisper[-_ ]?medium", (0.769, None, False)),
    (r"whisper[-_ ]?small", (0.244, None, False)),
    (r"whisper[-_ ]?base", (0.074, None, False)),
    (r"whisper[-_ ]?tiny", (0.039, None, False)),
    (r"moonshine[-_ ]?tiny", (0.027, None, False)),
    (r"moonshine[-_ ]?base", (0.062, None, False)),
    (r"sensevoicesmall", (0.234, None, False)),
    (r"kokoro", (0.082, None, False)),
    (r"xtts", (0.467, None, False)),
    (r"bark[-_ ]?small", (0.35, None, False)),
    (r"suno/bark", (0.9, None, False)),
    (r"f5[-_ ]?tts", (0.336, None, False)),
    (r"chatterbox", (0.5, None, False)),
    (r"parler[-_ ]?tts[-_ ]?mini", (0.88, None, False)),
    (r"parler[-_ ]?tts[-_ ]?large", (2.3, None, False)),
    (r"fish[-_ ]?speech", (0.5, None, False)),
    (r"musicgen[-_ ]?small", (0.3, None, False)),
    (r"musicgen[-_ ]?medium", (1.5, None, False)),
    (r"musicgen[-_ ]?(stereo[-_ ]?)?large", (3.3, None, False)),
    (r"audiogen[-_ ]?medium", (1.5, None, False)),
    (r"stable[-_ ]?audio[-_ ]?open", (1.06, None, False)),
    (r"audioldm", (0.75, None, False)),
    (r"bge[-_ ]?m3", (0.568, None, False)),
    (r"bge[-_ ]?reranker[-_ ]?v2[-_ ]?m3", (0.568, None, False)),
    (r"bge[-_ ]?reranker[-_ ]?large", (0.56, None, False)),
    (r"bge[-_ ]?reranker[-_ ]?base", (0.278, None, False)),
    (r"bge[-_ ]?large", (0.335, None, False)),
    (r"bge[-_ ]?base", (0.109, None, False)),
    (r"bge[-_ ]?small", (0.033, None, False)),
    (r"minilm[-_ ]?l6", (0.023, None, False)),
    (r"minilm[-_ ]?l12", (0.033, None, False)),
    (r"mpnet[-_ ]?base", (0.109, None, False)),
    (r"multilingual[-_ ]?e5[-_ ]?large", (0.56, None, False)),
    (r"multilingual[-_ ]?e5[-_ ]?base", (0.278, None, False)),
    (r"multilingual[-_ ]?e5[-_ ]?small", (0.118, None, False)),
    (r"e5[-_ ]?large", (0.335, None, False)),
    (r"e5[-_ ]?base", (0.109, None, False)),
    (r"e5[-_ ]?small", (0.033, None, False)),
    (r"nomic[-_ ]?embed[-_ ]?text", (0.137, None, False)),
    (r"jina[-_ ]?embeddings[-_ ]?v3", (0.57, None, False)),
    (r"jina[-_ ]?reranker[-_ ]?v2", (0.278, None, False)),
    (r"arctic[-_ ]?embed[-_ ]?l", (0.568, None, False)),
    (r"arctic[-_ ]?embed[-_ ]?m", (0.305, None, False)),
    (r"arctic[-_ ]?embed[-_ ]?s", (0.033, None, False)),
    (r"opus[-_ ]?mt", (0.075, None, False)),
    (r"seamless[-_ ]?m4t[-_ ]?v2[-_ ]?large", (2.3, None, False)),
    (r"t5[-_ ]?small", (0.06, None, False)),
    (r"t5[-_ ]?base", (0.22, None, False)),
    (r"t5[-_ ]?large", (0.77, None, False)),
    (r"deberta[-_ ]?v3[-_ ]?large", (0.435, None, False)),
    (r"deberta[-_ ]?v3[-_ ]?base", (0.184, None, False)),
    (r"deberta[-_ ]?v3[-_ ]?small", (0.141, None, False)),
    (r"modernbert[-_ ]?large", (0.395, None, False)),
    (r"modernbert[-_ ]?base", (0.149, None, False)),
    (r"xlm[-_ ]?roberta[-_ ]?large", (0.56, None, False)),
    (r"xlm[-_ ]?roberta[-_ ]?base", (0.278, None, False)),
    (r"roberta[-_ ]?large", (0.355, None, False)),
    (r"roberta[-_ ]?base", (0.125, None, False)),
    (r"distilbert", (0.066, None, False)),
    (r"bert[-_ ]?large", (0.34, None, False)),
    (r"bert[-_ ]?base|finbert", (0.11, None, False)),
    (r"bart[-_ ]?large", (0.406, None, False)),
    (r"bart[-_ ]?base", (0.139, None, False)),
    (r"gpt2[-_ ]?xl", (1.5, None, False)),
    (r"gpt2[-_ ]?large", (0.774, None, False)),
    (r"gpt2[-_ ]?medium", (0.355, None, False)),
    (r"openai-community/gpt2$", (0.124, None, False)),
    (r"depth[-_ ]?anything.*small", (0.025, None, False)),
    (r"depth[-_ ]?anything.*base", (0.097, None, False)),
    (r"depth[-_ ]?anything.*large", (0.335, None, False)),
    (r"marigold", (0.9, None, False)),
    (r"sam2.*tiny", (0.039, None, False)),
    (r"sam2.*small", (0.046, None, False)),
    (r"sam2.*base", (0.081, None, False)),
    (r"sam2.*large", (0.224, None, False)),
    (r"sam[-_ ]?vit[-_ ]?huge", (0.636, None, False)),
    (r"sam[-_ ]?vit[-_ ]?large", (0.308, None, False)),
    (r"sam[-_ ]?vit[-_ ]?base", (0.091, None, False)),
    (r"birefnet", (0.215, None, False)),
    (r"florence[-_ ]?2[-_ ]?large", (0.77, None, False)),
    (r"florence[-_ ]?2[-_ ]?base", (0.23, None, False)),
    (r"got[-_ ]?ocr", (0.58, None, False)),
    (r"trocr[-_ ]?large", (0.558, None, False)),
    (r"trocr[-_ ]?base", (0.334, None, False)),
    (r"trocr[-_ ]?small", (0.062, None, False)),
    (r"donut", (0.20, None, False)),
    (r"layoutlm", (0.113, None, False)),
    (r"nougat", (0.35, None, False)),
    (r"blip.*large", (0.47, None, False)),
    (r"blip.*base", (0.247, None, False)),
    (r"wav2vec2[-_ ]?large", (0.317, None, False)),
    (r"wav2vec2[-_ ]?base", (0.095, None, False)),
    (r"wavlm[-_ ]?large", (0.316, None, False)),
    (r"wavlm[-_ ]?base", (0.095, None, False)),
    (r"clap", (0.153, None, False)),
    (r"ast[-_ ]?finetuned", (0.087, None, False)),
    (r"trellis[-_ ]?(image|text)[-_ ]?(large|xlarge)", (1.2, None, False)),
    (r"triposr", (0.42, None, False)),
    (r"stable[-_ ]?fast[-_ ]?3d", (0.5, None, False)),
    (r"instantmesh", (0.8, None, False)),
    (r"hunyuan3d", (2.6, None, False)),
    (r"grounding[-_ ]?dino", (0.172, None, False)),
    (r"rtdetr", (0.076, None, False)),
    (r"moshiko|moshi", (7.0, None, False)),
]

CATEGORY_MEDIAN_PARAMS: Dict[str, float] = {
    "llm": 7.0,
    "reasoning": 8.0,
    "coding": 7.0,
    "multimodal_vlm": 7.0,
    "search_agent": 7.0,
    "moderation_safety": 0.4,
    "image_generation": 3.5,
    "image_editing": 3.0,
    "video_generation": 5.0,
    "audio_tts": 0.35,
    "audio_stt": 0.3,
    "audio_music": 1.5,
    "audio_realtime": 1.0,
    "audio_classification": 0.15,
    "embeddings": 0.15,
    "rerank": 0.3,
    "translation": 0.15,
    "ocr_document": 0.35,
    "classification": 0.18,
    "vision_detection": 0.08,
    "vision_segmentation": 0.12,
    "vision_depth": 0.15,
    "model_3d": 1.2,
}

# ---------------------------------------------------------------------------
# HTTP Client with polite retry + gzip + Link pagination
# ---------------------------------------------------------------------------


def make_headers(hf_token: Optional[str]) -> Dict[str, str]:
    headers = {
        "User-Agent": "ai-models-catalog/1.0 (+https://github.com/ai-models-catalog)",
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
    }
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    return headers


def http_get_json(
    url: str,
    headers: Dict[str, str],
    timeout: int = 30,
    max_retries: int = 5,
    stop_event: Optional[threading.Event] = None,
) -> Tuple[Optional[Any], Dict[str, str]]:
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        if stop_event is not None and stop_event.is_set():
            return None, {}
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                data = json.loads(raw.decode("utf-8"))
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                # Proactively stop optional lookups when anonymous quota is nearly exhausted
                if stop_event is not None:
                    rl = resp_headers.get("ratelimit", "")
                    m_rem = re.search(r"r=(\d+)", rl)
                    if m_rem and int(m_rem.group(1)) <= 12:
                        stop_event.set()
                return data, resp_headers
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (401, 403, 404):
                return None, {}
            if e.code == 429:
                if stop_event is not None:
                    stop_event.set()
                    return None, {"_rate_limited": "1"}
            if e.code == 429 or 500 <= e.code < 600:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if retry_after and retry_after.isdigit():
                    delay = min(float(retry_after), 45.0)
                else:
                    delay = min(1.5 * (2 ** attempt) + random.uniform(0.2, 0.8), 30.0)
                print(
                    f"[warn] HTTP {e.code} on {url[:90]}... retrying in {delay:.1f}s (attempt {attempt + 1}/{max_retries})",
                    file=sys.stderr,
                )
                time.sleep(delay)
                continue
            return None, {}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            last_err = e
            if stop_event is not None and stop_event.is_set():
                return None, {}
            delay = min(1.2 * (2 ** attempt) + random.uniform(0.1, 0.6), 20.0)
            print(
                f"[warn] Error {type(e).__name__} on {url[:90]}... retrying in {delay:.1f}s",
                file=sys.stderr,
            )
            time.sleep(delay)
    print(f"[error] Failed after {max_retries} attempts: {url[:100]} ({last_err})", file=sys.stderr)
    return None, {}


def parse_next_link(link_header: Optional[str]) -> Optional[str]:
    if not link_header:
        return None
    for part in link_header.split(","):
        if 'rel="next"' in part:
            m = re.search(r"<([^>]+)>", part)
            if m:
                return m.group(1)
    return None


def build_list_url(
    pipeline_tag: Optional[str] = None,
    search: Optional[str] = None,
    sort: str = "downloads",
    limit: int = 100,
) -> str:
    params: List[Tuple[str, str]] = [
        ("sort", sort),
        ("direction", "-1"),
        ("limit", str(limit)),
    ]
    if pipeline_tag:
        params.append(("pipeline_tag", pipeline_tag))
    if search:
        params.append(("search", search))
    for field in EXPAND_FIELDS:
        params.append(("expand[]", field))
    return f"{HF_API_BASE}?{urllib.parse.urlencode(params)}"


def fetch_paginated(
    pipeline_tag: str,
    sort: str,
    max_pages: int,
    headers: Dict[str, str],
) -> List[Dict[str, Any]]:
    if max_pages <= 0:
        return []
    url: Optional[str] = build_list_url(pipeline_tag=pipeline_tag, sort=sort, limit=100)
    results: List[Dict[str, Any]] = []
    for page in range(max_pages):
        if not url:
            break
        data, resp_headers = http_get_json(url, headers=headers)
        if not isinstance(data, list) or not data:
            break
        results.extend(data)
        url = parse_next_link(resp_headers.get("link"))
        if page + 1 < max_pages and url:
            time.sleep(0.08)
    return results


def fetch_search(
    query: str,
    limit: int,
    pipeline_tag: Optional[str],
    headers: Dict[str, str],
) -> List[Dict[str, Any]]:
    url = build_list_url(pipeline_tag=pipeline_tag, search=query, sort="downloads", limit=limit)
    data, _ = http_get_json(url, headers=headers)
    if isinstance(data, list):
        return data
    return []


def fetch_single_model(
    repo_id: str,
    headers: Dict[str, str],
    stop_event: Optional[threading.Event] = None,
) -> Optional[Dict[str, Any]]:
    if stop_event is not None and stop_event.is_set():
        return None
    quoted = urllib.parse.quote(repo_id, safe="/")
    params = [("expand[]", f) for f in EXPAND_FIELDS]
    url = f"{HF_API_BASE}/{quoted}?{urllib.parse.urlencode(params)}"
    data, _ = http_get_json(url, headers=headers, timeout=20, max_retries=2, stop_event=stop_event)
    if isinstance(data, dict) and data.get("id"):
        return data
    return None


# ---------------------------------------------------------------------------
# Load optional overrides/org-aliases.json
# ---------------------------------------------------------------------------


def load_org_config() -> Tuple[Dict[str, str], Set[str]]:
    org_aliases = dict(DEFAULT_ORG_ALIASES)
    repackers = set(DEFAULT_REPACKERS)
    if ORG_ALIASES_PATH.exists():
        try:
            with ORG_ALIASES_PATH.open("r", encoding="utf-8") as f:
                cfg = json.load(f)
            if isinstance(cfg.get("org_aliases"), dict):
                for k, v in cfg["org_aliases"].items():
                    if isinstance(k, str) and isinstance(v, str):
                        org_aliases[k.lower()] = v.lower()
            if isinstance(cfg.get("repackers"), list):
                for r in cfg["repackers"]:
                    if isinstance(r, str):
                        repackers.add(r.lower())
        except Exception as e:
            print(f"[warn] Could not parse {ORG_ALIASES_PATH}: {e}", file=sys.stderr)
    return org_aliases, repackers


# ---------------------------------------------------------------------------
# Metadata Extraction Helpers
# ---------------------------------------------------------------------------


def get_author_and_slug(repo_id: str) -> Tuple[str, str]:
    if "/" in repo_id:
        author, slug = repo_id.split("/", 1)
        return author, slug
    return "community", repo_id


def normalize_provider(raw_author: str, org_aliases: Dict[str, str]) -> str:
    low = raw_author.strip().lower()
    if low in org_aliases:
        return org_aliases[low]
    return re.sub(r"[^a-z0-9-]+", "-", low).strip("-") or "community"


def extract_base_models(raw: Dict[str, Any]) -> Tuple[List[str], Optional[str]]:
    """Returns (list_of_base_repo_ids, relation)."""
    bases: List[str] = []
    relation: Optional[str] = None

    bm = raw.get("baseModels")
    if isinstance(bm, dict):
        rel = bm.get("relation")
        if isinstance(rel, str):
            relation = rel.lower()
        models = bm.get("models")
        if isinstance(models, list):
            for entry in models:
                if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                    bases.append(entry["id"].strip())
                elif isinstance(entry, str):
                    bases.append(entry.strip())

    card = raw.get("cardData")
    if isinstance(card, dict):
        if not relation and isinstance(card.get("base_model_relation"), str):
            relation = card["base_model_relation"].lower()
        cbm = card.get("base_model")
        if isinstance(cbm, str) and cbm.strip():
            if cbm.strip() not in bases:
                bases.append(cbm.strip())
        elif isinstance(cbm, list):
            for item in cbm:
                if isinstance(item, str) and item.strip() and item.strip() not in bases:
                    bases.append(item.strip())

    # Also inspect tags like base_model:quantized:org/repo
    for tag in raw.get("tags") or []:
        if not isinstance(tag, str):
            continue
        if tag.startswith("base_model:quantized:"):
            relation = relation or "quantized"
            val = tag.split("base_model:quantized:", 1)[1].strip()
            if val and val not in bases:
                bases.append(val)
        elif tag.startswith("base_model:adapter:"):
            relation = relation or "adapter"
            val = tag.split("base_model:adapter:", 1)[1].strip()
            if val and val not in bases:
                bases.append(val)
        elif tag.startswith("base_model:"):
            parts = tag.split(":")
            if len(parts) == 2 and "/" in parts[1]:
                val = parts[1].strip()
                if val and val not in bases:
                    bases.append(val)

    # Filter valid org/repo strings
    clean_bases = [b for b in bases if "/" in b and not b.startswith("http")]
    return clean_bases, relation


FORMAT_REPACK_SUFFIX_RE = re.compile(
    r"(?:^|[-_.])("
    r"gguf|ggml|mlx|onnx|coreml|tflite|awq|gptq|exl2|exl3|"
    r"fp8|fp4|nvfp4|mxfp4|int4|int8|nf4|w4a16|w8a8|w8a16|"
    r"bnb[-_]?4bit|bnb[-_]?8bit|unsloth[-_]?bnb[-_]?4bit|"
    r"4bit|8bit|6bit|5bit|3bit|2bit|imatrix|"
    r"comfy|comfyui|single[-_]?file|webgpu|transformers\.?js|"
    r"openvino|tensorrt|ct2|ctranslate2|rkllm|ncnn|mnn|executorch|litert|"
    r"quantized|quant|q[2-8]_[0k](?:_[sml])?"
    r")(?:$|[-_.])",
    re.IGNORECASE,
)

UNCENSORED_REPACK_RE = re.compile(
    r"(?:^|[-_.])(abliterated|obliterated|uncensored|heretic|decensored|lorablated|refusal[-_]?removed|normpreserve)(?:$|[-_.])",
    re.IGNORECASE,
)

UNCENSORED_FLAG_RE = re.compile(
    r"(?:^|[-_./ ])(uncensored|abliterated|obliterated|heretic|decensored|nsfw|dolphin|erotica|refusal[-_]?removed)(?:$|[-_./ ])",
    re.IGNORECASE,
)


def detect_format(raw: Dict[str, Any]) -> str:
    repo_id = (raw.get("id") or "").lower()
    author, slug = get_author_and_slug(repo_id)
    lib = (raw.get("library_name") or "").lower()
    tags = {t.lower() for t in (raw.get("tags") or []) if isinstance(t, str)}

    if raw.get("gguf") or lib == "gguf" or "gguf" in tags or "gguf" in slug:
        return "gguf"
    if lib == "mlx" or "mlx" in tags or "mlx" in slug or author == "mlx-community":
        return "mlx"
    if "coreml" in tags or "coreml" in slug or author in ("argmaxinc", "coreml-community", "coreml-projects"):
        return "coreml"
    if (
        lib in ("onnx", "transformers.js")
        or "onnx" in tags
        or "onnx" in slug
        or author in ("onnx-community", "xenova", "onnxruntime")
    ):
        return "onnx"
    if (
        lib == "diffusion-single-file"
        or "comfy" in slug
        or "comfyui" in tags
        or author in ("comfy-org", "comfyanonymous", "kijai")
    ):
        return "comfyui"
    if "awq" in tags or re.search(r"(?:^|[-_.])awq(?:$|[-_.])", slug):
        return "awq"
    if "gptq" in tags or re.search(r"(?:^|[-_.])gptq(?:$|[-_.])", slug):
        return "gptq"
    if "exl2" in tags or "exl3" in tags or re.search(r"(?:^|[-_.])exl[23](?:$|[-_.])", slug):
        return "exl2"
    if "openvino" in tags or "openvino" in slug:
        return "openvino"
    if "tflite" in tags or "litert" in tags or "litert" in slug:
        return "tflite"
    if "ctranslate2" in tags or lib == "ctranslate2" or "faster-whisper" in slug:
        return "ctranslate2"
    if re.search(r"(?:^|[-_.])(fp8|nvfp4|fp4|mxfp4|int4|int8|bnb[-_]?4bit|w4a16|w8a8)(?:$|[-_.])", slug):
        if "fp8" in slug:
            return "fp8"
        if "fp4" in slug:
            return "fp4"
        return "quantized"
    if raw.get("safetensors") or "safetensors" in tags:
        return "safetensors"
    if "pytorch" in tags:
        return "pytorch"
    return "safetensors"


def detect_all_formats(raw: Dict[str, Any]) -> List[str]:
    formats: Set[str] = set()
    primary = detect_format(raw)
    formats.add(primary)
    tags = {t.lower() for t in (raw.get("tags") or []) if isinstance(t, str)}
    if raw.get("safetensors") or "safetensors" in tags:
        formats.add("safetensors")
    if raw.get("gguf") or "gguf" in tags:
        formats.add("gguf")
    if "onnx" in tags:
        formats.add("onnx")
    if "mlx" in tags:
        formats.add("mlx")
    if "coreml" in tags:
        formats.add("coreml")
    if "tflite" in tags:
        formats.add("tflite")
    if "awq" in tags:
        formats.add("awq")
    if "gptq" in tags:
        formats.add("gptq")
    if "openvino" in tags:
        formats.add("openvino")
    if "diffusers" in tags:
        formats.add("diffusers")
    if "pytorch" in tags:
        formats.add("pytorch")
    return sorted(formats)


def is_repack_repo(raw: Dict[str, Any], repackers: Set[str]) -> bool:
    repo_id = raw.get("id") or ""
    author, slug = get_author_and_slug(repo_id)
    author_l = author.lower()
    slug_l = slug.lower()
    bases, relation = extract_base_models(raw)

    if author_l in repackers:
        return True
    # Official creator repos with full safetensors and no format/uncensored suffix are canonical
    # (prevents false positives like sentence-transformers/all-MiniLM-L6-v2 with legacy quantized tag)
    if (
        author_l in OFFICIAL_CREATOR_ORGS
        and raw.get("safetensors")
        and not FORMAT_REPACK_SUFFIX_RE.search(slug_l)
        and not UNCENSORED_REPACK_RE.search(slug_l)
    ):
        return False
    if relation == "quantized":
        return True
    # Direct format suffix repack (e.g. Qwen/Qwen2.5-7B-Instruct-GGUF, Qwen/Qwen3-8B-AWQ,
    # black-forest-labs/flux-3-image-klein-comfy, nvidia/DeepSeek-R1-FP4)
    if FORMAT_REPACK_SUFFIX_RE.search(slug_l):
        # Keep Systran/faster-whisper-* as canonical CTranslate2 ASR models
        if author_l == "systran" and "faster-whisper" in slug_l:
            return False
        return True
    # Uncensored/abliterated repack when it explicitly references a base model
    if UNCENSORED_REPACK_RE.search(slug_l) and bases:
        return True
    if raw.get("gguf") and not raw.get("safetensors"):
        return True
    return False


STRIP_TOKENS = [
    r"unsloth[-_]?bnb[-_]?4bit",
    r"unsloth[-_]?dynamic",
    r"bnb[-_]?4bit",
    r"bnb[-_]?8bit",
    r"transformers\.?js",
    r"single[-_]?file",
    r"diffusion[-_]?single[-_]?file",
    r"refusal[-_]?removed",
    r"llama[-_]?cpp",
    r"gguf",
    r"ggml",
    r"mlx",
    r"onnx",
    r"coreml",
    r"tflite",
    r"litert",
    r"executorch",
    r"openvino",
    r"tensorrt",
    r"ctranslate2",
    r"ct2",
    r"webgpu",
    r"comfyui",
    r"comfy",
    r"diffusers",
    r"awq",
    r"gptq",
    r"exl3",
    r"exl2",
    r"nvfp4",
    r"mxfp4",
    r"fp8",
    r"fp4",
    r"bf16",
    r"fp16",
    r"f16",
    r"f32",
    r"int8",
    r"int4",
    r"nf4",
    r"w4a16",
    r"w8a8",
    r"w8a16",
    r"imatrix",
    r"dynamic",
    r"quantized",
    r"quant",
    r"abliterated",
    r"obliterated",
    r"uncensored",
    r"heretic",
    r"decensored",
    r"lorablated",
    r"normpreserve",
    r"4bit",
    r"8bit",
    r"6bit",
    r"5bit",
    r"3bit",
    r"2bit",
    r"q[2-8]_[0k](?:_[sml])?",
    r"hf",
]
STRIP_TOKEN_RE = re.compile(
    r"(?:^|[-_.])(?:" + "|".join(STRIP_TOKENS) + r")(?:$|[-_.])",
    re.IGNORECASE,
)


def normalize_base_slug(slug_or_repo: str) -> str:
    """Normalizes a model slug to a canonical comparison key for repack clustering."""
    s = slug_or_repo.split("/", 1)[-1].strip()
    # Strip bartowski / mradermacher style embedded author prefix like "TheDrummer_Artemis-..." or "OpenUncensored_Qwen4-..."
    if "_" in s:
        prefix, rest = s.split("_", 1)
        if (
            len(prefix) >= 2
            and len(rest) >= 3
            and not re.match(r"^(v\d|r\d|e\d|a\d|l\d|s\d|m2m|sd|wan|flux|rtdetr|segformer|whisper|wav|bigvgan)", prefix, re.I)
            and re.match(r"^[A-Za-z][A-Za-z0-9-]{1,28}$", prefix)
            and re.search(r"[A-Za-z]", rest)
            and "-" in rest
        ):
            # Only strip if prefix looks like a CamelCase or known HF org namespace (not model words like "stable_diffusion")
            if prefix.lower() not in {
                "stable", "depth", "segment", "grounding", "sentence", "all", "ms",
                "opus", "nllb", "musicgen", "whisper", "faster", "distil", "layoutlm",
                "florence", "bge", "e5", "gte", "jina", "nomic", "arctic", "llama",
                "qwen", "gemma", "deepseek", "mistral", "phi", "granite", "smollm",
                "sana", "pixart", "hunyuan", "cogvideo", "ltx", "trellis", "tripo",
            }:
                s = rest

    s = s.lower()
    # Iteratively strip format/quant/abliterated tokens
    for _ in range(5):
        new_s = STRIP_TOKEN_RE.sub("-", s)
        new_s = re.sub(r"[-_.]{2,}", "-", new_s).strip("-_.")
        if new_s == s:
            break
        s = new_s

    # Canonicalize spacing around version numbers: "wan-2.2" == "wan2.2", "qwen-2.5" == "qwen2.5", "flux.1" == "flux-1"
    s = s.replace("_", "-")
    s = re.sub(r"([a-z])-(\d)", r"\1\2", s)
    s = re.sub(r"\.(\d)", r".\1", s)
    s = re.sub(r"[^a-z0-9.]+", "-", s).strip("-.")
    return s


# ---------------------------------------------------------------------------
# Junk / LoRA / Mis-tagged 3D Filters
# ---------------------------------------------------------------------------

JUNK_NAME_RE = re.compile(
    r"(?:^|[-_/])(tiny-random|dummy|test-model|internal-testing|debug-model|checkpoint-\d+|my-awesome-model|my-model|trial-\d+)(?:$|[-_/])",
    re.IGNORECASE,
)

LORA_SIGNAL_RE = re.compile(
    r"(?:^|[-_.])(lora|lycoris|dora|locon|loha|textual[-_]?inversion|embedding[-_]?ti)(?:$|[-_.])",
    re.IGNORECASE,
)

LLM_ARCH_TYPES = {
    "llama", "qwen2", "qwen3", "qwen3_moe", "qwen4", "qwen4_moe", "mistral", "mixtral",
    "gemma", "gemma2", "gemma3", "gemma3_text", "gemma4", "deepseek_v2", "deepseek_v3",
    "deepseek_v32", "phi", "phi3", "gpt2", "gpt_neox", "falcon", "opt", "bloom", "mpt",
    "starcoder2", "granite", "olmo", "olmo2", "internlm2", "cohere", "cohere2", "chatglm",
    "glm", "glm4", "smollm3", "minicpm", "baichuan", "yi", "command", "mamba", "jamba",
}

POSITIVE_3D_RE = re.compile(
    r"(3d|mesh|trellis|tripo|hunyuan3d|sf3d|stable-fast-3d|instantmesh|shap-e|point-e|"
    r"zero123|wonder3d|lgm|craftsman|spar3d|rodin|partcrafter|direct3d|unique3d|step1x-3d|"
    r"hi3dgen|kiss3d|era3d|sv3d|v3d|cat3d|gaussian|splat|nerf|voxel|cad|octree|pointcloud|"
    r"mv-adapter|mvdream|syncdreamer|crm|one-2-3-45|openlrm|lrm|meshanything|edgerunner|"
    r"clay|cube3d|ultra3d|midi-3d|omniobject|obj|glb)",
    re.IGNORECASE,
)


def is_junk_or_mislabeled(raw: Dict[str, Any], source_pipeline_tag: Optional[str], flagship_set: Set[str]) -> bool:
    repo_id = raw.get("id") or ""
    if not repo_id or "/" not in repo_id:
        return True
    if raw.get("private") or raw.get("disabled"):
        return True

    repo_l = repo_id.lower()
    if repo_id in flagship_set or repo_l in flagship_set:
        return False

    author, slug = get_author_and_slug(repo_id)
    downloads = int(raw.get("downloads") or 0)
    likes = int(raw.get("likes") or 0)
    tags = {t.lower() for t in (raw.get("tags") or []) if isinstance(t, str)}
    pt = (raw.get("pipeline_tag") or source_pipeline_tag or "").lower()
    _, relation = extract_base_models(raw)
    cfg = raw.get("config") if isinstance(raw.get("config"), dict) else {}
    model_type = str(cfg.get("model_type") or "").lower()

    if JUNK_NAME_RE.search(repo_l):
        return True

    # Minimum activity threshold (relaxed slightly for rare 3D / doc-qa tags)
    if pt in ("text-to-3d", "image-to-3d", "document-question-answering", "audio-to-audio"):
        if downloads < 10 and likes < 3:
            return True
    else:
        if downloads < 50 and likes < 10:
            return True

    # Filter out PEFT / LoRA adapters (except ControlNet/IP-Adapter in image-to-image)
    is_adapter = (
        relation == "adapter"
        or "lora" in tags
        or "lycoris" in tags
        or "peft" in tags
        or bool(LORA_SIGNAL_RE.search(slug))
    )
    if is_adapter:
        if pt == "image-to-image" and any(k in slug.lower() for k in ("controlnet", "ip-adapter", "inpaint", "upscal")):
            pass
        else:
            return True

    # Filter out tokenizer-only / dataset-like repos
    if slug.lower().endswith("-tokenizer") or slug.lower() == "tokenizer":
        return True

    # STRICT 3D filter: reject mis-tagged GGUF LLMs in text-to-3d / image-to-3d!
    if pt in ("text-to-3d", "image-to-3d"):
        if raw.get("gguf") or "gguf" in tags or "gguf" in slug.lower():
            return True
        if "text-generation" in tags or "conversational" in tags:
            return True
        if model_type in LLM_ARCH_TYPES:
            return True
        if author.lower() in DEFAULT_REPACKERS and not POSITIVE_3D_RE.search(repo_l):
            return True
        if not POSITIVE_3D_RE.search(repo_l) and not any(POSITIVE_3D_RE.search(t) for t in tags):
            # Extra check: reject huge non-3D models that accidentally got tagged
            st_total = (raw.get("safetensors") or {}).get("total") or 0
            if st_total > 6_000_000_000 or likes < 15:
                return True

    return False


# ---------------------------------------------------------------------------
# Primary Category Classification & Overrides
# ---------------------------------------------------------------------------

PIPELINE_TO_CATEGORY: Dict[str, str] = {
    "text-generation": "llm",
    "image-text-to-text": "multimodal_vlm",
    "any-to-any": "multimodal_vlm",
    "text-to-image": "image_generation",
    "image-to-image": "image_editing",
    "text-to-video": "video_generation",
    "image-to-video": "video_generation",
    "text-to-speech": "audio_tts",
    "automatic-speech-recognition": "audio_stt",
    "text-to-audio": "audio_music",
    "audio-to-audio": "audio_realtime",
    "audio-classification": "audio_classification",
    "feature-extraction": "embeddings",
    "sentence-similarity": "embeddings",
    "text-ranking": "rerank",
    "translation": "translation",
    "image-to-text": "ocr_document",
    "document-question-answering": "ocr_document",
    "zero-shot-classification": "classification",
    "text-classification": "classification",
    "object-detection": "vision_detection",
    "image-segmentation": "vision_segmentation",
    "depth-estimation": "vision_depth",
    "text-to-3d": "model_3d",
    "image-to-3d": "model_3d",
}

RERANK_RE = re.compile(
    r"(rerank|cross[-_]?encoder|ms[-_]?marco[-_]?minilm|bge[-_]?reranker|jina[-_]?reranker|"
    r"gte[-_]?reranker|qwen.*reranker|mxbai[-_]?rerank|rankzephyr|rankvicuna|monot5|colbert)",
    re.IGNORECASE,
)

SAFETY_RE = re.compile(
    r"(llama[-_]?guard|shieldgemma|qwen.*guard|wildguard|polyguard|granite[-_]?guardian|"
    r"nemo[-_]?guard|prompt[-_]?guard|prompt[-_]?injection|deberta.*injection|"
    r"toxic|toxicity|hate[-_]?speech|moderation|guardrail|safety[-_]?classif|nsfw[-_]?text|"
    r"aegis[-_]?ai[-_]?content|harmbench|beaver[-_]?cost)",
    re.IGNORECASE,
)

OCR_RE = re.compile(
    r"(ocr|paddleocr|glm[-_]?ocr|got[-_]?ocr|deepseek[-_]?ocr|olmocr|dots\.?ocr|"
    r"chandra[-_]?ocr|nanonets[-_]?ocr|rolmocr|lightonocr|docling|smoldocling|"
    r"monkeyocr|surya|nougat|donut|trocr|layoutlm|pix2struct|texify|docvqa|table[-_]?transformer)",
    re.IGNORECASE,
)

CODING_RE = re.compile(
    r"(coder|codestral|starcoder|codellama|codegemma|devstral|deepseek[-_]?coder|"
    r"qwen.*coder|yi[-_]?coder|opencoder|granite.*code|magicoder|wizardcoder|"
    r"replit[-_]?code|sqlcoder|swe[-_]?agent|swe[-_]?smith|swe[-_]?bench|codegen|"
    r"codegeex|santacoder|octocoder|seed[-_]?coder|olympiccoder|kat[-_]?dev|codeqwen|"
    r"code[-_]?mill|phind[-_]?codellama|qwen.*code|artigenz[-_]?coder|nextcoder)",
    re.IGNORECASE,
)

REASONING_RE = re.compile(
    r"((?:^|[-_/])r1(?:$|[-_/])|deepseek[-_]?r1|qwq|qvq|thinking|reasoner|reasoning|"
    r"sky[-_]?t1|openthoughts|openr1|open[-_]?r1|marco[-_]?o1|phi[-_]?4[-_]?reasoning|"
    r"magistral|cogito|nemotron[-_]?ultra|seed[-_]?thinking|exaone[-_]?deep|hunyuan[-_]?t1|"
    r"glm[-_]?z1|kimi[-_]?k1|mimo[-_]?.*rl|lfm.*thinking|nemotron.*super|s1\.1|bespoke[-_]?stratos|"
    r"openmath|mathstral|qwen.*math|deepseek[-_]?math|prover)",
    re.IGNORECASE,
)

SEARCH_AGENT_RE = re.compile(
    r"(webagent|search[-_]?r1|deepresearch|deep[-_]?research|jan[-_]?nano|toolace|"
    r"xlam|functionary|gorilla[-_]?openfunctions|watt[-_]?tool|nexusraven|agentlm|"
    r"browser[-_]?use|os[-_]?atlas|ui[-_]?tars|showui|aguvis|computer[-_]?use)",
    re.IGNORECASE,
)

REALTIME_VOICE_RE = re.compile(
    r"(moshi|moshiko|ultravox|step[-_]?audio|freeze[-_]?omni|glm[-_]?4[-_]?voice|"
    r"vita[-_]?audio|minicpm[-_]?o|qwen.*omni|lfm.*audio|personaplex|spirit[-_]?lm|"
    r"speech[-_]?to[-_]?speech|voice[-_]?focus|deepfilternet|denoiser)",
    re.IGNORECASE,
)

TRANSLATION_LLM_RE = re.compile(
    r"(translategemma|towerinstruct|towerplus|alma[-_]\d+b|hunyuan[-_]?mt|seed[-_]?x|"
    r"madlad|nllb|opus[-_]?mt|m2m100|seamless[-_]?m4t)",
    re.IGNORECASE,
)

EMBEDDING_RE = re.compile(
    r"(embedding|embed[-_]?v\d|embed[-_]?text|bge[-_]?m3|bge[-_]?large|bge[-_]?base|bge[-_]?small|"
    r"e5[-_]?mistral|nv[-_]?embed|gte[-_]?qwen|arctic[-_]?embed|nomic[-_]?embed|jina[-_]?embed)",
    re.IGNORECASE,
)


def determine_primary_category(raw: Dict[str, Any], fallback_pt: Optional[str] = None) -> str:
    repo_id = raw.get("id") or ""
    repo_l = repo_id.lower()
    pt = (raw.get("pipeline_tag") or fallback_pt or "").lower()
    tags_str = " ".join(t for t in (raw.get("tags") or []) if isinstance(t, str))

    # Guard against missing pipeline_tag on search results (e.g. faster-whisper without pipeline_tag)
    if not pt:
        if any(k in repo_l for k in ("whisper", "parakeet", "canary-1b", "moonshine", "wav2vec", "sensevoice")):
            return "audio_stt"
        if any(k in repo_l for k in ("kokoro", "xtts", "f5-tts", "chatterbox", "orpheus", "parler-tts", "fish-speech")):
            return "audio_tts"
        if any(k in repo_l for k in ("ace-step", "musicgen", "audiogen", "stable-audio")):
            return "audio_music"
        if any(k in repo_l for k in ("trellis", "hunyuan3d", "triposr", "instantmesh", "stable-fast-3d")):
            return "model_3d"
        if any(k in repo_l for k in ("wan2", "ltx-video", "hunyuanvideo", "cogvideo", "mochi-1")):
            return "video_generation"
        if any(k in repo_l for k in ("flux.", "flux-", "stable-diffusion", "sdxl", "qwen-image")):
            return "image_generation"
        if any(k in repo_l for k in ("birefnet", "sam2", "segformer")):
            return "vision_segmentation"
        if "depth-anything" in repo_l:
            return "vision_depth"

    base_cat = PIPELINE_TO_CATEGORY.get(pt, "llm")

    # 1. Rerankers mis-tagged in text-classification / feature-extraction / sentence-similarity
    if base_cat in ("classification", "embeddings", "llm") and RERANK_RE.search(repo_id):
        return "rerank"

    # 2. Moderation & safety models in classification / llm
    if base_cat in ("classification", "llm", "multimodal_vlm") and SAFETY_RE.search(repo_id):
        return "moderation_safety"

    # 3. OCR VLMs in image-text-to-text or image-to-text
    if base_cat in ("multimodal_vlm", "ocr_document", "vision_detection") and OCR_RE.search(repo_id):
        return "ocr_document"

    # 4. Realtime voice / Omni speech-to-speech
    if base_cat in ("multimodal_vlm", "audio_realtime", "audio_tts", "llm") and REALTIME_VOICE_RE.search(repo_id):
        return "audio_realtime"

    # 5. Translation LLMs
    if base_cat in ("llm", "translation") and TRANSLATION_LLM_RE.search(repo_id):
        return "translation"

    # 6. Embeddings tagged under text-generation
    if base_cat == "llm" and EMBEDDING_RE.search(repo_id):
        return "embeddings"

    # 7. Search / Agent / Tool-calling specialized models
    if base_cat in ("llm", "multimodal_vlm") and SEARCH_AGENT_RE.search(repo_id):
        return "search_agent"

    # 8. Coding LLMs
    if base_cat == "llm" and CODING_RE.search(repo_id):
        return "coding"

    # 9. Reasoning / Thinking / Math LLMs
    if base_cat == "llm" and (REASONING_RE.search(repo_id) or "reasoning" in tags_str.lower()):
        return "reasoning"

    # 10. Music / Audio generation vs TTS sanity
    if pt == "text-to-audio" and any(k in repo_id.lower() for k in ("kokoro", "xtts", "piper", "f5-tts", "orpheus", "chatterbox")):
        return "audio_tts"

    # 11. Image editing / ControlNet in text-to-image
    if base_cat == "image_generation" and any(
        k in repo_id.lower() for k in ("controlnet", "inpaint", "kontext", "edit", "upscal", "instruct-pix2pix", "redux")
    ):
        return "image_editing"

    return base_cat if base_cat in CANONICAL_CATEGORIES else "llm"


# ---------------------------------------------------------------------------
# Parameter Estimation (NEVER blindly trust gguf.totalFileSize!)
# ---------------------------------------------------------------------------

MOE_TOTAL_ACTIVE_RE = re.compile(
    r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*b[-_ ]*a\s*(\d+(?:\.\d+)?)\s*(b|m)(?![a-z0-9])",
    re.IGNORECASE,
)
MOE_NXMB_RE = re.compile(
    r"(?<![a-z0-9])(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*b(?![a-z0-9])",
    re.IGNORECASE,
)
GEMMA_E_RE = re.compile(r"[-_ ]e(\d+(?:\.\d+)?)b(?![a-z0-9])", re.IGNORECASE)
PARAM_T_RE = re.compile(r"(?<![a-z0-9])([12](?:\.\d+)?)\s*t(?![a-z0-9])", re.IGNORECASE)
PARAM_B_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*b(?![a-z0-9])", re.IGNORECASE)
PARAM_M_RE = re.compile(r"(?<![a-z0-9])(\d{2,4}(?:\.\d+)?)\s*m(?![a-z0-9])", re.IGNORECASE)


def estimate_params(
    raw: Dict[str, Any],
    category: str,
) -> Tuple[float, Optional[float], bool]:
    """
    Returns (params_total_b, params_active_b, is_moe).
    Priority:
      1. Explicit MoE / known flagship lookup & safetensors.total
      2. Regex on model ID (35B-A3B, 8x7B, 70B, 1.5B, 82M, 300M)
      3. Known model family size lookup
      4. Category median fallback
    NEVER trusts gguf.totalFileSize blindly!
    """
    repo_id = raw.get("id") or ""
    repo_l = repo_id.lower()
    _, slug = get_author_and_slug(repo_id)
    slug_l = slug.lower()
    cfg = raw.get("config") if isinstance(raw.get("config"), dict) else {}
    archs = " ".join(str(a) for a in (cfg.get("architectures") or []))

    # Detect MoE from config or name
    is_moe = False
    if cfg.get("num_experts_per_tok") or cfg.get("num_local_experts") or cfg.get("n_routed_experts"):
        is_moe = True
    if re.search(r"(moe|mixtral|deepseekv[23]|qwen\d+moe|olmoe|jamba|dbrx)", archs, re.I):
        is_moe = True
    if re.search(r"[-_ ]moe(?:$|[-_ ])", slug_l):
        is_moe = True

    # 1. Exact safetensors.total (if valid)
    st_total_b: Optional[float] = None
    st = raw.get("safetensors")
    if isinstance(st, dict):
        st_total = st.get("total")
        if isinstance(st_total, (int, float)) and 1_000_000 <= st_total <= 3_000_000_000_000:
            st_total_b = round(st_total / 1e9, 3 if st_total < 1e9 else 2)

    # 2. Check explicit MoE patterns in slug (e.g. 35B-A3B, 235B-A22B, 8x7B)
    moe_match = MOE_TOTAL_ACTIVE_RE.search(slug_l)
    if moe_match:
        tot = float(moe_match.group(1))
        act = float(moe_match.group(2))
        unit = moe_match.group(3).lower()
        if unit == "m":
            act = round(act / 1000.0, 3)
        if 0.5 <= tot <= 2000 and 0.1 <= act < tot:
            final_tot = st_total_b if (st_total_b and st_total_b >= tot * 0.7) else round(tot, 2)
            return final_tot, round(act, 3 if act < 1 else 2), True

    nxm_match = MOE_NXMB_RE.search(slug_l)
    if nxm_match:
        n_exp = int(nxm_match.group(1))
        size_b = float(nxm_match.group(2))
        if 2 <= n_exp <= 64 and 0.5 <= size_b <= 100:
            est_tot = round(n_exp * size_b * 0.84, 1)
            est_act = round(min(est_tot, size_b * 1.85), 1)
            final_tot = st_total_b if st_total_b else est_tot
            return final_tot, est_act, True

    # Gemma 4 E2B / E4B effective active params
    gemma_e = GEMMA_E_RE.search(slug_l)
    if gemma_e and "gemma" in slug_l:
        eff_b = float(gemma_e.group(1))
        if st_total_b and st_total_b > eff_b:
            return st_total_b, eff_b, False
        return eff_b, None, False

    # Check known flagship lookup (especially for MoE active params!)
    known_hit: Optional[Tuple[float, Optional[float], bool]] = None
    for pat, vals in KNOWN_MODEL_PARAMS:
        if re.search(pat, repo_l, re.IGNORECASE):
            known_hit = vals
            break

    if known_hit:
        k_tot, k_act, k_moe = known_hit
        final_tot = st_total_b if st_total_b else k_tot
        if k_act is not None and k_act >= final_tot:
            return final_tot, None, False
        is_moe = is_moe or k_moe
        return final_tot, k_act, is_moe

    # If safetensors.total was present, return it now!
    if st_total_b is not None:
        active_b = round(st_total_b * 0.18, 2) if (is_moe and st_total_b >= 8.0) else None
        return st_total_b, active_b, is_moe

    # 3. Regex on slug for B / M / T sizes (avoid matching things like 1024px, 4bit, etc.)
    cleaned_slug = re.sub(r"\b\d+bit\b", "", slug_l)
    cleaned_slug = re.sub(r"\b\d+(?:px|khz|hz|fps|ms|gb|mb|kb|db|k)\b", "", cleaned_slug)

    # Check explicit T (1T, 1.5T) only for large LLMs
    if category in ("llm", "reasoning", "coding", "multimodal_vlm"):
        m_t = PARAM_T_RE.search(cleaned_slug)
        if m_t:
            val = float(m_t.group(1))
            if 1.0 <= val <= 2.5 and "t5" not in cleaned_slug and "t2v" not in cleaned_slug and "t2i" not in cleaned_slug:
                tot = round(val * 1000.0, 1)
                return tot, (round(tot * 0.05, 1) if is_moe else None), is_moe

    # Check explicit B (e.g. 70B, 32B, 14B, 7B, 3.8B, 1.5B, 0.5B)
    b_matches = [float(x) for x in PARAM_B_RE.findall(cleaned_slug)]
    valid_b = [v for v in b_matches if 0.1 <= v <= 1200.0]
    if valid_b:
        tot = round(max(valid_b), 2)
        active_b = round(tot * 0.18, 2) if (is_moe and tot >= 8.0) else None
        return tot, active_b, is_moe

    # Check explicit M (e.g. 82M, 300M, 600M, 135M, 1600M)
    m_matches = [float(x) for x in PARAM_M_RE.findall(cleaned_slug)]
    valid_m = [v for v in m_matches if 10.0 <= v <= 3000.0 and v not in (100.0, 200.0) or v in (22.0, 33.0, 66.0, 82.0, 110.0, 135.0, 270.0, 300.0, 350.0, 360.0, 418.0, 500.0, 600.0, 1600.0)]
    # Guard against m2m100 / nllb-200 false positives (those are already matched in KNOWN_MODEL_PARAMS)
    if valid_m:
        tot = round(max(valid_m) / 1000.0, 3)
        return tot, None, is_moe

    # 4. Category median fallback
    median = CATEGORY_MEDIAN_PARAMS.get(category, 1.0)
    if category == "moderation_safety" and any(k in repo_l for k in ("llama", "gemma", "qwen", "granite", "mistral")):
        median = 7.0
    return median, (round(median * 0.2, 2) if is_moe else None), is_moe


# ---------------------------------------------------------------------------
# 5 Category-Aware +- Hardware Estimation Formulas
# ---------------------------------------------------------------------------

MAC_RAM_STEPS = [8, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512]


def snap_mac_ram(needed_gb: float) -> int:
    for step in MAC_RAM_STEPS:
        if needed_gb <= step * 0.78:
            return step
    return 512


def vram_to_tier(min_vram_gb: float, cpu_friendly_eligible: bool) -> str:
    if cpu_friendly_eligible and min_vram_gb <= 4.0:
        return "cpu_friendly"
    if min_vram_gb <= 6.0:
        return "gpu_4_6gb"
    if min_vram_gb <= 12.0:
        return "gpu_8_12gb"
    if min_vram_gb <= 16.0:
        return "gpu_16gb"
    if min_vram_gb <= 24.5:
        return "gpu_24gb"
    if min_vram_gb <= 48.0:
        return "gpu_32_48gb"
    return "server_80gb_plus"


def estimate_hardware(
    category: str,
    params_total_b: float,
    params_active_b: Optional[float],
    is_moe: bool,
    architecture: str,
) -> Dict[str, Any]:
    p = max(0.01, float(params_total_b))
    a = float(params_active_b) if params_active_b else p

    # Formula 1: LLM / VLM / Reasoning / Coding / Search Agent / LLM-based Moderation
    if category in ("llm", "reasoning", "coding", "multimodal_vlm", "search_agent") or (
        category == "moderation_safety" and architecture != "encoder" and p >= 1.5
    ):
        is_vlm = category == "multimodal_vlm"
        kv_overhead = (0.6 if p <= 2.0 else 0.9 if p <= 4.5 else 1.2 if p <= 14.0 else 2.0 if p <= 40.0 else 4.0)
        if is_vlm:
            kv_overhead += 0.35 if p <= 2.5 else 1.0

        fp16_vram = round(p * 2.05 + kv_overhead * 1.25, 1)
        q8_vram = round(p * 1.08 + kv_overhead, 1)
        q4_vram = round(p * 0.58 + kv_overhead, 1)
        iq4_vram = round(p * 0.50 + kv_overhead * 0.9, 1)

        moe_offload = bool(is_moe and p >= 12.0 and a <= p * 0.5)
        min_vram = round(max(0.5, iq4_vram), 1)
        rec_vram = round(max(min_vram + 1.0, q8_vram if p <= 14.0 else q4_vram * 1.25), 1)
        min_ram = round(max(4.0, q4_vram * 1.35 + 2.0), 1)
        disk_gb = round(max(0.25, p * 0.62), 1)
        cpu_runnable = (p <= 9.0) or (moe_offload and a <= 6.0 and p <= 45.0)
        mac_ram = snap_mac_ram(q4_vram * 1.3 + 2.0)
        tier = vram_to_tier(min_vram, cpu_friendly_eligible=(p <= 3.5 and min_vram <= 3.5))

        return {
            "runnable_locally": True,
            "tier": tier,
            "min_vram_gb": min_vram,
            "recommended_vram_gb": rec_vram,
            "min_ram_gb": min_ram,
            "disk_gb": disk_gb,
            "cpu_runnable": cpu_runnable,
            "apple_silicon_ram_gb": mac_ram,
            "moe_cpu_offload_friendly": moe_offload,
            "quantizations": {
                "fp16_vram_gb": fp16_vram,
                "q8_vram_gb": q8_vram,
                "q4_vram_gb": q4_vram,
                "iq4_vram_gb": iq4_vram,
            },
        }

    # Formula 3: Video Diffusion (temporal attention + 3D VAE frame buffers)
    if category == "video_generation":
        temporal_overhead = 3.5 if p <= 3.0 else (5.5 if p <= 8.5 else 8.0)
        fp16_vram = round(p * 2.15 + temporal_overhead * 1.5, 1)
        q8_vram = round(p * 1.15 + temporal_overhead * 1.15, 1)
        q4_vram = round(p * 0.65 + temporal_overhead, 1)
        iq4_vram = round(p * 0.58 + temporal_overhead * 0.9, 1)

        min_vram = round(max(6.0 if p < 1.5 else 6.5, q4_vram), 1)
        rec_vram = round(max(min_vram + 4.0, q8_vram), 1)
        min_ram = round(max(16.0, rec_vram * 1.5 + 8.0), 1)
        disk_gb = round(max(2.0, p * 1.15 + 2.0), 1)
        mac_ram = snap_mac_ram(rec_vram * 1.4 + 8.0)
        moe_offload = bool(is_moe)
        tier = vram_to_tier(min_vram, cpu_friendly_eligible=False)

        return {
            "runnable_locally": True,
            "tier": tier,
            "min_vram_gb": min_vram,
            "recommended_vram_gb": rec_vram,
            "min_ram_gb": min_ram,
            "disk_gb": disk_gb,
            "cpu_runnable": False,
            "apple_silicon_ram_gb": mac_ram,
            "moe_cpu_offload_friendly": moe_offload,
            "quantizations": {
                "fp16_vram_gb": fp16_vram,
                "q8_vram_gb": q8_vram,
                "q4_vram_gb": q4_vram,
                "iq4_vram_gb": iq4_vram,
            },
        }

    # Formula 2: Image Diffusion + Text Encoders + 3D Generation
    if category in ("image_generation", "image_editing", "model_3d"):
        enc_overhead = 1.4 if p <= 1.5 else (2.6 if p <= 5.0 else 3.8)
        fp16_vram = round(p * 2.1 + enc_overhead * 1.35, 1)
        q8_vram = round(p * 1.15 + enc_overhead, 1)
        q4_vram = round(p * 0.65 + enc_overhead * 0.9, 1)
        iq4_vram = round(p * 0.58 + enc_overhead * 0.85, 1) if p >= 4.0 else None

        min_vram = round(max(2.0, q4_vram if p >= 2.0 else fp16_vram * 0.72), 1)
        rec_vram = round(max(min_vram + 2.0, q8_vram if p >= 6.0 else fp16_vram), 1)
        min_ram = round(max(8.0, rec_vram * 1.4 + 4.0), 1)
        disk_gb = round(max(1.0, p * 1.15 + 1.0), 1)
        cpu_runnable = p <= 0.6
        mac_ram = snap_mac_ram(rec_vram * 1.35 + 4.0)
        tier = vram_to_tier(min_vram, cpu_friendly_eligible=(p <= 0.5 and min_vram <= 3.5))

        return {
            "runnable_locally": True,
            "tier": tier,
            "min_vram_gb": min_vram,
            "recommended_vram_gb": rec_vram,
            "min_ram_gb": min_ram,
            "disk_gb": disk_gb,
            "cpu_runnable": cpu_runnable,
            "apple_silicon_ram_gb": mac_ram,
            "moe_cpu_offload_friendly": False,
            "quantizations": {
                "fp16_vram_gb": fp16_vram,
                "q8_vram_gb": q8_vram,
                "q4_vram_gb": q4_vram,
                "iq4_vram_gb": iq4_vram,
            },
        }

    # Formula 4: Audio / TTS / STT / Music / Audio Classification
    if category in ("audio_tts", "audio_stt", "audio_music", "audio_realtime", "audio_classification"):
        overhead = 0.25 if p <= 0.5 else (0.7 if p <= 2.0 else 1.5)
        fp16_vram = round(max(0.2, p * 2.1 + overhead), 1)
        q8_vram = round(max(0.2, p * 1.1 + overhead * 0.8), 1)
        q4_vram = round(max(0.15, p * 0.6 + overhead * 0.7), 1) if p >= 0.5 else None

        min_vram = round(max(0.2, q8_vram if p <= 1.8 else (q4_vram or q8_vram)), 1)
        rec_vram = round(max(min_vram + 0.5, fp16_vram), 1)
        min_ram = round(max(2.0 if p <= 0.3 else 4.0, rec_vram * 1.5 + 1.5), 1)
        disk_gb = round(max(0.08, p * 2.0 if p <= 0.5 else p * 1.15), 1)
        cpu_runnable = p <= 1.8
        mac_ram = snap_mac_ram(min_ram)
        tier = vram_to_tier(min_vram, cpu_friendly_eligible=(p <= 1.8 and min_vram <= 3.5))

        return {
            "runnable_locally": True,
            "tier": tier,
            "min_vram_gb": min_vram,
            "recommended_vram_gb": rec_vram,
            "min_ram_gb": min_ram,
            "disk_gb": disk_gb,
            "cpu_runnable": cpu_runnable,
            "apple_silicon_ram_gb": mac_ram,
            "moe_cpu_offload_friendly": False,
            "quantizations": {
                "fp16_vram_gb": fp16_vram,
                "q8_vram_gb": q8_vram,
                "q4_vram_gb": q4_vram,
                "iq4_vram_gb": None,
            },
        }

    # Formula 5: Encoders / Embeddings / Rerankers / Translators / OCR / Classifiers / Vision
    overhead = 0.25 if p <= 0.6 else (0.7 if p <= 2.5 else 1.4)
    fp16_vram = round(max(0.15, p * 2.1 + overhead), 1)
    q8_vram = round(max(0.15, p * 1.1 + overhead * 0.8), 1)
    q4_vram = round(max(0.15, p * 0.6 + overhead * 0.7), 1) if p >= 1.5 else None

    min_vram = round(max(0.2, q8_vram if p <= 2.5 else (q4_vram or q8_vram)), 1)
    rec_vram = round(max(min_vram + 0.5, fp16_vram), 1)
    min_ram = round(max(2.0 if p <= 0.4 else 4.0, rec_vram * 1.5 + 1.0), 1)
    disk_gb = round(max(0.05, p * 2.0 if p <= 0.8 else p * 1.1), 1)
    cpu_runnable = p <= 2.5
    mac_ram = snap_mac_ram(min_ram)
    tier = vram_to_tier(min_vram, cpu_friendly_eligible=(p <= 2.5 and min_vram <= 3.5))

    return {
        "runnable_locally": True,
        "tier": tier,
        "min_vram_gb": min_vram,
        "recommended_vram_gb": rec_vram,
        "min_ram_gb": min_ram,
        "disk_gb": disk_gb,
        "cpu_runnable": cpu_runnable,
        "apple_silicon_ram_gb": mac_ram,
        "moe_cpu_offload_friendly": False,
        "quantizations": {
            "fp16_vram_gb": fp16_vram,
            "q8_vram_gb": q8_vram,
            "q4_vram_gb": q4_vram,
            "iq4_vram_gb": None,
        },
    }


# ---------------------------------------------------------------------------
# License, Architecture, Modalities, Capabilities, Context, Tasks, Name
# ---------------------------------------------------------------------------

PERMISSIVE_LICENSES = {
    "apache-2.0", "mit", "bsd", "bsd-2-clause", "bsd-3-clause", "bsd-3-clause-clear",
    "isc", "unlicense", "cc0-1.0", "wtfpl", "zlib", "mpl-2.0", "0bsd", "cc-by-4.0",
    "cc-by-3.0", "cc-by-sa-4.0", "odc-by", "cdla-permissive-1.0", "cdla-permissive-2.0",
    "afl-3.0", "artistic-2.0", "epl-2.0", "ncsa", "postgresql",
}

COPYLEFT_LICENSES = {
    "gpl", "gpl-2.0", "gpl-3.0", "agpl-3.0", "lgpl", "lgpl-2.1", "lgpl-3.0",
    "lgpl-lr", "eupl-1.1", "eupl-1.2",
}

NON_COMMERCIAL_KEYWORDS = (
    "cc-by-nc", "non-commercial", "noncommercial", "nc-", "flux-1-dev",
    "research-only", "qwen-research", "academic", "cc-by-nd", "coqui-public-model",
    "stabilityai-non-commercial", "deepfloyd",
)

CUSTOM_COMMERCIAL_KEYWORDS = (
    "llama", "gemma", "qwen", "openrail", "deepseek", "mistral", "nvidia",
    "stability", "yi", "falcon", "glm", "baichuan", "internlm", "tongyi",
    "tii", "bigscience", "creativeml", "rail", "community", "mrl", "nsl", "tongyi",
    "hunyuan", "stepfun", "minimax", "ltx", "bfl",
)


def parse_license(raw: Dict[str, Any]) -> Dict[str, Any]:
    card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
    lic_raw = card.get("license")
    lic_name = card.get("license_name")

    if isinstance(lic_raw, list) and lic_raw:
        lic_raw = lic_raw[0]
    if not isinstance(lic_raw, str):
        lic_raw = None

    if not lic_raw:
        for tag in raw.get("tags") or []:
            if isinstance(tag, str) and tag.startswith("license:"):
                lic_raw = tag.split("license:", 1)[1].strip()
                break

    effective = (lic_name if isinstance(lic_name, str) and lic_name.strip() else None) or lic_raw
    if not effective or effective.lower() in ("unknown", "none"):
        return {"name": "Unknown", "group": "unknown", "commercial_use": False}

    eff_l = effective.strip().lower()
    raw_l = (lic_raw or "").strip().lower()

    # Format display name nicely
    display_map = {
        "apache-2.0": "Apache-2.0",
        "mit": "MIT",
        "bsd-3-clause": "BSD-3-Clause",
        "bsd-2-clause": "BSD-2-Clause",
        "cc-by-4.0": "CC-BY-4.0",
        "cc-by-nc-4.0": "CC-BY-NC-4.0",
        "cc-by-nc-sa-4.0": "CC-BY-NC-SA-4.0",
        "cc0-1.0": "CC0-1.0",
        "gpl-3.0": "GPL-3.0",
        "agpl-3.0": "AGPL-3.0",
        "lgpl-3.0": "LGPL-3.0",
        "mpl-2.0": "MPL-2.0",
        "llama3.1": "Llama-3.1",
        "llama3.2": "Llama-3.2",
        "llama3.3": "Llama-3.3",
        "llama3": "Llama-3",
        "llama4": "Llama-4",
        "llama2": "Llama-2",
        "gemma": "Gemma",
        "other": "Custom Open-Weight",
    }
    display = display_map.get(eff_l, effective.strip()[:48])

    if raw_l in PERMISSIVE_LICENSES or eff_l in PERMISSIVE_LICENSES:
        return {"name": display, "group": "permissive_oss", "commercial_use": True}
    if raw_l in COPYLEFT_LICENSES or eff_l in COPYLEFT_LICENSES:
        return {"name": display, "group": "copyleft_oss", "commercial_use": True}
    if any(k in eff_l or k in raw_l for k in NON_COMMERCIAL_KEYWORDS):
        return {"name": display, "group": "non_commercial", "commercial_use": False}
    if any(k in eff_l or k in raw_l for k in CUSTOM_COMMERCIAL_KEYWORDS):
        return {"name": display, "group": "custom_open_weight", "commercial_use": True}
    if raw_l == "other" or eff_l == "other":
        # Check repo name for known non-commercial licenses (e.g. FLUX.1-dev)
        rid = (raw.get("id") or "").lower()
        if "flux.1-dev" in rid or "flux-1-dev" in rid or "flux.1-kontext-dev" in rid:
            return {"name": "FLUX.1-dev Non-Commercial", "group": "non_commercial", "commercial_use": False}
        return {"name": display, "group": "custom_open_weight", "commercial_use": True}
    return {"name": display, "group": "custom_open_weight", "commercial_use": True}


def detect_architecture(raw: Dict[str, Any], category: str, is_moe: bool) -> str:
    if is_moe:
        return "moe"
    repo_l = (raw.get("id") or "").lower()
    cfg = raw.get("config") if isinstance(raw.get("config"), dict) else {}
    model_type = str(cfg.get("model_type") or "").lower()
    archs = " ".join(str(a) for a in (cfg.get("architectures") or [])).lower()
    tags = {t.lower() for t in (raw.get("tags") or []) if isinstance(t, str)}

    if model_type == "whisper" or "whisper" in repo_l:
        return "whisper"
    if any(k in repo_l for k in ("kokoro", "piper", "vits", "mms-tts", "styletts")):
        return "vits"
    if any(
        k in repo_l
        for k in (
            "flux", "sd-3", "sd3", "stable-diffusion-3", "pixart", "sana", "auraflow",
            "wan2", "wan-2", "ltx-video", "hunyuanvideo", "cogvideo", "mochi",
            "qwen-image", "hidream", "lumina", "ace-step", "trellis", "hunyuan3d",
            "krea", "z-image",
        )
    ):
        return "diffusion_transformer"
    if (
        "diffusers" in tags
        or category in ("image_generation", "image_editing", "video_generation")
        or any(k in repo_l for k in ("stable-diffusion", "sdxl", "kandinsky", "kolors", "controlnet", "animatediff", "svd", "marigold", "audioldm"))
    ):
        return "diffusion"
    if (
        any(k in model_type or k in archs for k in ("bert", "roberta", "deberta", "electra", "modernbert", "xlm-roberta", "vit", "swin", "dinov2", "segformer", "detr", "clip", "siglip", "clap", "ast", "wav2vec2", "wavlm", "hubert", "convnext", "resnet", "mask2former", "depth_anything"))
        or category in ("vision_detection", "vision_segmentation", "vision_depth", "audio_classification")
    ):
        return "encoder"
    if category in ("embeddings", "rerank", "classification"):
        if any(k in repo_l for k in ("qwen", "llama", "mistral", "gemma", "e5-mistral", "nv-embed", "llm")):
            return "transformer"
        return "encoder"
    if category in ("llm", "reasoning", "coding", "multimodal_vlm", "translation", "ocr_document", "moderation_safety", "search_agent", "audio_realtime", "audio_tts", "audio_music", "audio_stt"):
        return "transformer"
    return "other"


def detect_family(repo_id: str) -> str:
    low = repo_id.lower()
    for pat, fam in FAMILY_PATTERNS:
        if re.search(pat, low, re.IGNORECASE):
            return fam
    _, slug = get_author_and_slug(repo_id)
    first_tok = re.split(r"[-_./ ]+", slug.lower())[0]
    first_tok = re.sub(r"[^a-z0-9]+", "", first_tok)
    return first_tok[:24] if len(first_tok) >= 2 else "other"


def infer_context_length(raw: Dict[str, Any], category: str, harvested_ctx: Optional[int]) -> Optional[int]:
    if harvested_ctx and 128 <= harvested_ctx <= 10_000_000:
        return int(harvested_ctx)

    gguf = raw.get("gguf")
    if isinstance(gguf, dict):
        ctx = gguf.get("context_length")
        if isinstance(ctx, (int, float)) and 128 <= ctx <= 10_000_000:
            return int(ctx)

    if category in (
        "image_generation", "image_editing", "video_generation", "vision_detection",
        "vision_segmentation", "vision_depth", "model_3d", "audio_classification",
    ):
        return None

    low = (raw.get("id") or "").lower()
    rules: List[Tuple[str, int]] = [
        (r"llama[-_ ]?4", 1048576),
        (r"qwen4|qwen[-_ ]?4", 262144),
        (r"gemma[-_ ]?4", 262144),
        (r"qwen3\.5|qwen[-_ ]?3\.5", 262144),
        (r"qwen3[-_ ]?(embedding|reranker)", 32768),
        (r"qwen3|qwen[-_ ]?3|qwq", 131072),
        (r"qwen2\.5|qwen[-_ ]?2\.5", 131072),
        (r"qwen2|qwen[-_ ]?2", 32768),
        (r"llama[-_ ]?3\.[123]", 131072),
        (r"llama[-_ ]?3(?!\.)", 8192),
        (r"llama[-_ ]?2", 4096),
        (r"deepseek[-_ ]?(v3|r1|v2|coder[-_ ]?v2)", 131072),
        (r"gemma[-_ ]?3[-_ ]?1b", 32768),
        (r"gemma[-_ ]?3", 131072),
        (r"gemma[-_ ]?2|shieldgemma|codegemma|gemma", 8192),
        (r"mistral[-_ ]?(small[-_ ]?3|large|nemo)|ministral|devstral|codestral|pixtral|magistral", 131072),
        (r"mistral[-_ ]?7b|mixtral", 32768),
        (r"phi[-_ ]?4[-_ ]?(mini|multimodal)", 131072),
        (r"phi[-_ ]?4", 16384),
        (r"phi[-_ ]?3", 131072),
        (r"glm[-_ ]?4|kimi[-_ ]?k2|granite[-_ ]?[34]|command[-_ ]?r|minimax[-_ ]?m1", 131072),
        (r"smollm3", 65536),
        (r"smollm2|smollm", 8192),
        (r"minicpm|internlm|gte[-_ ]?qwen", 32768),
        (r"olmo|yi[-_ ]?1\.5", 4096),
        (r"tinyllama", 2048),
        (r"gpt[-_ ]?oss", 131072),
        (r"gpt2", 1024),
        (r"bge[-_ ]?m3|bge[-_ ]?reranker[-_ ]?v2[-_ ]?m3|nomic[-_ ]?embed|jina[-_ ]?embed|modernbert", 8192),
        (r"arctic[-_ ]?embed|jina[-_ ]?reranker", 8192),
        (r"bge[-_ ]?(small|base|large)|e5[-_ ]|deberta|roberta|bert|distilbert|opus[-_ ]?mt|t5", 512),
        (r"minilm", 256),
        (r"bart|nllb|m2m100", 1024),
    ]
    for pat, ctx in rules:
        if re.search(pat, low, re.IGNORECASE):
            return ctx
    return None


def infer_modalities(category: str, raw: Dict[str, Any]) -> Dict[str, List[str]]:
    pt = (raw.get("pipeline_tag") or "").lower()
    low = (raw.get("id") or "").lower()

    if category == "llm":
        return {"input": ["text"], "output": ["text"]}
    if category == "reasoning":
        return {"input": ["text"], "output": ["text"]}
    if category == "coding":
        return {"input": ["text", "code"], "output": ["text", "code"]}
    if category == "multimodal_vlm":
        inp = ["text", "image"]
        out = ["text"]
        if pt == "any-to-any" or any(k in low for k in ("gemma-4", "omni", "minicpm-o", "phi-4-multimodal")):
            inp.extend(["audio", "video"])
        elif any(k in low for k in ("qwen2-vl", "qwen2.5-vl", "qwen3-vl", "qwen4", "internvl", "llava-video", "videollama", "minicpm-v")):
            inp.append("video")
        return {"input": inp, "output": out}
    if category == "image_generation":
        return {"input": ["text"], "output": ["image"]}
    if category == "image_editing":
        return {"input": ["text", "image"], "output": ["image"]}
    if category == "video_generation":
        inp = ["text", "image"] if (pt == "image-to-video" or "i2v" in low or "ti2v" in low) else ["text"]
        return {"input": inp, "output": ["video"]}
    if category == "audio_tts":
        return {"input": ["text"], "output": ["audio"]}
    if category == "audio_stt":
        return {"input": ["audio"], "output": ["text"]}
    if category == "audio_music":
        return {"input": ["text"], "output": ["audio"]}
    if category == "audio_realtime":
        inp = ["audio", "text"]
        if any(k in low for k in ("omni", "minicpm-o")):
            inp.append("image")
        return {"input": inp, "output": ["audio", "text"]}
    if category == "audio_classification":
        return {"input": ["audio"], "output": ["label"]}
    if category == "embeddings":
        inp = ["text", "image"] if any(k in low for k in ("clip", "siglip", "vl-embed", "colpali", "colqwen")) else ["text"]
        return {"input": inp, "output": ["embedding"]}
    if category == "rerank":
        return {"input": ["text"], "output": ["label"]}
    if category == "translation":
        inp = ["text", "audio"] if "seamless" in low else ["text"]
        out = ["text", "audio"] if "seamless" in low else ["text"]
        return {"input": inp, "output": out}
    if category == "ocr_document":
        return {"input": ["image", "file"], "output": ["text"]}
    if category == "classification":
        return {"input": ["text"], "output": ["label"]}
    if category == "vision_detection":
        return {"input": ["image"], "output": ["bbox", "label"]}
    if category == "vision_segmentation":
        return {"input": ["image"], "output": ["mask"]}
    if category == "vision_depth":
        return {"input": ["image"], "output": ["depth"]}
    if category == "model_3d":
        inp = ["image"] if pt == "image-to-3d" else ["text", "image"]
        return {"input": inp, "output": ["3d"]}
    if category == "moderation_safety":
        return {"input": ["text"], "output": ["label"]}
    if category == "search_agent":
        return {"input": ["text"], "output": ["text"]}
    return {"input": ["text"], "output": ["text"]}


def infer_capabilities(
    category: str,
    modalities: Dict[str, List[str]],
    raw: Dict[str, Any],
    params_total_b: float,
) -> Dict[str, bool]:
    low = (raw.get("id") or "").lower()
    cfg = raw.get("config") if isinstance(raw.get("config"), dict) else {}
    tok_cfg = cfg.get("tokenizer_config") if isinstance(cfg.get("tokenizer_config"), dict) else {}
    chat_tpl = str(
        tok_cfg.get("chat_template")
        or cfg.get("chat_template_jinja")
        or (raw.get("gguf") or {}).get("chat_template")
        or ""
    ).lower()
    tags = {t.lower() for t in (raw.get("tags") or []) if isinstance(t, str)}

    reasoning = (
        category == "reasoning"
        or "<think>" in chat_tpl
        or "enable_thinking" in chat_tpl
        or "channel>thought" in chat_tpl
        or bool(REASONING_RE.search(low))
        or any(k in low for k in ("qwen3", "qwen4", "gemma-4", "deepseek-v3.2", "glm-4.5"))
    )

    tool_use = (
        category == "search_agent"
        or "tool_call" in chat_tpl
        or "function_call" in chat_tpl
        or "tools" in chat_tpl
        or "function-calling" in tags
        or "tool-use" in tags
        or (
            category in ("llm", "reasoning", "coding", "multimodal_vlm")
            and any(
                k in low
                for k in (
                    "qwen2.5", "qwen3", "qwen4", "llama-3.1", "llama-3.2", "llama-3.3", "llama-4",
                    "mistral", "ministral", "devstral", "deepseek-v3", "deepseek-r1", "gemma-3",
                    "gemma-4", "phi-4", "command-r", "granite-3", "granite-4", "glm-4", "kimi",
                    "minimax", "hermes", "functionary", "toolace", "xlam", "gpt-oss",
                )
            )
        )
    )

    structured_output = tool_use or (
        category in ("llm", "coding", "reasoning", "multimodal_vlm", "ocr_document")
        and params_total_b >= 1.5
        and any(k in low for k in ("instruct", "chat", "it", "qwen", "llama-3", "llama-4", "gemma", "phi", "mistral", "deepseek", "ocr"))
    )

    return {
        "reasoning": bool(reasoning),
        "tool_use": bool(tool_use),
        "structured_output": bool(structured_output),
        "vision": "image" in modalities["input"],
        "audio_in": "audio" in modalities["input"],
        "audio_out": "audio" in modalities["output"],
        "video_in": "video" in modalities["input"],
        "video_out": "video" in modalities["output"],
        "web_search": category == "search_agent" or any(k in low for k in ("websearch", "deepresearch", "search-r1")),
        "fine_tunable": True,
    }


def infer_tasks(category: str, capabilities: Dict[str, bool], raw: Dict[str, Any], on_device_edge: bool) -> List[str]:
    low = (raw.get("id") or "").lower()
    pt = (raw.get("pipeline_tag") or "").lower()
    tasks: List[str] = []

    base_map: Dict[str, List[str]] = {
        "llm": ["chat"],
        "reasoning": ["reasoning", "chat"],
        "coding": ["coding", "chat"],
        "multimodal_vlm": ["vision", "chat"],
        "image_generation": ["text_to_image"],
        "image_editing": ["image_editing"],
        "video_generation": ["image_to_video"] if pt == "image-to-video" else ["text_to_video"],
        "audio_tts": ["tts"],
        "audio_stt": ["stt"],
        "audio_music": ["music_generation"],
        "audio_realtime": ["realtime_voice"],
        "audio_classification": ["audio_classification"],
        "embeddings": ["embeddings"],
        "rerank": ["reranking"],
        "translation": ["translation"],
        "ocr_document": ["ocr", "document_qa"],
        "classification": ["zero_shot", "classification"] if pt == "zero-shot-classification" else ["classification"],
        "vision_detection": ["object_detection", "vision"],
        "vision_segmentation": ["segmentation", "vision"],
        "vision_depth": ["depth_estimation", "vision"],
        "model_3d": ["image_to_3d"] if pt == "image-to-3d" else ["text_to_3d"],
        "moderation_safety": ["moderation"],
        "search_agent": ["web_search", "agents"],
    }
    tasks.extend(base_map.get(category, ["chat"]))

    if capabilities["reasoning"] and "reasoning" not in tasks:
        tasks.append("reasoning")
    if capabilities["tool_use"] and "function_calling" not in tasks:
        tasks.append("function_calling")
    if category == "video_generation" and ("ti2v" in low or ("t2v" in low and "i2v" in low)):
        if "text_to_video" not in tasks:
            tasks.append("text_to_video")
        if "image_to_video" not in tasks:
            tasks.append("image_to_video")
    if category == "image_editing":
        if "inpaint" in low:
            tasks.append("inpainting")
        if "upscal" in low or "esrgan" in low or "super-resolution" in low:
            tasks.append("upscaling")
    if category == "audio_tts" and any(k in low for k in ("xtts", "f5-tts", "chatterbox", "fish-speech", "orpheus", "clone", "cosyvoice")):
        tasks.append("voice_cloning")
    if category == "audio_music" and any(k in low for k in ("audiogen", "audioldm", "stable-audio", "sfx", "sound")):
        tasks.append("sound_effects")
    if any(k in low for k in ("math", "prover")) and "math" not in tasks:
        tasks.append("math")
    if any(k in low for k in ("roleplay", "rp-", "dolphin", "stheno", "magnum", "artemis")) and "roleplay" not in tasks:
        tasks.append("roleplay")
    if on_device_edge and "on_device_edge" not in tasks:
        tasks.append("on_device_edge")

    return list(dict.fromkeys(tasks))


def infer_ollama_link(repo_id: str, family: str) -> Optional[str]:
    low = repo_id.lower()
    mapping = [
        (r"qwen3(?!.*embed)(?!.*rerank)", "qwen3"),
        (r"qwen3[-_]?embedding", "qwen3-embedding"),
        (r"qwen2\.5[-_]?coder", "qwen2.5-coder"),
        (r"qwen2\.5[-_]?vl", "qwen2.5vl"),
        (r"qwen2\.5", "qwen2.5"),
        (r"qwq", "qwq"),
        (r"llama[-_]?4", "llama4"),
        (r"llama[-_]?3\.3", "llama3.3"),
        (r"llama[-_]?3\.2[-_]?.*vision", "llama3.2-vision"),
        (r"llama[-_]?3\.2", "llama3.2"),
        (r"llama[-_]?3\.1", "llama3.1"),
        (r"llama[-_]?guard[-_]?3", "llama-guard3"),
        (r"deepseek[-_]?r1", "deepseek-r1"),
        (r"deepseek[-_]?v3", "deepseek-v3"),
        (r"gemma[-_]?4", "gemma4"),
        (r"gemma[-_]?3", "gemma3"),
        (r"gemma[-_]?2", "gemma2"),
        (r"shieldgemma", "shieldgemma"),
        (r"phi[-_]?4[-_]?mini", "phi4-mini"),
        (r"phi[-_]?4", "phi4"),
        (r"mistral[-_]?small[-_]?3", "mistral-small3.1"),
        (r"mistral[-_]?nemo", "mistral-nemo"),
        (r"codestral", "codestral"),
        (r"devstral", "devstral"),
        (r"ministral", "ministral-3"),
        (r"mistral[-_]?7b", "mistral"),
        (r"mixtral", "mixtral"),
        (r"smollm2", "smollm2"),
        (r"tinyllama", "tinyllama"),
        (r"granite[-_]?3\.3", "granite3.3"),
        (r"granite[-_]?guardian", "granite3-guardian"),
        (r"bge[-_]?m3", "bge-m3"),
        (r"bge[-_]?large", "bge-large"),
        (r"nomic[-_]?embed[-_]?text", "nomic-embed-text"),
        (r"snowflake[-_]?arctic[-_]?embed", "snowflake-arctic-embed2"),
        (r"gpt[-_]?oss", "gpt-oss"),
        (r"olmo[-_]?2", "olmo2"),
        (r"minicpm[-_]?v", "minicpm-v"),
        (r"glm[-_]?4", "glm4"),
        (r"command[-_]?r", "command-r"),
    ]
    for pat, lib_name in mapping:
        if re.search(pat, low, re.IGNORECASE):
            return f"https://ollama.com/library/{lib_name}"
    return None


def make_human_name(repo_id: str) -> str:
    _, slug = get_author_and_slug(repo_id)
    # Clean underscores and hyphens nicely while preserving model version numbers
    name = slug.replace("_", " ")
    # Keep hyphen in well-known prefixes/terms like OPUS-MT, GPT-2, F5-TTS, LTX-Video, RT-DETR
    # Replace standalone separators for readability
    if name.lower().startswith("opus-mt-"):
        langs = name[8:].upper()
        return f"OPUS-MT {langs}"
    if name.lower().startswith("all-minilm"):
        return name
    # Convert hyphens between words to spaces unless numeric version/size suffix like 35B-A3B or v1.5
    name = re.sub(r"\s+", " ", name).strip()
    return name


def extract_clean_tags(raw: Dict[str, Any], category: str) -> List[str]:
    tags: List[str] = []
    seen: Set[str] = set()
    raw_tags = raw.get("tags") or []
    card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}

    # Include language codes (highlighting uk, en, multilingual!)
    langs = card.get("language")
    if isinstance(langs, str):
        langs = [langs]
    if isinstance(langs, list):
        lang_codes = [str(x).lower() for x in langs if isinstance(x, str) and len(str(x)) <= 16]
        if len(lang_codes) >= 8:
            tags.append("multilingual")
            seen.add("multilingual")
        for lc in lang_codes[:6]:
            if lc in ("uk", "en", "multilingual", "pl", "de", "fr", "es", "zh", "ja", "ko"):
                tok = f"lang:{lc}"
                if tok not in seen:
                    tags.append(tok)
                    seen.add(tok)

    skip_prefixes = ("arxiv:", "doi:", "base_model:", "license:", "region:", "dataset:", "eval-results")
    skip_exact = {"endpoints_compatible", "text-generation-inference", "autotrain_compatible", "custom_code", "has_space"}
    for t in raw_tags:
        if not isinstance(t, str):
            continue
        tl = t.strip().lower()
        if not tl or len(tl) > 36 or tl in skip_exact or tl.startswith(skip_prefixes):
            continue
        if tl not in seen:
            tags.append(tl)
            seen.add(tl)
        if len(tags) >= 14:
            break
    return tags


# ---------------------------------------------------------------------------
# Deduplication & Repack Clustering Engine
# ---------------------------------------------------------------------------


def canonical_score(raw: Dict[str, Any], repackers: Set[str]) -> float:
    repo_id = raw.get("id") or ""
    author, slug = get_author_and_slug(repo_id)
    author_l = author.lower()
    is_rep = is_repack_repo(raw, repackers)
    score = 0.0
    if author_l not in repackers:
        score += 1000.0
    if author_l in OFFICIAL_CREATOR_ORGS:
        score += 500.0
    if not is_rep:
        score += 450.0
    if raw.get("safetensors"):
        score += 250.0
    if not raw.get("gguf"):
        score += 150.0
    if not UNCENSORED_REPACK_RE.search(slug):
        score += 120.0
    downloads = int(raw.get("downloads") or 0)
    likes = int(raw.get("likes") or 0)
    score += math.log10(downloads + 1) * 12.0 + math.log10(likes + 1) * 8.0
    return score


def resolve_missing_base_models(
    raw_by_id: Dict[str, Dict[str, Any]],
    repackers: Set[str],
    headers: Dict[str, str],
    max_workers: int,
    max_lookups: int = 160,
) -> int:
    """
    For high-download repacks whose canonical base model repo isn't yet in raw_by_id,
    fetch the canonical base repo directly from HF so repacks collapse onto the REAL
    canonical model card (e.g. unsloth/Qwen4-35B-A3B-GGUF -> Qwen/Qwen4-35B-A3B)!
    Uses a graceful 429 circuit-breaker so anonymous runs never stall.
    """
    candidates: List[Tuple[int, int, str, Optional[str]]] = []
    seen_targets: Set[str] = set()
    existing_lower = {k.lower() for k in raw_by_id}

    for repo_id, raw in raw_by_id.items():
        if not is_repack_repo(raw, repackers):
            continue
        dl = int(raw.get("downloads") or 0)
        likes = int(raw.get("likes") or 0)
        if dl < 10000 and likes < 50:
            continue
        bases, _ = extract_base_models(raw)
        if not bases:
            continue
        target: Optional[str] = None
        if len(bases) == 1:
            target = bases[0]
        else:
            # Multi-base bundle (e.g. black-forest-labs/flux-3-image-klein-comfy) -> match by slug
            rep_norm = normalize_base_slug(repo_id)
            for b in bases:
                if normalize_base_slug(b) == rep_norm:
                    target = b
                    break
        if not target or "/" not in target:
            continue
        t_author, t_slug = get_author_and_slug(target)
        t_author_l = t_author.lower()
        if t_author_l in repackers:
            continue
        # Don't spend API quota resolving junk, test, or uncensored/abliterated intermediate repos
        if JUNK_NAME_RE.search(target) or UNCENSORED_REPACK_RE.search(t_slug) or FORMAT_REPACK_SUFFIX_RE.search(t_slug):
            continue
        if target.lower() in existing_lower or target.lower() in seen_targets:
            continue
        seen_targets.add(target.lower())
        official_prio = 1 if t_author_l in OFFICIAL_CREATOR_ORGS else 0
        candidates.append((official_prio, dl, target, raw.get("pipeline_tag")))

    # Prioritize official creator orgs and highest-download repacks
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    to_fetch = candidates[:max_lookups]
    if not to_fetch:
        return 0

    print(f"[info] Resolving up to {len(to_fetch)} missing canonical base repos from top repacks...", file=sys.stderr)
    fetched_count = 0
    stop_event = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(fetch_single_model, t, headers, stop_event): (t, pt)
            for _, _, t, pt in to_fetch
        }
        for fut in concurrent.futures.as_completed(futs):
            target, fallback_pt = futs[fut]
            try:
                res = fut.result()
                if res and res.get("id"):
                    if not res.get("pipeline_tag") and fallback_pt:
                        res["pipeline_tag"] = fallback_pt
                    res["_source_pt"] = res.get("pipeline_tag") or fallback_pt
                    raw_by_id[res["id"]] = res
                    fetched_count += 1
            except Exception:
                pass
    if stop_event.is_set():
        print(f"[warn] Hit HF rate limit during optional base-model lookups; kept {fetched_count} resolved bases and continuing cleanly.", file=sys.stderr)
    else:
        print(f"[info] Resolved {fetched_count} canonical base repos.", file=sys.stderr)
    return fetched_count


def cluster_and_deduplicate(
    raw_by_id: Dict[str, Dict[str, Any]],
    repackers: Set[str],
    org_aliases: Dict[str, str],
) -> List[Dict[str, Any]]:
    """
    Collapses GGUF / ONNX / CoreML / MLX / ComfyUI / AWQ / GPTQ / EXL2 / abliterated /
    uncensored repacks onto their canonical base model, attaching variants into
    deployment.local_variants and deployment.local_formats.
    """
    # Map lowercase repo_id -> actual repo_id
    id_lookup: Dict[str, str] = {rid.lower(): rid for rid in raw_by_id}

    # Index non-repack canonical models by normalized slug for fallback matching
    canonical_by_norm_slug: Dict[str, List[str]] = defaultdict(list)
    for rid, raw in raw_by_id.items():
        if not is_repack_repo(raw, repackers):
            ns = normalize_base_slug(rid)
            if len(ns) >= 3:
                canonical_by_norm_slug[ns].append(rid)

    # Sort each bucket by canonical_score descending
    for ns in canonical_by_norm_slug:
        canonical_by_norm_slug[ns].sort(key=lambda r: canonical_score(raw_by_id[r], repackers), reverse=True)

    # Assign each repo to a cluster key
    clusters: Dict[str, List[str]] = defaultdict(list)
    multi_bundle_links: Dict[str, List[str]] = defaultdict(list)  # canonical_id -> list of multi-bundle repo_ids

    for rid, raw in raw_by_id.items():
        if not is_repack_repo(raw, repackers):
            clusters[f"canon::{rid.lower()}"].append(rid)
            continue

        bases, _ = extract_base_models(raw)
        rep_norm = normalize_base_slug(rid)
        matched_canonical: Optional[str] = None

        # Priority A: Direct single base_model match in raw_by_id
        if len(bases) == 1:
            b = bases[0]
            if b.lower() in id_lookup and not is_repack_repo(raw_by_id[id_lookup[b.lower()]], repackers):
                matched_canonical = id_lookup[b.lower()]
            else:
                # 2-hop check (e.g. bartowski/OpenUncensored_X-GGUF -> OpenUncensored/X-Uncensored -> Qwen/X)
                b_norm = normalize_base_slug(b)
                if b_norm in canonical_by_norm_slug:
                    matched_canonical = canonical_by_norm_slug[b_norm][0]
                elif b.lower() in id_lookup:
                    b_raw = raw_by_id[id_lookup[b.lower()]]
                    b2s, _ = extract_base_models(b_raw)
                    if len(b2s) == 1 and b2s[0].lower() in id_lookup:
                        matched_canonical = id_lookup[b2s[0].lower()]

        # Multi-base bundle (e.g. Comfy-Org/Wan-2.2 or flux-3-image-klein-comfy)
        elif len(bases) > 1:
            attached_any = False
            for b in bases:
                if b.lower() in id_lookup and not is_repack_repo(raw_by_id[id_lookup[b.lower()]], repackers):
                    multi_bundle_links[id_lookup[b.lower()]].append(rid)
                    attached_any = True
            if attached_any:
                continue

        # Priority B: Normalized slug matching against canonical models
        if not matched_canonical and len(rep_norm) >= 4 and rep_norm in canonical_by_norm_slug:
            matched_canonical = canonical_by_norm_slug[rep_norm][0]

        if matched_canonical:
            clusters[f"canon::{matched_canonical.lower()}"].append(rid)
        else:
            # Standalone repack cluster (deduplicates multiple repacks of the same missing base model!)
            if len(bases) == 1 and "/" in bases[0]:
                cluster_key = f"repack::{normalize_base_slug(bases[0]) or bases[0].lower()}"
            elif len(rep_norm) >= 4:
                cluster_key = f"repack::{rep_norm}"
            else:
                cluster_key = f"repack::{rid.lower()}"
            clusters[cluster_key].append(rid)

    # Also merge non-repack clusters that share identical normalized provider + normalized slug
    # (e.g. Qwen/Qwen3-8B and Qwen/Qwen3-8B-HF)
    merged_clusters: Dict[str, List[str]] = defaultdict(list)
    seen_prov_slug: Dict[Tuple[str, str], str] = {}

    for ckey, members in clusters.items():
        members.sort(key=lambda r: canonical_score(raw_by_id[r], repackers), reverse=True)
        winner = members[0]
        w_author, _ = get_author_and_slug(winner)
        w_prov = normalize_provider(w_author, org_aliases)
        w_norm = normalize_base_slug(winner)
        ps_key = (w_prov, w_norm)
        if ckey.startswith("canon::") and len(w_norm) >= 4 and ps_key in seen_prov_slug:
            target_ckey = seen_prov_slug[ps_key]
            merged_clusters[target_ckey].extend(members)
        else:
            if ckey.startswith("canon::") and len(w_norm) >= 4:
                seen_prov_slug[ps_key] = ckey
            merged_clusters[ckey].extend(members)

    # Build final deduplicated bundle entries
    deduped: List[Dict[str, Any]] = []
    for ckey, members in merged_clusters.items():
        # Unique members
        unique_members = list(dict.fromkeys(members))
        unique_members.sort(key=lambda r: canonical_score(raw_by_id[r], repackers), reverse=True)
        winner_id = unique_members[0]
        winner_raw = raw_by_id[winner_id]
        winner_is_repack = is_repack_repo(winner_raw, repackers)

        # Attach any multi-bundle repos (like Comfy-Org/Wan-2.2) as variants without polluting downloads
        extra_bundles = multi_bundle_links.get(winner_id, [])

        variants: List[Dict[str, Any]] = []
        formats: Set[str] = set(detect_all_formats(winner_raw))
        harvested_ctx: Optional[int] = None
        added_dl = 0
        added_likes = 0

        for vid in unique_members[1:]:
            vraw = raw_by_id[vid]
            vfmt = detect_format(vraw)
            formats.add(vfmt)
            v_dl = int(vraw.get("downloads") or 0)
            v_likes = int(vraw.get("likes") or 0)
            v_uncensored = bool(UNCENSORED_FLAG_RE.search(vid))

            # Harvest context_length from GGUF repack if canonical lacks one
            vgguf = vraw.get("gguf")
            if isinstance(vgguf, dict) and isinstance(vgguf.get("context_length"), (int, float)):
                cval = int(vgguf["context_length"])
                if 128 <= cval <= 10_000_000 and (harvested_ctx is None or cval > harvested_ctx):
                    harvested_ctx = cval

            # Fold downloads of 1-to-1 format repacks into total model popularity
            added_dl += v_dl
            added_likes += v_likes

            variants.append({
                "repo_id": vid,
                "format": vfmt,
                "url": f"https://huggingface.co/{vid}",
                "downloads": v_dl,
                "is_uncensored": v_uncensored,
            })

        for bid in extra_bundles:
            braw = raw_by_id[bid]
            bfmt = detect_format(braw)
            formats.add(bfmt)
            variants.append({
                "repo_id": bid,
                "format": bfmt,
                "url": f"https://huggingface.co/{bid}",
                "downloads": int(braw.get("downloads") or 0),
                "is_uncensored": False,
            })

        variants.sort(key=lambda x: x["downloads"], reverse=True)
        variants = variants[:8]

        deduped.append({
            "raw": winner_raw,
            "is_repack": winner_is_repack,
            "local_formats": sorted(formats),
            "local_variants": variants,
            "harvested_ctx": harvested_ctx,
            "total_downloads": int(winner_raw.get("downloads") or 0) + added_dl,
            "total_likes": int(winner_raw.get("likes") or 0) + added_likes,
        })

    return deduped


# ---------------------------------------------------------------------------
# Record Normalization (strictly matching CONTRACT.md Section 3)
# ---------------------------------------------------------------------------


def build_model_record(
    entry: Dict[str, Any],
    org_aliases: Dict[str, str],
) -> Dict[str, Any]:
    raw = entry["raw"]
    repo_id: str = raw["id"]
    author, slug = get_author_and_slug(repo_id)
    norm_provider = normalize_provider(author, org_aliases)
    clean_slug = re.sub(r"[^a-z0-9._-]+", "-", slug.lower()).strip("-._")
    canonical_key = f"{norm_provider}/{clean_slug}"

    category = determine_primary_category(raw, fallback_pt=raw.get("_source_pt"))
    params_total_b, params_active_b, is_moe = estimate_params(raw, category)
    architecture = detect_architecture(raw, category, is_moe)
    hardware = estimate_hardware(category, params_total_b, params_active_b, is_moe, architecture)
    modalities = infer_modalities(category, raw)
    capabilities = infer_capabilities(category, modalities, raw, params_total_b)
    license_obj = parse_license(raw)
    family = detect_family(repo_id)
    context_length = infer_context_length(raw, category, entry.get("harvested_ctx"))

    # Edge/on-device readiness: small models (<= 4B) or mobile formats (onnx/coreml/tflite/mlx)
    local_formats = entry["local_formats"]
    on_device_edge = bool(
        (params_total_b <= 4.0 and hardware["cpu_runnable"])
        or (params_total_b <= 4.5 and any(f in local_formats for f in ("coreml", "tflite", "onnx", "mlx")))
    )

    tasks = infer_tasks(category, capabilities, raw, on_device_edge)
    created_at = raw.get("createdAt")
    release_date = created_at[:10] if isinstance(created_at, str) and len(created_at) >= 10 else None

    # Card description if present
    card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
    desc_en: Optional[str] = None
    for k in ("summary", "description"):
        val = card.get(k)
        if isinstance(val, str) and len(val.strip()) >= 12:
            desc_en = re.sub(r"\s+", " ", val.strip())[:320]
            break

    gated = raw.get("gated")
    requires_approval = bool(gated and gated is not False)
    is_uncensored = bool(UNCENSORED_FLAG_RE.search(repo_id))
    is_deprecated = "deprecated" in repo_id.lower() or "deprecated" in {
        t.lower() for t in (raw.get("tags") or []) if isinstance(t, str)
    }

    ollama_url = infer_ollama_link(repo_id, family)

    return {
        "canonical_key": canonical_key,
        "source_id": repo_id,
        "sources": ["huggingface"],
        "name": make_human_name(repo_id),
        "family": family,
        "raw_provider": author,
        "hugging_face_id": repo_id,
        "openrouter_id": None,
        "primary_category": category,
        "tasks": tasks,
        "modalities": modalities,
        "capabilities": capabilities,
        "deployment": {
            "mode": "local",
            "availability": {
                "cloud_api": False,
                "local_weights": True,
                "web_app": False,
                "on_device_edge": on_device_edge,
            },
            "is_open_weight": True,
            "local_formats": local_formats,
            "local_variants": entry["local_variants"],
        },
        "license": license_obj,
        "specs": {
            "context_length": context_length,
            "max_output_tokens": None,
            "params_total_b": params_total_b,
            "params_active_b": params_active_b,
            "is_moe": is_moe,
            "architecture": architecture,
            "release_date": release_date,
            "knowledge_cutoff": None,
        },
        "pricing": {
            "billing_type": "local_free",
            "tier": "local_free",
            "is_free": True,
            "currency": "USD",
            "input_per_1m_tokens": None,
            "output_per_1m_tokens": None,
            "cached_input_per_1m_tokens": None,
            "per_image": None,
            "per_video_second": None,
            "per_audio_minute": None,
            "per_1m_chars": None,
            "per_page": None,
            "per_1k_queries": None,
            "monthly_subscription_from": None,
            "sort_price_usd": 0.0,
            "hosted_providers": [],
        },
        "hardware": hardware,
        "flags": {
            "is_deprecated": is_deprecated,
            "is_uncensored": is_uncensored,
            "requires_access_approval": requires_approval,
            "is_repack": bool(entry["is_repack"]),
        },
        "metrics": {
            "hf_downloads": entry["total_downloads"],
            "hf_likes": entry["total_likes"],
            "benchmarks": {},
        },
        "description_en": desc_en,
        "description_uk": None,
        "links": {
            "homepage": None,
            "hugging_face": f"https://huggingface.co/{repo_id}",
            "openrouter": None,
            "docs": None,
            "ollama": ollama_url,
        },
        "tags": extract_clean_tags(raw, category),
    }


# ---------------------------------------------------------------------------
# Budgeted Selection (keeps catalog balanced & within 2,400-3,200 models)
# ---------------------------------------------------------------------------

CATEGORY_BUDGETS: Dict[str, int] = {
    "llm": 420,
    "reasoning": 90,
    "coding": 85,
    "multimodal_vlm": 225,
    "image_generation": 220,
    "image_editing": 105,
    "video_generation": 125,
    "audio_tts": 115,
    "audio_stt": 135,
    "audio_music": 75,
    "audio_realtime": 40,
    "audio_classification": 75,
    "embeddings": 245,
    "rerank": 80,
    "translation": 185,
    "ocr_document": 135,
    "classification": 165,
    "vision_detection": 75,
    "vision_segmentation": 80,
    "vision_depth": 55,
    "model_3d": 55,
    "moderation_safety": 45,
    "search_agent": 30,
}


def select_balanced_models(
    records: List[Dict[str, Any]],
    flagship_set: Set[str],
    target_min: int = 2450,
    target_max: int = 3150,
) -> List[Dict[str, Any]]:
    # Deduplicate by canonical_key first (keeping higher popularity / non-repack)
    by_ckey: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        ck = rec["canonical_key"]
        existing = by_ckey.get(ck)
        if existing is None:
            by_ckey[ck] = rec
        else:
            # Prefer non-repack, then higher downloads
            old_rank = (0 if existing["flags"]["is_repack"] else 1, existing["metrics"]["hf_downloads"])
            new_rank = (0 if rec["flags"]["is_repack"] else 1, rec["metrics"]["hf_downloads"])
            if new_rank > old_rank:
                by_ckey[ck] = rec

    all_unique = list(by_ckey.values())

    def quality_rank(rec: Dict[str, Any]) -> Tuple[int, int, float]:
        rid = rec["hugging_face_id"]
        is_flag = 1 if (rid in flagship_set or rid.lower() in flagship_set) else 0
        non_rep = 0 if rec["flags"]["is_repack"] else 1
        dl = rec["metrics"]["hf_downloads"]
        lk = rec["metrics"]["hf_likes"]
        # Favor official non-repack models with strong downloads & likes
        pop = math.log10(dl + 1) * 10.0 + math.log10(lk + 1) * 7.0
        # Slight boost for models that have local variants collapsed onto them (community-validated)
        pop += min(len(rec["deployment"]["local_variants"]), 5) * 1.5
        return (is_flag, non_rep, pop)

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in all_unique:
        by_cat[rec["primary_category"]].append(rec)

    selected: List[Dict[str, Any]] = []
    leftover: List[Dict[str, Any]] = []

    for cat, items in by_cat.items():
        items.sort(key=quality_rank, reverse=True)
        budget = CATEGORY_BUDGETS.get(cat, 80)
        # Always include flagships even if budget is tight
        cat_picked = items[:budget]
        cat_rest = items[budget:]
        for item in list(cat_rest):
            rid = item["hugging_face_id"]
            if rid in flagship_set or rid.lower() in flagship_set:
                cat_picked.append(item)
                cat_rest.remove(item)
        selected.extend(cat_picked)
        leftover.extend(cat_rest)

    # If below target_min, top up from highest quality non-repack leftovers
    if len(selected) < target_min and leftover:
        leftover.sort(key=quality_rank, reverse=True)
        need = target_min - len(selected)
        selected.extend(leftover[:need])

    # If above target_max, trim lowest-ranked non-flagship items from largest categories
    if len(selected) > target_max:
        selected.sort(key=quality_rank, reverse=True)
        selected = selected[:target_max]

    # Deterministic sort by canonical_key
    selected.sort(key=lambda r: r["canonical_key"])
    return selected


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def collect_all(output_path: Path, max_workers: int = 5) -> Dict[str, Any]:
    start_ts = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    headers = make_headers(hf_token)
    org_aliases, repackers = load_org_config()
    flagship_set = set(FLAGSHIP_REPO_IDS) | {r.lower() for r in FLAGSHIP_REPO_IDS}

    print(
        f"[info] Starting HF collection (workers={max_workers}, auth={'token' if hf_token else 'anonymous'})",
        file=sys.stderr,
    )

    raw_by_id: Dict[str, Dict[str, Any]] = {}

    def ingest_rows(rows: Iterable[Dict[str, Any]], source_pt: Optional[str]) -> int:
        added = 0
        for row in rows:
            if not isinstance(row, dict):
                continue
            rid = row.get("id")
            if not rid or "/" not in rid:
                continue
            if rid not in raw_by_id:
                row["_source_pt"] = row.get("pipeline_tag") or source_pt
                raw_by_id[rid] = row
                added += 1
            else:
                # Preserve more complete metadata if existing lacks fields
                existing = raw_by_id[rid]
                if not existing.get("safetensors") and row.get("safetensors"):
                    existing["safetensors"] = row["safetensors"]
                if not existing.get("gguf") and row.get("gguf"):
                    existing["gguf"] = row["gguf"]
                if not existing.get("pipeline_tag") and row.get("pipeline_tag"):
                    existing["pipeline_tag"] = row["pipeline_tag"]
        return added

    # Phase 1: Paginated pipeline_tag fetches (downloads + likes)
    fetch_jobs: List[Tuple[str, str, int]] = []
    for pt, dl_pages, like_pages, _ in PIPELINE_PLAN:
        if dl_pages > 0:
            fetch_jobs.append((pt, "downloads", dl_pages))
        if like_pages > 0:
            fetch_jobs.append((pt, "likes", like_pages))

    print(f"[info] Phase 1: Running {len(fetch_jobs)} paginated pipeline_tag jobs...", file=sys.stderr)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(fetch_paginated, pt, sort, pages, headers): (pt, sort, pages)
            for pt, sort, pages in fetch_jobs
        }
        done_jobs = 0
        for fut in concurrent.futures.as_completed(futs):
            pt, sort, pages = futs[fut]
            done_jobs += 1
            try:
                rows = fut.result()
                added = ingest_rows(rows, pt)
                if done_jobs % 8 == 0 or done_jobs == len(fetch_jobs):
                    print(
                        f"[info]   [{done_jobs}/{len(fetch_jobs)}] {pt} ({sort}): +{added} raw (pool={len(raw_by_id)})",
                        file=sys.stderr,
                    )
            except Exception as e:
                print(f"[warn] Job {pt}/{sort} failed: {e}", file=sys.stderr)

    # Phase 2: Targeted flagship & Ukrainian/edge searches
    print(f"[info] Phase 2: Running {len(TARGETED_SEARCHES)} targeted searches...", file=sys.stderr)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(fetch_search, q, lim, pt, headers): (q, pt)
            for q, lim, pt in TARGETED_SEARCHES
        }
        for fut in concurrent.futures.as_completed(futs):
            q, pt = futs[fut]
            try:
                rows = fut.result()
                ingest_rows(rows, pt)
            except Exception as e:
                print(f"[warn] Search '{q}' failed: {e}", file=sys.stderr)

    # Phase 3: Direct fetch of missing explicit flagship canonical repos
    missing_flagships = [rid for rid in FLAGSHIP_REPO_IDS if rid not in raw_by_id]
    print(f"[info] Phase 3: Fetching {len(missing_flagships)} missing explicit flagship repos...", file=sys.stderr)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(fetch_single_model, rid, headers): rid for rid in missing_flagships}
        for fut in concurrent.futures.as_completed(futs):
            try:
                res = fut.result()
                if res:
                    ingest_rows([res], res.get("pipeline_tag"))
            except Exception:
                pass

    raw_total_fetched = len(raw_by_id)
    print(f"[info] Total unique raw HF repos fetched before cleanup: {raw_total_fetched}", file=sys.stderr)

    # Phase 4: Filter out junk, LoRA adapters, and mis-tagged 3D GGUF LLMs
    filtered_raw: Dict[str, Dict[str, Any]] = {}
    dropped_junk = 0
    for rid, raw in raw_by_id.items():
        if is_junk_or_mislabeled(raw, raw.get("_source_pt"), flagship_set):
            dropped_junk += 1
        else:
            filtered_raw[rid] = raw
    print(f"[info] Phase 4: Kept {len(filtered_raw)} clean raw repos (filtered {dropped_junk} junk/LoRA/mis-tagged)", file=sys.stderr)

    # Phase 5: Resolve missing canonical base repos referenced by top repacks
    resolved_bases = resolve_missing_base_models(
        filtered_raw, repackers, headers, max_workers=max_workers, max_lookups=160
    )

    # Phase 6: Collapse repacks onto canonical models
    deduped = cluster_and_deduplicate(filtered_raw, repackers, org_aliases)
    print(f"[info] Phase 6: Deduplicated {len(filtered_raw)} -> {len(deduped)} unique canonical models", file=sys.stderr)

    # Phase 7: Normalize records & select balanced target catalog (2,400-3,200)
    records = [build_model_record(e, org_aliases) for e in deduped]
    selected = select_balanced_models(records, flagship_set, target_min=2600, target_max=3050)

    cat_counts = Counter(m["primary_category"] for m in selected)
    tier_counts = Counter(m["hardware"]["tier"] for m in selected)
    repack_count = sum(1 for m in selected if m["flags"]["is_repack"])
    with_variants = sum(1 for m in selected if m["deployment"]["local_variants"])
    total_variants = sum(len(m["deployment"]["local_variants"]) for m in selected)

    payload = {
        "source": "huggingface",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stats": {
            "total": len(selected),
            "raw_fetched": raw_total_fetched,
            "resolved_base_models": resolved_bases,
            "deduped_pool": len(deduped),
            "standalone_repacks": repack_count,
            "models_with_collapsed_variants": with_variants,
            "total_collapsed_variants": total_variants,
            "by_category": dict(sorted(cat_counts.items())),
            "by_hardware_tier": dict(sorted(tier_counts.items())),
            "elapsed_seconds": round(time.time() - start_ts, 1),
        },
        "models": selected,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[done] Wrote {len(selected)} models to {output_path} in {payload['stats']['elapsed_seconds']}s", file=sys.stderr)
    return payload["stats"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect local/open-weight AI models from Hugging Face API.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON path (default: build/raw_hf.json)")
    parser.add_argument("--max-workers", type=int, default=5, help="Concurrent HTTP workers (default: 5)")
    args = parser.parse_args()

    stats = collect_all(args.output, max_workers=max(1, min(args.max_workers, 6)))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
