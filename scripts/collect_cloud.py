#!/usr/bin/env python3
"""
Cloud AI Models Collector (scripts/collect_cloud.py)

Fetches live model data from three public sources (Python 3 stdlib only, zero pip installs):
  1. OpenRouter API   (https://openrouter.ai/api/v1/models)
  2. LiteLLM Registry (https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json)
  3. models.dev API   (https://models.dev/api.json)

Merges, normalizes, and deduplicates them into build/raw_cloud.json following CONTRACT.md.
Optional env vars: OPENROUTER_API_KEY, HF_TOKEN (works 100% free without keys).
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Paths & Endpoints
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "build" / "raw_cloud.json"
ORG_ALIASES_PATH = PROJECT_ROOT / "overrides" / "org-aliases.json"

OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
LITELLM_URL = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
MODELS_DEV_URL = "https://models.dev/api.json"

USER_AGENT = "ai-models-catalog/1.0 (+https://github.com/ai-models-catalog)"

# ---------------------------------------------------------------------------
# Canonical Enums (CONTRACT.md Section 2)
# ---------------------------------------------------------------------------

VALID_CATEGORIES = {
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
# Provider Normalization & Reseller Prefixes
# ---------------------------------------------------------------------------

BASE_PROVIDER_ALIASES: Dict[str, str] = {
    # OpenAI
    "openai": "openai",
    "openai-community": "openai",
    "chatgpt": "openai",
    "text-completion-openai": "openai",
    "vertex_ai-openai_models": "openai",
    # Anthropic
    "anthropic": "anthropic",
    "anthropic_google_cloud": "anthropic",
    "google-vertex-anthropic": "anthropic",
    "vertex_ai-anthropic_models": "anthropic",
    # Google
    "google": "google",
    "gemini": "google",
    "deepmind": "google",
    "google-deepmind": "google",
    "google-vertex": "google",
    "vertex-ai": "google",
    "vertex_ai": "google",
    "vertex_ai-language-models": "google",
    "vertex_ai-video-models": "google",
    "vertex_ai-embedding-models": "google",
    "vertex_ai-text-models": "google",
    "google_pse": "google",
    # Meta
    "meta": "meta",
    "meta-llama": "meta",
    "meta_llama": "meta",
    "facebook": "meta",
    "vertex_ai-llama_models": "meta",
    # Alibaba / Qwen / Wan
    "alibaba": "alibaba",
    "alibaba-cn": "alibaba",
    "alibaba-nlp": "alibaba",
    "qwen": "alibaba",
    "dashscope": "alibaba",
    "qwencloud": "alibaba",
    "qwen_ai_platform": "alibaba",
    "wan-ai": "alibaba",
    "wan-video": "alibaba",
    "vertex_ai-qwen_models": "alibaba",
    # DeepSeek
    "deepseek": "deepseek",
    "deepseek-ai": "deepseek",
    "vertex_ai-deepseek_models": "deepseek",
    # Mistral
    "mistral": "mistral",
    "mistralai": "mistral",
    "codestral": "mistral",
    "text-completion-codestral": "mistral",
    "vertex_ai-mistral_models": "mistral",
    # xAI
    "x-ai": "xai",
    "xai": "xai",
    # Zhipu / Z.AI
    "z-ai": "zhipu",
    "zai": "zhipu",
    "zai-org": "zhipu",
    "zhipuai": "zhipu",
    "zhipu": "zhipu",
    "thudm": "zhipu",
    "bigmodel": "zhipu",
    "vertex_ai-zai_models": "zhipu",
    # Moonshot
    "moonshot": "moonshot",
    "moonshotai": "moonshot",
    "moonshotai-cn": "moonshot",
    "moonshot-ai": "moonshot",
    "vertex_ai-moonshot_models": "moonshot",
    # MiniMax
    "minimax": "minimax",
    "minimaxai": "minimax",
    "minimax-cn": "minimax",
    "vertex_ai-minimax_models": "minimax",
    # ByteDance
    "bytedance": "bytedance",
    "bytedance-seed": "bytedance",
    "volcengine": "bytedance",
    "doubao": "bytedance",
    # Tencent
    "tencent": "tencent",
    "tencent-tokenhub": "tencent",
    "hunyuan": "tencent",
    # Baidu
    "baidu": "baidu",
    # Amazon
    "amazon": "amazon",
    "amazon_nova": "amazon",
    "aws_polly": "amazon",
    "aws": "amazon",
    "agentcore": "amazon",
    "transcribe": "amazon",
    # Microsoft
    "microsoft": "microsoft",
    "microsoft_365_copilot": "microsoft",
    "bing_grounding": "microsoft",
    # NVIDIA
    "nvidia": "nvidia",
    # Cohere
    "cohere": "cohere",
    "cohere_chat": "cohere",
    "cohereforai": "cohere",
    "coherelabs": "cohere",
    # Perplexity
    "perplexity": "perplexity",
    "perplexity_orchestrator": "perplexity",
    "perplexity-agent": "perplexity",
    # Black Forest Labs
    "black-forest-labs": "bfl",
    "black_forest_labs": "bfl",
    "blackforestlabs": "bfl",
    "bfl": "bfl",
    # Stability AI
    "stability": "stability",
    "stabilityai": "stability",
    "stability-ai": "stability",
    # Media / Audio / Video / 3D / Search / Specialist labs
    "runwayml": "runway",
    "runway": "runway",
    "kling": "kling",
    "kling-video": "kling",
    "kling-image": "kling",
    "kwaivgi": "kling",
    "kuaishou": "kling",
    "kwaipilot": "kling",
    "kwai": "kling",
    "luma": "luma",
    "lumalabs": "luma",
    "ideogram": "ideogram",
    "ideogram-ai": "ideogram",
    "recraft": "recraft",
    "recraft-ai": "recraft",
    "elevenlabs": "elevenlabs",
    "eleven": "elevenlabs",
    "deepgram": "deepgram",
    "assemblyai": "assemblyai",
    "soniox": "soniox",
    "voyage": "voyage",
    "voyageai": "voyage",
    "jina": "jina",
    "jina_ai": "jina",
    "jinaai": "jina",
    "ai21": "ai21",
    "ai21labs": "ai21",
    "vertex_ai-ai21_models": "ai21",
    "ibm": "ibm",
    "ibm-granite": "ibm",
    "xiaomi": "xiaomi",
    "xiaomi_mimo": "xiaomi",
    "stepfun": "stepfun",
    "stepfun-ai": "stepfun",
    "upstage": "upstage",
    "liquid": "liquid",
    "liquidai": "liquid",
    "inception": "inception",
    "text-completion-inception": "inception",
    "lightricks": "lightricks",
    "bria": "bria",
    "meshy": "meshy",
    "tripo": "tripo",
    "tripo3d": "tripo",
    "vidu": "vidu",
    "shengshu": "vidu",
    "pixverse": "pixverse",
    "heygen": "heygen",
    "twelvelabs": "twelvelabs",
    "resemble": "resemble",
    "resemble-ai": "resemble",
    "playht": "playht",
    "inworld": "inworld",
    "reducto": "reducto",
    "exa": "exa",
    "exa_ai": "exa",
    "tavily": "tavily",
    "firecrawl": "firecrawl",
    "parallel": "parallel",
    "parallel_ai": "parallel",
    "linkup": "linkup",
    "seltz": "seltz",
    "serper": "serper",
    "searxng": "searxng",
    "dataforseo": "dataforseo",
    "webiq": "webiq",
    "apiserpent": "apiserpent",
    "duckduckgo": "duckduckgo",
    "sarvam": "sarvam",
    "gigachat": "sber",
    "huawei_maas": "huawei",
    "zoom_ai": "zoom",
    "prunaai": "pruna",
    "gnani": "gnani",
    "gradium": "gradium",
    "morph": "morph",
    "cognition": "cognition",
    "v0": "vercel",
    "you_com": "you",
    "01-ai": "zeroone",
    "allenai": "allenai",
    "nousresearch": "nousresearch",
    "inflection": "inflection",
    "inclusionai": "inclusionai",
    "prime-intellect": "prime-intellect",
    "thinkingmachines": "thinkingmachines",
    "sakana": "sakana",
    "aion-labs": "aion-labs",
    "thedrummer": "thedrummer",
    "scaledown": "scaledown",
    "recursive": "recursive",
    "particle-ai": "particle-ai",
    "prism": "prism-ml",
    "prism-ml": "prism-ml",
    "writer": "writer",
    "relace": "relace",
    "arcee-ai": "arcee-ai",
    "deepcogito": "deepcogito",
    "eleutherai": "eleutherai",
    "baai": "baai",
    "snowflake": "snowflake",
    "databricks": "databricks",
    "cloudflare": "cloudflare",
    "pika": "pika",
    "suno": "suno",
    "udio": "udio",
    "cartesia": "cartesia",
    "fishaudio": "fishaudio",
    "canopylabs": "canopylabs",
    "hexgrad": "hexgrad",
    "kokoro": "hexgrad",
    "sync": "sync",
    "quiverai": "quiverai",
    "playground": "playground",
    "rundiffusion": "rundiffusion",
    "krea": "krea",
    "reve": "reve",
    "rodin": "hyper3d",
    "hyper3d": "hyper3d",
    "topaz": "topaz",
    "topazlabs": "topaz",
    "higgsfield": "higgsfield",
    "fal-ai": "fal",
    "fal_ai": "fal",
    "nomic-ai": "nomic",
    "mixedbread-ai": "mixedbread",
    "intfloat": "intfloat",
    "sentence-transformers": "sentence-transformers",
    "huggingface": "huggingface",
    "huggingfacetb": "huggingface",
    "kyutai": "kyutai",
    "essentialai": "essentialai",
    "meituan": "meituan",
    "naver": "naver",
    "lgai": "lgai",
    "baichuan": "baichuan",
    "sensetime": "sensetime",
    "iflytek": "iflytek",
    "internlm": "internlm",
    "openbmb": "openbmb",
    "datalab-to": "datalab",
    "veed": "veed",
    "salesforce": "salesforce",
    "cassetteai": "cassetteai",
    "beatoven": "beatoven",
    "riffusion": "riffusion",
}

# Reseller / cloud-wrapper prefixes in LiteLLM
RESELLER_PREFIXES = (
    "bedrock_converse/",
    "bedrock_mantle/",
    "bedrock/",
    "azure_ai/",
    "azure_text/",
    "azure/",
    "vertex_ai/",
    "fal_ai/",
    "replicate/",
    "fireworks_ai/",
    "together_ai/",
    "deepinfra/",
    "novita/",
    "openrouter/",
    "groq/",
    "cerebras/",
    "hyperbolic/",
    "friendliai/",
    "sambanova/",
    "cloudflare/",
    "databricks/",
    "snowflake/",
    "opencode_go/",
    "opencode/",
    "gmi/",
    "empiriolabs/",
    "vercel_ai_gateway/",
    "aihubmix/",
    "nebius/",
    "github_copilot/",
    "oci/",
    "baseten/",
    "kyma/",
    "wandb/",
    "coreweave/",
    "streamlake/",
    "lambda_ai/",
    "nscale/",
    "ovhcloud/",
    "scaleway/",
    "featherless_ai/",
    "aiml/",
    "inferenceapis/",
    "openinfer/",
    "heroku/",
    "sagemaker/",
    "watsonx/",
    "ollama_chat/",
    "ollama/",
    "anyscale/",
    "gradient_ai/",
    "nlp_cloud/",
    "clf_ai_gateway/",
    "hostinger_router/",
    "libertai/",
    "llamagate/",
    "lyceum/",
    "publicai/",
    "resetdata/",
    "tensormesh/",
    "vispark/",
    "zerogpu/",
    "perplexity_orchestrator/",
    "nvidia_nim/",
    "wavespeedai/",
    "abliteration/",
    "aiand/",
    "bivia/",
    "coralbricks/",
    "crusoe/",
    "cysuo/",
    "darkbloom/",
    "eevo/",
    "eu_jev/",
    "laya/",
    "lemonade/",
    "nace/",
    "nimble/",
    "oathbreaker/",
    "pinstripes/",
    "refuseless/",
    "sail/",
    "scx-ai/",
    "strands_decider/",
    "tinyfish/",
    "typesafe/",
    "wally/",
    "anthropic_google_cloud/",
)

# Direct first-party LiteLLM providers whose chat/responses models we include
OFFICIAL_LITELLM_PROVIDERS = {
    "openai",
    "chatgpt",
    "text-completion-openai",
    "anthropic",
    "gemini",
    "xai",
    "deepseek",
    "mistral",
    "codestral",
    "text-completion-codestral",
    "cohere",
    "cohere_chat",
    "perplexity",
    "dashscope",
    "qwencloud",
    "qwen_ai_platform",
    "moonshot",
    "zai",
    "bigmodel",
    "minimax",
    "amazon_nova",
    "aws_polly",
    "transcribe",
    "meta",
    "meta_llama",
    "ai21",
    "tencent",
    "volcengine",
    "xiaomi_mimo",
    "inception",
    "text-completion-inception",
    "sarvam",
    "gigachat",
    "huawei_maas",
    "elevenlabs",
    "deepgram",
    "assemblyai",
    "soniox",
    "voyage",
    "jina_ai",
    "stability",
    "black_forest_labs",
    "recraft",
    "runwayml",
    "reducto",
    "exa_ai",
    "tavily",
    "firecrawl",
    "linkup",
    "parallel_ai",
    "seltz",
    "serper",
    "searxng",
    "dataforseo",
    "webiq",
    "apiserpent",
    "bing_grounding",
    "google_pse",
    "duckduckgo",
    "agentcore",
    "gnani",
    "gradium",
    "zoom_ai",
    "morph",
    "cognition",
    "v0",
    "you_com",
    "scaledown",
    "prism",
}

# Major first-party providers we allow new models from when encountered on cloud hosts / models.dev
MAJOR_CREATOR_PROVIDERS = {
    "openai",
    "anthropic",
    "google",
    "xai",
    "deepseek",
    "mistral",
    "alibaba",
    "cohere",
    "perplexity",
    "moonshot",
    "zhipu",
    "minimax",
    "nvidia",
    "amazon",
    "meta",
    "microsoft",
    "ibm",
    "ai21",
    "bytedance",
    "tencent",
    "baidu",
    "xiaomi",
    "stepfun",
    "upstage",
    "liquid",
    "inception",
    "writer",
    "snowflake",
    "databricks",
    "bfl",
    "stability",
    "runway",
    "kling",
    "luma",
    "ideogram",
    "recraft",
    "elevenlabs",
    "deepgram",
    "assemblyai",
    "soniox",
    "voyage",
    "jina",
    "twelvelabs",
    "lightricks",
    "vidu",
    "pixverse",
    "heygen",
    "bria",
    "meshy",
    "tripo",
    "resemble",
    "playht",
    "inworld",
    "reducto",
    "exa",
    "tavily",
    "firecrawl",
    "sarvam",
    "sber",
    "huawei",
    "cloudflare",
    "pika",
    "reve",
    "hyper3d",
    "cartesia",
    "fishaudio",
    "hexgrad",
    "canopylabs",
    "baai",
}

# models.dev provider IDs to inspect (priority order: official first-party before gateways/hosts)
MODELS_DEV_OFFICIAL_PROVIDERS = [
    "openai",
    "anthropic",
    "google",
    "xai",
    "deepseek",
    "mistral",
    "alibaba",
    "alibaba-cn",
    "cohere",
    "perplexity",
    "moonshotai",
    "zai",
    "zhipuai",
    "minimax",
    "nvidia",
    "meta",
    "stepfun-ai",
    "volcengine",
    "xiaomi",
    "upstage",
    "inception",
    "liquid",
    "tencent-tokenhub",
    "google-vertex",
    "google-vertex-anthropic",
    "amazon-bedrock",
]

MODELS_DEV_ENRICH_ONLY_PROVIDERS = [
    "openrouter",
    "groq",
    "cerebras",
    "togetherai",
    "fireworks-ai",
    "deepinfra",
    "azure",
    "azure-cognitive-services",
]

# Known family detection rules (regex on canonical_key)
FAMILY_RULES: List[Tuple[str, str]] = [
    (r"(?:^|/)(?:dall-?e|gpt-image|chatgpt-image)", "dalle"),
    (r"(?:^|/)sora", "sora"),
    (r"codex", "codex"),
    (r"(?:^|/)whisper", "whisper"),
    (r"(?:^|/)(?:gpt|chatgpt|o1|o3|o4|text-embedding|tts-1|omni-moderation)", "gpt"),
    (r"(?:^|/)claude", "claude"),
    (r"(?:^|/)imagen", "imagen"),
    (r"(?:^|/)veo", "veo"),
    (r"(?:^|/)lyria", "lyria"),
    (r"(?:^|/)gemma", "gemma"),
    (r"(?:^|/)(?:gemini|nano-banana|chirp)", "gemini"),
    (r"(?:^|/)(?:wan\d|wan-)", "wan"),
    (r"(?:^|/)(?:qwen|qwq|qvq|happyhorse|happy-horse)", "qwen"),
    (r"(?:^|/)deepseek", "deepseek"),
    (r"(?:^|/)llama|codellama", "llama"),
    (r"(?:^|/)(?:mistral|mixtral|codestral|devstral|pixtral|ministral|magistral|voxtral|mathstral|leanstral|saba)", "mistral"),
    (r"(?:^|/)grok", "grok"),
    (r"(?:^|/)flux", "flux"),
    (r"(?:^|/)(?:sd3|sdxl|stable-diffusion|stable-image|stable-|ssd-1b)", "sd"),
    (r"(?:^|/)kimi", "kimi"),
    (r"(?:^|/)(?:glm|chatglm|cogview|cogvideo)", "glm"),
    (r"(?:^|/)(?:seedream|seedance|seed3d|dreamina|doubao|dola|omni-human|dreamactor|seed-)", "doubao"),
    (r"(?:^|/)(?:hailuo|minimax|speech-02|speech-2|abab)", "hailuo"),
    (r"(?:^|/)kling", "kling"),
    (r"(?:^|/)(?:gen-?[34]|aleph|runway)", "runway"),
    (r"(?:^|/)(?:ray|dream-machine|luma)", "luma"),
    (r"(?:^|/)vidu", "vidu"),
    (r"(?:^|/)pixverse", "pixverse"),
    (r"(?:^|/)ideogram", "ideogram"),
    (r"(?:^|/)recraft", "recraft"),
    (r"(?:^|/)(?:eleven|scribe)", "elevenlabs"),
    (r"(?:^|/)polly", "polly"),
    (r"(?:^|/)nova", "nova"),
    (r"(?:^|/)titan", "titan"),
    (r"(?:^|/)(?:command|aya|rerank-)", "command"),
    (r"(?:^|/)sonar", "sonar"),
    (r"(?:^|/)hunyuan|hy\d", "hunyuan"),
    (r"(?:^|/)ernie", "ernie"),
    (r"(?:^|/)(?:phi-|mai-)", "phi"),
    (r"(?:^|/)granite", "granite"),
    (r"(?:^|/)nemotron", "nemotron"),
    (r"(?:^|/)jamba", "jamba"),
    (r"(?:^|/)ltx", "ltx"),
    (r"(?:^|/)voyage", "voyage"),
    (r"(?:^|/)jina", "jina"),
    (r"(?:^|/)meshy", "meshy"),
    (r"(?:^|/)tripo", "tripo"),
    (r"(?:^|/)bria", "bria"),
    (r"(?:^|/)chatterbox", "chatterbox"),
    (r"(?:^|/)marengo|pegasus", "marengo"),
    (r"(?:^|/)mimo", "mimo"),
    (r"(?:^|/)step-", "step"),
    (r"(?:^|/)solar", "solar"),
    (r"(?:^|/)lfm", "lfm"),
    (r"(?:^|/)mercury", "mercury"),
    (r"(?:^|/)olmo|molmo", "olmo"),
    (r"(?:^|/)palmyra", "palmyra"),
    (r"(?:^|/)arctic", "arctic"),
    (r"(?:^|/)hermes", "hermes"),
    (r"(?:^|/)kokoro", "kokoro"),
    (r"(?:^|/)sonic", "sonic"),
    (r"(?:^|/)orpheus", "orpheus"),
    (r"(?:^|/)fish-", "fish"),
    (r"(?:^|/)deepgram", "deepgram"),
    (r"(?:^|/)universal-|assemblyai", "assemblyai"),
    (r"(?:^|/)heygen", "heygen"),
    (r"(?:^|/)bge", "bge"),
    (r"(?:^|/)e5-", "e5"),
]

# Known flagship open-weight parameter sizes when omitted from model slug
# Tuple: (total_b, active_b_or_None, is_moe)
KNOWN_OPEN_WEIGHT_PARAMS: Dict[str, Tuple[float, Optional[float], bool]] = {
    "deepseek/deepseek-r1": (671.0, 37.0, True),
    "deepseek/deepseek-r1-0528": (671.0, 37.0, True),
    "deepseek/deepseek-v3": (671.0, 37.0, True),
    "deepseek/deepseek-v3-0324": (671.0, 37.0, True),
    "deepseek/deepseek-v3.1": (671.0, 37.0, True),
    "deepseek/deepseek-v3.2": (685.0, 37.0, True),
    "deepseek/deepseek-chat": (671.0, 37.0, True),
    "deepseek/deepseek-reasoner": (671.0, 37.0, True),
    "moonshot/kimi-k2": (1000.0, 32.0, True),
    "moonshot/kimi-k2-instruct": (1000.0, 32.0, True),
    "moonshot/kimi-k2-thinking": (1000.0, 32.0, True),
    "moonshot/kimi-k2.5": (1000.0, 32.0, True),
    "meta/llama-4-scout": (109.0, 17.0, True),
    "meta/llama-4-maverick": (400.0, 17.0, True),
    "bfl/flux-dev": (12.0, None, False),
    "bfl/flux-schnell": (12.0, None, False),
    "bfl/flux-1-dev": (12.0, None, False),
    "bfl/flux-1-schnell": (12.0, None, False),
    "bfl/flux-2-dev": (32.0, None, False),
    "stability/sd3.5-large": (8.1, None, False),
    "stability/sd3.5-large-turbo": (8.1, None, False),
    "stability/sd3.5-medium": (2.5, None, False),
    "stability/stable-diffusion-xl-v1": (3.5, None, False),
    "stability/stable-diffusion-xl-base-1.0": (3.5, None, False),
    "openai/whisper-large-v3": (1.55, None, False),
    "openai/whisper-large-v3-turbo": (0.81, None, False),
    "openai/gpt-oss-120b": (117.0, 5.1, True),
    "openai/gpt-oss-20b": (21.0, 3.6, True),
    "zhipu/glm-4.5": (355.0, 32.0, True),
    "zhipu/glm-4.5-air": (106.0, 12.0, True),
    "zhipu/glm-4.6": (355.0, 32.0, True),
    "zhipu/glm-4.7": (358.0, 32.0, True),
    "zhipu/glm-5": (744.0, 40.0, True),
    "minimax/minimax-m1": (456.0, 45.9, True),
    "minimax/minimax-m2": (230.0, 10.0, True),
    "minimax/minimax-m2.5": (230.0, 10.0, True),
    "alibaba/qwen3-coder": (480.0, 35.0, True),
    "alibaba/qwen3-max": (1000.0, None, True),
    "alibaba/qwq-32b": (32.5, None, False),
    "mistral/mistral-large-2411": (123.0, None, False),
    "mistral/codestral-2501": (22.0, None, False),
    "mistral/devstral-small": (24.0, None, False),
    "mistral/pixtral-12b": (12.0, None, False),
    "mistral/pixtral-large": (124.0, None, False),
    "cohere/command-a": (111.0, None, False),
    "cohere/command-r-plus": (104.0, None, False),
    "cohere/command-r": (35.0, None, False),
    "hexgrad/kokoro-82m": (0.082, None, False),
    "baai/bge-m3": (0.57, None, False),
}

# Known open-weight model slugs/prefixes (for LiteLLM entries that lack is_open_weight)
OPEN_WEIGHT_PATTERNS = [
    r"(?:^|/)llama-?[234]|codellama",
    r"(?:^|/)gemma-?[234]",
    r"(?:^|/)qwen[234]|(?:^|/)qwq|(?:^|/)qwen-image",
    r"(?:^|/)deepseek-(?:r1|v[234]|coder|ocr)",
    r"(?:^|/)gpt-oss",
    r"(?:^|/)mixtral|(?:^|/)mistral-7b|(?:^|/)mistral-nemo|(?:^|/)mistral-small-3|(?:^|/)devstral|(?:^|/)pixtral-12b|(?:^|/)ministral|(?:^|/)magistral-small|(?:^|/)voxtral",
    r"(?:^|/)phi-[34]",
    r"(?:^|/)granite-",
    r"(?:^|/)nemotron-",
    r"(?:^|/)flux-(?:1-)?(?:dev|schnell)|flux-2-dev|flux-2-klein|flux-kontext-dev",
    r"(?:^|/)sd3\.?5|stable-diffusion-xl|ssd-1b",
    r"(?:^|/)wan-?2\.[12]|(?:^|/)ltx-",
    r"(?:^|/)whisper-large",
    r"(?:^|/)chatterbox|(?:^|/)kokoro|(?:^|/)orpheus",
    r"(?:^|/)hunyuan-?3d|(?:^|/)hunyuan-video",
    r"(?:^|/)kimi-k2(?:\.5)?(?:-|$)",
    r"(?:^|/)glm-4\.[567]|(?:^|/)glm-5(?:\.|$)",
    r"(?:^|/)minimax-m[12]",
    r"(?:^|/)bge-|(?:^|/)e5-|(?:^|/)jina-embeddings-v[23]|(?:^|/)jina-reranker-v[23]",
    r"(?:^|/)command-r|(?:^|/)aya-expanse|(?:^|/)aya-vision",
    r"(?:^|/)olmo|(?:^|/)molmo|(?:^|/)hermes-|(?:^|/)smollm|(?:^|/)arctic-embed|(?:^|/)dbrx",
    r"(?:^|/)z-image",
]
OPEN_WEIGHT_RE = re.compile("|".join(OPEN_WEIGHT_PATTERNS), re.IGNORECASE)

# ---------------------------------------------------------------------------
# Helpers: HTTP Fetching & Alias Loading
# ---------------------------------------------------------------------------


def load_provider_aliases() -> Dict[str, str]:
    aliases = dict(BASE_PROVIDER_ALIASES)
    if ORG_ALIASES_PATH.exists():
        try:
            data = json.loads(ORG_ALIASES_PATH.read_text(encoding="utf-8"))
            raw_map = data.get("org_aliases") if isinstance(data, dict) else None
            if isinstance(raw_map, dict):
                for k, v in raw_map.items():
                    if isinstance(k, str) and isinstance(v, str):
                        aliases[k.lower().strip()] = v.lower().strip()
        except Exception as exc:
            print(f"[warn] Could not read {ORG_ALIASES_PATH}: {exc}", file=sys.stderr)
    return aliases


def fetch_json(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    cache_path: Optional[Path] = None,
    retries: int = 3,
    timeout: int = 60,
) -> Any:
    if cache_path and cache_path.exists():
        print(f"[cache] Reading {cache_path.name} ({cache_path.stat().st_size:,} bytes)")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(raw)
            print(f"[fetch] {url} -> {len(raw):,} bytes")
            return json.loads(raw.decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt < retries:
                wait = 2 ** attempt
                print(f"[retry {attempt}/{retries}] {url} failed ({exc}), sleeping {wait}s...", file=sys.stderr)
                time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_err}")


def safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (ValueError, TypeError):
        return None


def safe_int(val: Any) -> Optional[int]:
    f = safe_float(val)
    if f is None or f < 0:
        return None
    return int(round(f))


def round_price(val: Optional[float]) -> Optional[float]:
    if val is None or val < 0:
        return None
    if val == 0:
        return 0.0
    if val >= 1.0:
        return round(val, 4)
    if val >= 0.01:
        return round(val, 5)
    return round(val, 6)


def normalize_date_yyyy_mm_dd(val: Any) -> Optional[str]:
    if not val:
        return None
    s = str(val).strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m2 = re.match(r"^(\d{4})-(\d{2})$", s)
    if m2:
        return f"{m2.group(1)}-{m2.group(2)}-01"
    return None


def normalize_knowledge_cutoff(val: Any) -> Optional[str]:
    if not val:
        return None
    s = str(val).strip()
    m = re.match(r"^(\d{4})-(\d{2})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    m2 = re.match(r"^(\d{4})$", s)
    if m2:
        return f"{m2.group(1)}-01"
    return None


def is_past_or_present(date_str: Optional[str], today_iso: str) -> bool:
    norm = normalize_date_yyyy_mm_dd(date_str)
    if not norm:
        return False
    return norm <= today_iso


def slugify_segment(s: str) -> str:
    s = s.strip().lower()
    s = s.replace("_", "-").replace(" ", "-")
    s = re.sub(r"[^a-z0-9.\-]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s


def prettify_name(slug: str, provider: str) -> str:
    """Create a clean human-readable model name from a slug."""
    s = slug.split("/")[-1]
    tokens = re.split(r"[-_]+", s)
    acronyms = {
        "gpt", "ai", "vl", "vlm", "llm", "tts", "stt", "ocr", "hd", "sd", "sdxl",
        "xl", "oss", "glm", "r1", "v1", "v2", "v3", "v4", "v5", "o1", "o3", "o4",
        "r2v", "t2v", "i2v", "t2i", "i2i", "3d", "2d", "fp8", "bf16", "gguf",
        "ltx", "lfm", "mai", "bge", "e5", "dbrx", "qwq", "qvq", "mimo", "sql",
        "api", "pro", "max", "mini", "nano", "lite", "fast", "ultra", "turbo",
    }
    special = {
        "gpt": "GPT",
        "chatgpt": "ChatGPT",
        "dall": "DALL",
        "dalle": "DALL-E",
        "claude": "Claude",
        "gemini": "Gemini",
        "gemma": "Gemma",
        "imagen": "Imagen",
        "veo": "Veo",
        "lyria": "Lyria",
        "qwen": "Qwen",
        "qwen2": "Qwen2",
        "qwen2.5": "Qwen2.5",
        "qwen3": "Qwen3",
        "qwen3.5": "Qwen3.5",
        "qwen4": "Qwen4",
        "qwq": "QwQ",
        "qvq": "QVQ",
        "deepseek": "DeepSeek",
        "llama": "Llama",
        "codellama": "Code Llama",
        "mistral": "Mistral",
        "mixtral": "Mixtral",
        "codestral": "Codestral",
        "devstral": "Devstral",
        "pixtral": "Pixtral",
        "voxtral": "Voxtral",
        "magistral": "Magistral",
        "ministral": "Ministral",
        "leanstral": "Leanstral",
        "grok": "Grok",
        "flux": "FLUX",
        "kimi": "Kimi",
        "glm": "GLM",
        "minimax": "MiniMax",
        "hailuo": "Hailuo",
        "seedream": "Seedream",
        "seedance": "Seedance",
        "seed3d": "Seed3D",
        "doubao": "Doubao",
        "hunyuan": "Hunyuan",
        "ernie": "ERNIE",
        "nemotron": "Nemotron",
        "granite": "Granite",
        "command": "Command",
        "aya": "Aya",
        "sonar": "Sonar",
        "kling": "Kling",
        "vidu": "Vidu",
        "pixverse": "PixVerse",
        "ideogram": "Ideogram",
        "recraft": "Recraft",
        "eleven": "Eleven",
        "elevenlabs": "ElevenLabs",
        "whisper": "Whisper",
        "sora": "Sora",
        "nova": "Nova",
        "titan": "Titan",
        "polly": "Polly",
        "jamba": "Jamba",
        "phi": "Phi",
        "mai": "MAI",
        "voyage": "Voyage",
        "jina": "Jina",
        "wan": "Wan",
        "ltx": "LTX",
        "meshy": "Meshy",
        "tripo": "Tripo",
        "bria": "Bria",
        "fibo": "Fibo",
        "chatterbox": "Chatterbox",
        "kokoro": "Kokoro",
        "orpheus": "Orpheus",
        "sonic": "Sonic",
        "olmo": "OLMo",
        "molmo": "Molmo",
        "mimo": "MiMo",
        "solar": "Solar",
        "lfm": "LFM",
        "deepgram": "Deepgram",
        "assemblyai": "AssemblyAI",
        "soniox": "Soniox",
        "marengo": "Marengo",
        "sdxl": "SDXL",
        "sd3": "SD3",
        "sd3.5": "SD3.5",
        "o1": "o1",
        "o3": "o3",
        "o4": "o4",
        "tts": "TTS",
        "stt": "STT",
        "ocr": "OCR",
        "asr": "ASR",
        "vl": "VL",
        "hd": "HD",
        "3d": "3D",
        "ai": "AI",
        "oss": "OSS",
        "vlm": "VLM",
        "r1": "R1",
        "r2": "R2",
        "v2": "v2",
        "v3": "v3",
        "v4": "v4",
        "v5": "v5",
        "it": "Instruct",
    }
    out = []
    for t in tokens:
        if not t:
            continue
        tl = t.lower()
        if tl in special:
            out.append(special[tl])
        elif re.match(r"^\d+(?:\.\d+)?[bmt]$", tl):
            out.append(t.upper())
        elif re.match(r"^a\d+(?:\.\d+)?[bm]$", tl):
            out.append(t.upper())
        elif re.match(r"^\d+x\d+b$", tl):
            out.append(tl.replace("b", "B"))
        elif tl in acronyms and len(tl) <= 3:
            out.append(t.upper())
        else:
            out.append(t.capitalize())
    name = " ".join(out)
    name = name.replace("DALL E", "DALL-E").replace("GPT 4o", "GPT-4o")
    name = re.sub(r"\bGPT (\d)", r"GPT-\1", name)
    name = re.sub(r"\bGLM (\d)", r"GLM-\1", name)
    name = re.sub(r"\bFLUX (\d)", r"FLUX.\1", name)
    return name or slug


def clean_openrouter_name(name: str) -> str:
    """Strip redundant 'Provider: ' prefix from OpenRouter display names while keeping clean titles."""
    if not name:
        return ""
    if ": " in name:
        prefix, rest = name.split(": ", 1)
        if len(prefix) <= 28 and len(rest) >= 2:
            return rest.strip()
    return name.strip()


def infer_family(canonical_key: str, existing_family: Optional[str] = None) -> str:
    for pattern, fam in FAMILY_RULES:
        if re.search(pattern, canonical_key, re.IGNORECASE):
            return fam
    if existing_family:
        f = slugify_segment(existing_family)
        if f:
            return f
    slug = canonical_key.split("/", 1)[-1]
    first = re.split(r"[-_.]", slug)[0]
    return first or "other"


# ---------------------------------------------------------------------------
# Parameter Extraction & Hardware Estimation
# ---------------------------------------------------------------------------

def extract_params(
    canonical_key: str,
    name: str,
    hf_id: Optional[str] = None,
) -> Tuple[Optional[float], Optional[float], bool]:
    """Extract (params_total_b, params_active_b, is_moe) from known table or model ID/name regex."""
    if canonical_key in KNOWN_OPEN_WEIGHT_PARAMS:
        return KNOWN_OPEN_WEIGHT_PARAMS[canonical_key]

    text = f"{canonical_key} {hf_id or ''} {name}"

    # 1. Explicit MoE total + active: 35B-A3B, 235B-A22B, 480B-A35B, 2.4T-A95B, 1T-A32B
    m = re.search(
        r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*([tb])\s*[-_ /]*a(\d+(?:\.\d+)?)\s*([bm])(?![a-z0-9])",
        text,
        re.IGNORECASE,
    )
    if m:
        tot = float(m.group(1)) * (1000.0 if m.group(2).lower() == "t" else 1.0)
        act = float(m.group(3)) / (1000.0 if m.group(4).lower() == "m" else 1.0)
        if 0.1 <= tot <= 5000 and 0.05 <= act <= tot:
            return (round(tot, 2), round(act, 2), True)

    # 2. Expert-count MoE: 8x7B, 8x22B, 16x17B
    m = re.search(r"(?<![a-z0-9])(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*b(?![a-z0-9])", text, re.IGNORECASE)
    if m:
        n_exp = int(m.group(1))
        per_exp = float(m.group(2))
        if 2 <= n_exp <= 128 and 0.5 <= per_exp <= 100:
            if n_exp == 8 and abs(per_exp - 7) < 0.1:
                return (46.7, 12.9, True)
            if n_exp == 8 and abs(per_exp - 22) < 0.1:
                return (141.0, 39.0, True)
            tot = round(n_exp * per_exp * 0.82, 1)
            act = round(min(tot, per_exp * 2.0), 1)
            return (tot, act, True)

    # 3. Gemma-style effective size: e2b, e4b
    m = re.search(r"(?:^|[-_/ ])e(\d+(?:\.\d+)?)b(?![a-z0-9])", text, re.IGNORECASE)
    if m:
        val = float(m.group(1))
        if 0.5 <= val <= 100:
            return (round(val, 2), None, False)

    # 4. Standard billion/trillion param marker: 70B, 32B, 8B, 1.5B, 0.6B, 1.2T
    b_matches = re.findall(
        r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*([bt])(?![a-z0-9])",
        text,
        re.IGNORECASE,
    )
    candidates: List[float] = []
    for num_s, unit in b_matches:
        val = float(num_s) * (1000.0 if unit.lower() == "t" else 1.0)
        if 0.1 <= val <= 5000:
            candidates.append(val)
    if candidates:
        tot = max(candidates)
        is_moe = bool(re.search(r"\bmoe\b|maverick|scout|mixtral|a\d+b", text, re.IGNORECASE))
        return (round(tot, 2), None, is_moe)

    # 5. Million param marker: 300M, 82M, 560M
    m_matches = re.findall(
        r"(?<![a-z0-9.])(\d{2,3})\s*m(?![a-z0-9])",
        text,
        re.IGNORECASE,
    )
    for num_s in m_matches:
        val_m = float(num_s)
        if 10 <= val_m <= 999:
            return (round(val_m / 1000.0, 3), None, False)

    return (None, None, False)


def map_vram_to_tier(min_vram_gb: float, cpu_runnable: bool) -> str:
    if min_vram_gb <= 4.0 and cpu_runnable:
        return "cpu_friendly"
    if min_vram_gb <= 6.0:
        return "gpu_4_6gb"
    if min_vram_gb <= 12.0:
        return "gpu_8_12gb"
    if min_vram_gb <= 16.0:
        return "gpu_16gb"
    if min_vram_gb <= 24.0:
        return "gpu_24gb"
    if min_vram_gb <= 48.0:
        return "gpu_32_48gb"
    return "server_80gb_plus"


def round_apple_ram(needed_gb: float) -> int:
    for step in (8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512):
        if needed_gb <= step * 0.8:
            return step
    return 512


def estimate_hardware(
    is_open_weight: bool,
    primary_category: str,
    params_total_b: Optional[float],
    params_active_b: Optional[float],
    is_moe: bool,
) -> Dict[str, Any]:
    """Compute approximate +- PC hardware requirements matching CONTRACT.md Section 3."""
    empty_quants = {
        "fp16_vram_gb": None,
        "q8_vram_gb": None,
        "q4_vram_gb": None,
        "iq4_vram_gb": None,
    }
    if not is_open_weight:
        return {
            "runnable_locally": False,
            "tier": "cloud_only",
            "min_vram_gb": None,
            "recommended_vram_gb": None,
            "min_ram_gb": None,
            "disk_gb": None,
            "cpu_runnable": False,
            "apple_silicon_ram_gb": None,
            "moe_cpu_offload_friendly": False,
            "quantizations": empty_quants,
        }

    if params_total_b is None:
        if primary_category in ("embeddings", "rerank", "audio_stt", "audio_tts", "classification", "translation", "ocr_document"):
            tier = "cpu_friendly"
            cpu_ok = True
        elif primary_category in ("image_generation", "image_editing"):
            tier = "gpu_16gb"
            cpu_ok = False
        elif primary_category in ("video_generation", "model_3d"):
            tier = "gpu_24gb"
            cpu_ok = False
        else:
            tier = "gpu_24gb"
            cpu_ok = False
        return {
            "runnable_locally": True,
            "tier": tier,
            "min_vram_gb": None,
            "recommended_vram_gb": None,
            "min_ram_gb": None,
            "disk_gb": None,
            "cpu_runnable": cpu_ok,
            "apple_silicon_ram_gb": None,
            "moe_cpu_offload_friendly": False,
            "quantizations": empty_quants,
        }

    p = params_total_b
    if primary_category in ("embeddings", "rerank", "classification", "audio_classification", "translation", "ocr_document", "audio_stt", "audio_tts", "vision_detection", "vision_segmentation", "vision_depth"):
        fp16 = round(p * 2.1 + 0.3, 1)
        q8 = round(p * 1.1 + 0.25, 1)
        q4 = round(p * 0.65 + 0.2, 1)
        iq4 = round(p * 0.58 + 0.2, 1)
        min_vram = q4 if p > 1.5 else fp16
        rec_vram = fp16 if p <= 2.0 else q8
        min_ram = round(max(4.0, fp16 * 1.6 + 1.5), 1)
        disk = round(max(0.2, p * 1.1 if p <= 2.0 else p * 0.7), 1)
        cpu_runnable = p <= 4.0
        moe_offload = False
    elif primary_category in ("image_generation", "image_editing"):
        enc_overhead = 3.5 if p >= 5.0 else 1.5
        fp16 = round(p * 2.1 + enc_overhead, 1)
        q8 = round(p * 1.15 + enc_overhead * 0.75, 1)
        q4 = round(p * 0.65 + enc_overhead * 0.6, 1)
        iq4 = round(p * 0.58 + enc_overhead * 0.5, 1)
        min_vram = q4
        rec_vram = q8
        min_ram = round(max(12.0, q4 * 1.6 + 4.0), 1)
        disk = round(max(2.0, p * 0.9), 1)
        cpu_runnable = False
        moe_offload = False
    elif primary_category in ("video_generation", "model_3d"):
        overhead = 6.0 if p >= 5.0 else 3.0
        fp16 = round(p * 2.2 + overhead, 1)
        q8 = round(p * 1.2 + overhead * 0.8, 1)
        q4 = round(p * 0.7 + overhead * 0.65, 1)
        iq4 = round(p * 0.62 + overhead * 0.6, 1)
        min_vram = q4
        rec_vram = q8
        min_ram = round(max(16.0, q4 * 1.8 + 6.0), 1)
        disk = round(max(3.0, p * 1.0), 1)
        cpu_runnable = False
        moe_offload = False
    else:
        kv_overhead = 0.8 if p <= 14 else (2.0 if p <= 75 else 4.0)
        if primary_category == "multimodal_vlm":
            kv_overhead += 1.0
        fp16 = round(p * 2.1 + kv_overhead, 1)
        q8 = round(p * 1.12 + kv_overhead * 0.85, 1)
        q4 = round(p * 0.62 + kv_overhead * 0.75, 1)
        iq4 = round(p * 0.55 + kv_overhead * 0.7, 1)
        moe_offload = bool(is_moe and params_active_b is not None and params_active_b <= 15.0 and p >= 15.0)
        if moe_offload and params_active_b is not None:
            min_vram = round(max(4.0, min(iq4, params_active_b * 1.4 + 2.5)), 1)
            rec_vram = q4
            min_ram = round(max(16.0, p * 0.72 + 4.0), 1)
        else:
            min_vram = iq4
            rec_vram = q8 if p <= 14.0 else q4
            min_ram = round(max(4.0, q4 * 1.4 + 2.0), 1)
        disk = round(max(0.4, p * 0.65), 1)
        cpu_runnable = bool(p <= 9.0 or (moe_offload and params_active_b is not None and params_active_b <= 4.0 and p <= 40.0))

    tier = map_vram_to_tier(min_vram, cpu_runnable)
    apple_ram = round_apple_ram(q4 + 2.0)

    return {
        "runnable_locally": True,
        "tier": tier,
        "min_vram_gb": min_vram,
        "recommended_vram_gb": rec_vram,
        "min_ram_gb": min_ram,
        "disk_gb": disk,
        "cpu_runnable": cpu_runnable,
        "apple_silicon_ram_gb": apple_ram,
        "moe_cpu_offload_friendly": moe_offload,
        "quantizations": {
            "fp16_vram_gb": fp16,
            "q8_vram_gb": q8,
            "q4_vram_gb": q4,
            "iq4_vram_gb": iq4,
        },
    }


def infer_license(canonical_key: str, is_open_weight: bool) -> Dict[str, Any]:
    if not is_open_weight:
        return {"name": "Proprietary", "group": "proprietary", "commercial_use": True}
    k = canonical_key.lower()
    if "/gemma" in k:
        return {"name": "Gemma", "group": "custom_open_weight", "commercial_use": True}
    if "/llama-4" in k:
        return {"name": "Llama-4", "group": "custom_open_weight", "commercial_use": True}
    if "/llama-3" in k:
        return {"name": "Llama-3.1", "group": "custom_open_weight", "commercial_use": True}
    if "/llama-2" in k or "/codellama" in k:
        return {"name": "Llama-2", "group": "custom_open_weight", "commercial_use": True}
    if "deepseek/" in k or "moonshot/" in k or "/phi-" in k or "/whisper" in k or "/chatterbox" in k:
        return {"name": "MIT", "group": "permissive_oss", "commercial_use": True}
    if any(x in k for x in ("alibaba/", "/qwen", "/wan", "/gpt-oss", "/granite", "/olmo", "/molmo", "/glm-", "/minimax-m", "/flux-schnell", "/flux-1-schnell", "/bge-", "/jina-", "/arctic-", "/smollm", "/kokoro", "/z-image", "/orpheus")):
        return {"name": "Apache-2.0", "group": "permissive_oss", "commercial_use": True}
    if "mistral/" in k:
        if any(x in k for x in ("large", "codestral", "pixtral-large")):
            return {"name": "MRL", "group": "non_commercial", "commercial_use": False}
        return {"name": "Apache-2.0", "group": "permissive_oss", "commercial_use": True}
    if "/flux-dev" in k or "/flux-1-dev" in k or "/flux-2-dev" in k or "/flux-kontext-dev" in k:
        return {"name": "FLUX-Non-Commercial", "group": "non_commercial", "commercial_use": False}
    if "stability/" in k or "/sd3.5" in k:
        return {"name": "Stability-Community", "group": "custom_open_weight", "commercial_use": True}
    if "cohere/" in k:
        return {"name": "CC-BY-NC-4.0", "group": "non_commercial", "commercial_use": False}
    if "nvidia/" in k:
        return {"name": "NVIDIA-Open-Model", "group": "custom_open_weight", "commercial_use": True}
    return {"name": "Unknown", "group": "unknown", "commercial_use": True}


# ---------------------------------------------------------------------------
# Pricing Tier & Sort Price Calculation
# ---------------------------------------------------------------------------

def finalize_pricing(pricing: Dict[str, Any], primary_category: str = "llm") -> Dict[str, Any]:
    """Compute billing_type, sort_price_usd, is_free, and tier consistently."""
    inp = pricing.get("input_per_1m_tokens")
    out = pricing.get("output_per_1m_tokens")
    per_img = pricing.get("per_image")
    per_vid = pricing.get("per_video_second")
    per_aud = pricing.get("per_audio_minute")
    per_chr = pricing.get("per_1m_chars")
    per_pg = pricing.get("per_page")
    per_1k = pricing.get("per_1k_queries")

    # Clear misplaced per_image on non-image audio/music/3D models
    if primary_category in ("audio_music", "model_3d", "audio_tts", "audio_stt") and per_img is not None:
        if per_1k is None and primary_category in ("audio_music", "model_3d"):
            per_1k = round_price(per_img * 1000.0)
            pricing["per_1k_queries"] = per_1k
        per_img = None
        pricing["per_image"] = None

    billing_type = pricing.get("billing_type") or "unknown"
    sort_price: Optional[float] = None
    is_free = bool(pricing.get("is_free"))

    if per_vid is not None and per_vid > 0:
        billing_type = "per_second"
        sort_price = per_vid
        is_free = False
    elif per_img is not None and per_img > 0 and (
        primary_category in ("image_generation", "image_editing") or inp is None or inp == 0 or billing_type == "per_image"
    ):
        billing_type = "per_image"
        sort_price = per_img
        is_free = False
    elif per_pg is not None and per_pg > 0:
        billing_type = "per_page"
        sort_price = per_pg
        is_free = False
    elif per_aud is not None and per_aud > 0:
        billing_type = "per_minute"
        sort_price = per_aud
        is_free = False
    elif per_chr is not None and per_chr > 0:
        billing_type = "per_char"
        sort_price = per_chr
        is_free = False
    elif per_1k is not None and per_1k > 0 and (
        primary_category in ("audio_music", "model_3d", "rerank", "search_agent") or inp is None or inp == 0
    ):
        billing_type = "per_query"
        sort_price = per_1k
        is_free = False
    elif inp is not None or out is not None:
        i_val = inp if inp is not None else 0.0
        o_val = out if out is not None else 0.0
        if i_val == 0.0 and o_val == 0.0:
            if not any(x and x > 0 for x in (per_img, per_vid, per_aud, per_chr, per_pg, per_1k)):
                billing_type = "free"
                sort_price = 0.0
                is_free = True
            else:
                billing_type = "per_token"
                sort_price = 0.0
        else:
            billing_type = "per_token"
            if o_val > 0 and i_val > 0:
                sort_price = round((i_val + 3.0 * o_val) / 4.0, 5)
            else:
                sort_price = round(max(i_val, o_val), 5)
            is_free = False
    elif is_free:
        billing_type = "free"
        sort_price = 0.0
    else:
        billing_type = "unknown"
        sort_price = None

    if is_free or billing_type == "free":
        tier = "free"
    elif sort_price is None:
        tier = "unknown"
    elif billing_type == "per_token":
        if sort_price <= 0.30:
            tier = "ultra_cheap"
        elif sort_price <= 1.50:
            tier = "budget"
        elif sort_price <= 8.00:
            tier = "mid"
        else:
            tier = "premium"
    elif billing_type == "per_image":
        if sort_price <= 0.01:
            tier = "ultra_cheap"
        elif sort_price <= 0.04:
            tier = "budget"
        elif sort_price <= 0.10:
            tier = "mid"
        else:
            tier = "premium"
    elif billing_type == "per_second":
        if sort_price <= 0.03:
            tier = "ultra_cheap"
        elif sort_price <= 0.08:
            tier = "budget"
        elif sort_price <= 0.20:
            tier = "mid"
        else:
            tier = "premium"
    elif billing_type == "per_minute":
        if sort_price <= 0.003:
            tier = "ultra_cheap"
        elif sort_price <= 0.01:
            tier = "budget"
        elif sort_price <= 0.03:
            tier = "mid"
        else:
            tier = "premium"
    elif billing_type == "per_char":
        if sort_price <= 5.0:
            tier = "ultra_cheap"
        elif sort_price <= 20.0:
            tier = "budget"
        elif sort_price <= 60.0:
            tier = "mid"
        else:
            tier = "premium"
    elif billing_type == "per_page":
        if sort_price <= 0.002:
            tier = "ultra_cheap"
        elif sort_price <= 0.005:
            tier = "budget"
        elif sort_price <= 0.015:
            tier = "mid"
        else:
            tier = "premium"
    elif billing_type == "per_query":
        if sort_price <= 1.0:
            tier = "ultra_cheap"
        elif sort_price <= 5.0:
            tier = "budget"
        elif sort_price <= 20.0:
            tier = "mid"
        else:
            tier = "premium"
    else:
        tier = "unknown"

    pricing["billing_type"] = billing_type
    pricing["tier"] = tier
    pricing["is_free"] = is_free
    pricing["currency"] = "USD"
    pricing["sort_price_usd"] = round_price(sort_price) if sort_price is not None else None
    return pricing


# ---------------------------------------------------------------------------
# Category & Tasks Classifier
# ---------------------------------------------------------------------------

MUSIC_RE = re.compile(
    r"(?:^|[-/])(?:lyria|suno|udio|musicgen|mmaudio|stable-audio|ace-step|music-video|music-gen|sound-effects?|cassette)(?:[-.]|$)",
    re.IGNORECASE,
)


def classify_model(
    canonical_key: str,
    name: str,
    hint_mode: Optional[str],
    modalities_in: Set[str],
    modalities_out: Set[str],
    capabilities: Dict[str, bool],
    mandatory_reasoning: bool = False,
    extra_tasks: Optional[Set[str]] = None,
) -> Tuple[str, List[str], str]:
    """Return (primary_category, sorted tasks list, architecture)."""
    k = canonical_key.lower()
    slug = k.split("/", 1)[-1]
    nl = (name or "").lower()
    tasks: Set[str] = set(extra_tasks or ())

    # 1. Explicit 3D
    if (
        hint_mode == "model_3d"
        or k.startswith(("meshy/", "tripo/", "hyper3d/"))
        or any(w in slug for w in ("hunyuan3d", "hunyuan-3d", "seed3d", "rodin", "trellis", "3d-"))
        or "3d" in modalities_out
    ):
        tasks.add("text_to_3d")
        if "image" in modalities_in:
            tasks.add("image_to_3d")
        return ("model_3d", sorted(tasks), "diffusion_transformer")

    # 2. Music / Sound Effects (word-boundary safe so 'audio' NEVER matches 'udio'!)
    if hint_mode == "audio_music" or MUSIC_RE.search(slug):
        tasks.add("music_generation")
        if "sound" in slug or "mmaudio" in slug:
            tasks.add("sound_effects")
        return ("audio_music", sorted(tasks), "diffusion_transformer")

    # 3. Moderation / Safety
    if (
        hint_mode == "moderation"
        or any(w in slug for w in ("moderation", "llama-guard", "shieldgemma", "safeguard", "safety-guard"))
    ):
        tasks.add("moderation")
        return ("moderation_safety", sorted(tasks), "transformer")

    # 4. OCR & Document Understanding
    if (
        hint_mode in ("ocr", "extraction")
        or any(w in slug for w in ("-ocr", "ocr-", "document-ai", "doc-intelligence", "parse-v", "parse-legacy", "clairic", "prebuilt-read", "prebuilt-layout", "prebuilt-document"))
        or slug == "ocr"
    ):
        tasks.update({"ocr", "document_qa"})
        return ("ocr_document", sorted(tasks), "transformer")

    # 5. Rerank
    if hint_mode in ("rerank", "reranking") or "rerank" in slug or "semantic-ranker" in slug or "llama-rank" in slug:
        tasks.add("reranking")
        return ("rerank", sorted(tasks), "encoder")

    # 6. Embeddings
    if (
        hint_mode == "embedding"
        or "embedding" in modalities_out
        or (
            any(w in slug for w in ("embed", "voyage-", "bge-", "e5-", "text-embedding", "marengo", "titan-embed", "arctic-embed", "uae-large"))
            and "rerank" not in slug
        )
    ):
        tasks.add("embeddings")
        return ("embeddings", sorted(tasks), "encoder")

    # 7. Search / Web Agent
    if (
        hint_mode == "search"
        or k.startswith(("exa/", "tavily/", "firecrawl/", "linkup/", "parallel/", "seltz/", "serper/", "searxng/", "dataforseo/", "webiq/", "apiserpent/", "duckduckgo/", "you/"))
        or slug in ("search", "deep-search", "deep_search")
        or (k.startswith("perplexity/") and ("sonar" in slug or "deep-research" in slug or "search" in slug))
    ):
        tasks.update({"web_search", "agents"})
        return ("search_agent", sorted(tasks), "transformer")

    # 8. Speech-to-Text (STT) — check BEFORE realtime so streaming STT models stay in audio_stt
    if (
        hint_mode in ("audio_transcription", "transcription")
        or any(w in slug for w in ("whisper", "transcribe", "-stt", "stt-", "-asr", "granite-speech", "azure-stt", "scribe", "zoom-scribe"))
        or k.startswith(("deepgram/", "assemblyai/", "soniox/"))
    ):
        tasks.add("stt")
        return ("audio_stt", sorted(tasks), "whisper" if "whisper" in slug else "transformer")

    # 9. Text-to-Speech (TTS) — check BEFORE realtime so streaming TTS models stay in audio_tts
    if (
        hint_mode in ("audio_speech", "speech")
        or any(w in slug for w in ("-tts", "tts-", "speech-02", "speech-2.", "chatterbox", "kokoro", "orpheus", "play-dialog", "timbre-", "text-to-speech", "eleven-", "eleven_", "polly-", "chirp", "studiovoice"))
        or k.startswith(("elevenlabs/", "playht/", "inworld/", "gnani/", "gradium/", "cartesia/", "fishaudio/", "canopylabs/", "hexgrad/"))
    ):
        tasks.add("tts")
        if any(w in slug for w in ("clone", "chatterbox", "eleven", "dubbing", "fish")):
            tasks.add("voice_cloning")
        return ("audio_tts", sorted(tasks), "vits" if "kokoro" in slug else "transformer")

    # 10. Realtime Voice / Conversational Audio-to-Audio
    if (
        hint_mode == "realtime"
        or any(w in slug for w in ("gpt-realtime", "gpt-live", "gemini-live", "native-audio", "nova-sonic", "nova-2-sonic", "nova-2-5-sonic", "gpt-audio", "gpt-4o-audio", "gpt-4o-mini-audio", "grok-voice", "muse-realtime-voice", "voxtral-mini-realtime", "stepaudio-2.5-chat", "stepaudio-3-chat", "voice-agent", "gemini-3.1-flash-live", "gemini-3.5-live", "gemini-3.8-live", "gemini-4-live"))
    ):
        tasks.add("realtime_voice")
        if "translate" in slug:
            tasks.add("translation")
        return ("audio_realtime", sorted(tasks), "transformer")

    # 11. Video Generation
    if (
        hint_mode in ("video_generation", "video")
        or "video" in modalities_out
        or k.startswith(("kling/", "vidu/", "pixverse/", "heygen/", "lightricks/", "luma/", "pika/"))
        and "image" not in slug
        or any(w in slug for w in ("sora", "veo", "seedance", "kling-video", "hailuo", "happyhorse", "happy-horse", "wan-2", "wan-3", "ltx-", "grok-imagine-video", "gen4-turbo", "gen4.5", "aleph", "omni-human", "dreamactor", "video-erase", "video-remove", "video-increase", "video-background"))
    ):
        if "image_to_video" not in tasks and "text_to_video" not in tasks:
            tasks.add("text_to_video")
        if "image" in modalities_in or any(w in slug for w in ("i2v", "image-to-video", "seedance", "veo", "wan", "kling", "hailuo", "ray", "ltx")):
            tasks.add("image_to_video")
        return ("video_generation", sorted(tasks), "diffusion_transformer")

    # 12. Image Editing
    if (
        hint_mode == "image_edit"
        or any(w in slug for w in ("kontext", "image-edit", "fibo-edit", "inpaint", "outpaint", "upscale", "remove-background", "replace-background", "background-remove", "background-replace", "erase", "recolor", "style-transfer", "object-removal", "pro-1.0-fill", "pro-1.0-expand", "virtual-try-on"))
    ):
        tasks.add("image_editing")
        if "inpaint" in slug or "fill" in slug or "erase" in slug:
            tasks.add("inpainting")
        if "upscale" in slug:
            tasks.add("upscaling")
        return ("image_editing", sorted(tasks), "diffusion_transformer")

    # 13. Image Generation
    if (
        hint_mode in ("image_generation", "image")
        or "image" in modalities_out
        or any(w in slug for w in ("dall-e", "gpt-image", "chatgpt-image", "imagen", "flux", "sd3", "sdxl", "stable-diffusion", "stable-image", "ssd-1b", "seedream", "dreamina", "ideogram", "recraft", "qwen-image", "grok-imagine-image", "nano-banana", "flash-image", "pro-image", "lite-image", "titan-image", "mai-image", "z-image", "krea-image", "muse-image", "gen4-image", "juggernaut", "playground-v2", "kling-image", "ernie-image", "glm-image", "hunyuan-image", "bria-3", "fibo-2"))
    ):
        tasks.add("text_to_image")
        if "image" in modalities_in:
            tasks.add("image_editing")
        arch = "diffusion_transformer" if any(w in slug for w in ("flux", "sd3", "imagen", "seedream", "qwen-image", "z-image")) else "diffusion"
        return ("image_generation", sorted(tasks), arch)

    # 14. Translation
    if any(w in slug for w in ("translate", "translategemma", "opus-mt", "nllb", "tower-", "qwen-mt")):
        tasks.add("translation")
        return ("translation", sorted(tasks), "transformer")

    # --- Text / LLM / Reasoning / Coding / Multimodal VLM ---
    tasks.add("chat")
    if capabilities.get("tool_use"):
        tasks.add("function_calling")
        tasks.add("agents")
    if capabilities.get("vision") or "image" in modalities_in:
        tasks.add("vision")
    if capabilities.get("reasoning"):
        tasks.add("reasoning")
    if capabilities.get("web_search"):
        tasks.add("web_search")

    # 15. Coding specialist
    if (
        any(w in slug for w in ("coder", "codestral", "devstral", "codex", "codellama", "starcoder", "code-", "-code", "swe-", "kat-coder", "olympiccoder", "deepcoder", "leanstral"))
        or k.startswith(("morph/", "cognition/", "vercel/", "relace/"))
    ):
        tasks.add("coding")
        return ("coding", sorted(tasks), "transformer")

    # 16. Dedicated Reasoning specialist (explicitly exclude 'non-reasoning'!)
    is_non_reasoning = "non-reasoning" in slug or "non-reasoning" in nl
    is_dedicated_reasoning = (not is_non_reasoning) and (
        mandatory_reasoning
        or bool(re.search(r"(?:^|[-/])(o1|o3|o4|r1|qwq|qvq|magistral|marco-o1)(?:[-.]|$)", slug))
        or any(w in slug for w in ("thinking", "reasoner", "-reasoning"))
    )
    if is_dedicated_reasoning:
        tasks.update({"reasoning", "math"})
        return ("reasoning", sorted(tasks), "transformer")

    # 17. Multimodal VLM specialist
    is_dedicated_vlm = (
        bool(re.search(r"(?:-vl(?:m)?\b|-vision\b|pixtral|llava|internvl|molmo|aria\b|omni\b|glm-4\.\dv)", slug))
        or ("image" in modalities_in and ("video" in modalities_in or "audio" in modalities_in))
    )
    if is_dedicated_vlm:
        tasks.add("vision")
        return ("multimodal_vlm", sorted(tasks), "transformer")

    # 18. Default: General LLM
    if any(w in nl for w in ("coding", "software engineering")):
        tasks.add("coding")
    return ("llm", sorted(tasks), "transformer")


# ---------------------------------------------------------------------------
# Record Builder & Merger Helpers
# ---------------------------------------------------------------------------

def make_empty_record(canonical_key: str, source_id: str, source: str, raw_provider: str, name: str) -> Dict[str, Any]:
    return {
        "canonical_key": canonical_key,
        "source_id": source_id,
        "sources": [source],
        "name": name,
        "family": infer_family(canonical_key),
        "raw_provider": raw_provider,
        "hugging_face_id": None,
        "openrouter_id": None,
        "primary_category": "llm",
        "tasks": [],
        "modalities": {
            "input": ["text"],
            "output": ["text"],
        },
        "capabilities": {
            "reasoning": False,
            "tool_use": False,
            "structured_output": False,
            "vision": False,
            "audio_in": False,
            "audio_out": False,
            "video_in": False,
            "video_out": False,
            "web_search": False,
            "fine_tunable": False,
        },
        "deployment": {
            "mode": "cloud",
            "availability": {
                "cloud_api": True,
                "local_weights": False,
                "web_app": False,
                "on_device_edge": False,
            },
            "is_open_weight": False,
            "local_formats": [],
            "local_variants": [],
        },
        "license": {
            "name": "Proprietary",
            "group": "proprietary",
            "commercial_use": True,
        },
        "specs": {
            "context_length": None,
            "max_output_tokens": None,
            "params_total_b": None,
            "params_active_b": None,
            "is_moe": False,
            "architecture": "transformer",
            "release_date": None,
            "knowledge_cutoff": None,
        },
        "pricing": {
            "billing_type": "unknown",
            "tier": "unknown",
            "is_free": False,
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
            "sort_price_usd": None,
            "hosted_providers": [],
        },
        "hardware": {
            "runnable_locally": False,
            "tier": "cloud_only",
            "min_vram_gb": None,
            "recommended_vram_gb": None,
            "min_ram_gb": None,
            "disk_gb": None,
            "cpu_runnable": False,
            "apple_silicon_ram_gb": None,
            "moe_cpu_offload_friendly": False,
            "quantizations": {
                "fp16_vram_gb": None,
                "q8_vram_gb": None,
                "q4_vram_gb": None,
                "iq4_vram_gb": None,
            },
        },
        "flags": {
            "is_deprecated": False,
            "is_uncensored": False,
            "requires_access_approval": False,
            "is_repack": False,
        },
        "metrics": {
            "hf_downloads": 0,
            "hf_likes": 0,
            "benchmarks": {},
        },
        "description_en": None,
        "description_uk": None,
        "links": {
            "homepage": None,
            "hugging_face": None,
            "openrouter": None,
            "docs": None,
            "ollama": None,
        },
        "tags": [],
    }


def add_hosted_provider(rec: Dict[str, Any], entry: Dict[str, Any]) -> None:
    prov = entry.get("provider")
    if not prov:
        return
    hp = rec["pricing"]["hosted_providers"]
    for existing in hp:
        if existing.get("provider") == prov:
            for k, v in entry.items():
                if v is not None and existing.get(k) is None:
                    existing[k] = v
            return
    clean = {k: v for k, v in entry.items() if v is not None}
    if len(clean) >= 1:
        hp.append(clean)


def add_source(rec: Dict[str, Any], src: str) -> None:
    if src not in rec["sources"]:
        rec["sources"].append(src)


def add_tag(rec: Dict[str, Any], tag: str) -> None:
    if tag and tag not in rec["tags"]:
        rec["tags"].append(tag)


def mark_open_weight(rec: Dict[str, Any], hf_id: Optional[str] = None) -> None:
    rec["deployment"]["is_open_weight"] = True
    rec["deployment"]["mode"] = "hybrid"
    rec["deployment"]["availability"]["cloud_api"] = True
    rec["deployment"]["availability"]["local_weights"] = True
    if hf_id and not rec["hugging_face_id"]:
        rec["hugging_face_id"] = hf_id
        rec["links"]["hugging_face"] = f"https://huggingface.co/{hf_id}"


# ---------------------------------------------------------------------------
# Cross-Source Date & Version Normalization
# ---------------------------------------------------------------------------

def strip_dates_from_slug(slug: str) -> str:
    """
    Strip date snapshot tokens (trailing OR mid-slug) such as:
      -2024-08-06, -20250514, -08-2025, -260415, -2501, -2512, -0309, -0731, -1106
    Careful not to touch parameter counts (e.g. 24b, 32b), version numbers, or 16k/128k.
    """
    s = slug
    # Full YYYY-MM-DD anywhere
    s = re.sub(r"-202\d-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])(?=-|$)", "", s)
    # Full YYYYMMDD anywhere
    s = re.sub(r"-202\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?=-|$)", "", s)
    # MM-YYYY anywhere (e.g., command-a-03-2025, preview-09-2025, preview-04-2026)
    s = re.sub(r"-(?:0[1-9]|1[0-2])-202\d(?=-|$)", "", s)
    # 6-digit YYMMDD anywhere (e.g., -260415, -251128)
    s = re.sub(r"-2[4-9](?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?=-|$)", "", s)
    # 4-digit YYMM (2401..2712) anywhere when followed by - or end
    s = re.sub(r"-2[4-7](?:0[1-9]|1[0-2])(?=-|$)", "", s)
    # 4-digit MMDD (0101..1231) anywhere when preceded by - and followed by - or end
    # Avoid stripping -1024, -1080, -001, -002, -003, -004
    def _strip_mmdd(match: re.Match[str]) -> str:
        tok = match.group(1)
        if tok in ("1024", "1080", "1280", "0512"):
            return match.group(0)
        return ""
    s = re.sub(r"-((?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))(?=-|$)", _strip_mmdd, s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s or slug


def canonicalize_slug_for_provider(prov: str, slug: str) -> str:
    """Apply provider-specific canonical slug cleanup so duplicates across APIs converge."""
    s = slug.lower()
    # Convert 0p6b -> 0.6b, 1p5b -> 1.5b
    s = re.sub(r"\b(\d+)p(\d+)([bm])\b", r"\1.\2\3", s)
    # Strip trailing -latest
    if s.endswith("-latest") and len(s) > 9:
        s = s[: -len("-latest")]
    # Strip -experimental-beta / -beta-latest / -gv2 noise
    s = re.sub(r"-(?:experimental-beta|beta-latest|gv\d+|highspeed)(?=-|$)", "", s)
    # Strip redundant doubled provider prefix
    for dup_p in ("tripo", "heygen", "kling", "bria", "pixverse", "recraft", "ideogram", "meshy", "vidu", "luma", "perplexity"):
        if prov == dup_p:
            while s.startswith(f"{dup_p}-{dup_p}-"):
                s = s[len(dup_p) + 1:]

    if prov == "meta":
        s = re.sub(r"^llama(\d)", r"llama-\1", s)
        s = re.sub(r"^llama-3-(\d)-", r"llama-3.\1-", s)
        s = re.sub(r"^llama-4-(maverick|scout)-17b-(?:16e|128e)-instruct(?:-fp8)?$", r"llama-4-\1", s)
        s = re.sub(r"^llama-4-(maverick|scout)-17b-instruct$", r"llama-4-\1", s)
        s = re.sub(r"-v\d+$", "", s)
    elif prov == "bfl":
        if s in ("dev", "flux-dev"):
            s = "flux-1-dev"
        elif s == "flux-schnell":
            s = "flux-1-schnell"
        elif s == "flux-pro":
            s = "flux-1-pro"
        s = re.sub(r"^flux\.(\d)", r"flux-\1", s)
        s = re.sub(r"^flux-pro-v?1\.1", "flux-1.1-pro", s)
        s = re.sub(r"^flux-pro-1\.1", "flux-1.1-pro", s)
        s = re.sub(r"^flux-pro-kontext", "flux-kontext-pro", s)
        s = re.sub(r"^flux-1-kontext-", "flux-kontext-", s)
        s = re.sub(r"^flux-1-(dev|schnell)-fp8$", r"flux-1-\1", s)
        s = re.sub(r"-(?:redux|base-lora|lora|edit-image)$", "", s)
        s = re.sub(r"^(flux-2-klein-\d+b|flux-3-klein)-base$", r"\1", s)
    elif prov == "alibaba":
        s = re.sub(r"^wan-?v?(\d+\.\d+)-video", r"wan-\1", s)
        s = re.sub(r"^wan-?v?(\d+\.\d+)", r"wan-\1", s)
        s = re.sub(r"^wan-?22-", "wan-2.2-", s)
        s = re.sub(r"^happyhorse-", "happy-horse-", s)
        s = re.sub(r"^qwen-image-(\d+)\.0(?=-|$)", r"qwen-image-\1", s)
        s = re.sub(r"-(?:lora|tiling|multiple-angles)$", "", s)
    elif prov == "google":
        s = re.sub(r"^gemini-25-", "gemini-2.5-", s)
        s = re.sub(r"^flash-image-2\.5$", "gemini-2.5-flash-image", s)
        s = re.sub(r"^flash-image-3\.1(-lite)?$", r"gemini-3.1-flash\1-image", s)
        s = re.sub(r"^gemini-image(\d)", r"gemini-\1", s)
        s = re.sub(r"^nano-banana-3(?:-(?:dense-perception|layer-decomposition|segment|svg-layering|upsample))?$", "gemini-nano-banana-3", s)
        s = re.sub(r"^nano-banana-2\.1$", "gemini-nano-banana-2.1", s)
        s = re.sub(r"^veo3\.1", "veo-3.1", s)
        s = re.sub(r"^veo3(?=-|$)", "veo-3.0", s)
        s = re.sub(r"^imagen4", "imagen-4", s)
        s = re.sub(r"^(gemini-[\d.]+-(?:flash|pro))-preview-tts$", r"\1-tts", s)
        s = re.sub(r"-(?:generate-001|generate-preview|001|002|003|004)$", "", s)
    elif prov == "bytedance":
        s = re.sub(r"^(?:dola|doubao)-seedream-", "seedream-", s)
        s = re.sub(r"^doubao-seedance-", "seedance-", s)
        s = re.sub(r"^doubao-seed-", "seed-", s)
        s = re.sub(r"^seedream-image-v?", "seedream-", s)
        s = re.sub(r"^seedream(\d)", r"seedream-\1", s)
        s = re.sub(r"^seedance(\d)", r"seedance-\1", s)
        s = re.sub(r"^omnihuman-", "omni-human-", s)
        s = re.sub(r"^seed-(\d)-(\d)-", r"seed-\1.\2-", s)
        s = re.sub(r"^seedream-(\d)-(\d)", r"seedream-\1.\2", s)
        s = re.sub(r"^seedance-(\d)-(\d)", r"seedance-\1.\2", s)
    elif prov == "minimax":
        s = re.sub(r"^(?:minimax-)?h3(?=-|$)", "hailuo-3", s)
        s = re.sub(r"^hailuo3(?=-|$)", "hailuo-3", s)
        s = re.sub(r"^minimax-hailuo-", "hailuo-", s)
    elif prov == "cohere":
        s = re.sub(r"^cohere-", "", s)
        s = re.sub(r"^embed-v3-(english|multilingual)$", r"embed-\1-v3.0", s)
        s = re.sub(r"^embed-(english|multilingual)-v3$", r"embed-\1-v3.0", s)
        s = re.sub(r"^embed-v-4-0$", "embed-v4.0", s)
        s = re.sub(r"^rerank-v(\d+)-(fast|pro)$", r"rerank-v\1.0-\2", s)
        s = re.sub(r"^parse-v(\d+)$", r"parse-v\1.0", s)
    elif prov == "elevenlabs":
        s = re.sub(r"^v2-multilingual$", "eleven-multilingual-v2", s)
        s = re.sub(r"^(flash|turbo)-v(\d)(?:[.-](\d))?$", r"eleven-\1-v\2.\3", s)
        s = re.sub(r"^v([34])(?:-|$)", r"eleven-v\1", s)
        s = re.sub(r"^(eleven-(?:flash|turbo)-v\d)-(\d)$", r"\1.\2", s)
        s = re.sub(r"-keyterms$", "", s)
    elif prov == "stability":
        s = re.sub(r"^stable-diffusion-v35-", "sd3.5-", s)
        s = re.sub(r"^sd3-5-", "sd3.5-", s)
        stab_map = {
            "inpaint": "stable-image-inpaint",
            "outpaint": "stable-image-outpaint",
            "stable-outpaint": "stable-image-outpaint",
            "erase": "stable-image-erase-object",
            "remove-background": "stable-image-remove-background",
            "replace-background-and-relight": "stable-image-replace-background",
            "search-and-replace": "stable-image-search-replace",
            "search-and-recolor": "stable-image-search-recolor",
            "sketch": "stable-image-control-sketch",
            "structure": "stable-image-control-structure",
            "style": "stable-image-style-guide",
            "style-transfer": "stable-image-style-transfer",
            "stable-style-transfer": "stable-image-style-transfer",
            "fast": "stable-fast-upscale",
            "conservative": "stable-conservative-upscale",
            "creative": "stable-creative-upscale",
        }
        if s in stab_map:
            s = stab_map[s]
    elif prov == "deepgram":
        # Collapse vertical domain endpoints onto core Deepgram model
        s = re.sub(
            r"-(?:atc|automotive|conversationalai|drivethru|finance|general|medical|meeting|phonecall|video|voicemail)$",
            "",
            s,
        )
    elif prov == "zoom":
        if s.startswith("zoom-scribe"):
            s = "zoom-scribe"
    elif prov == "amazon":
        if s in ("generative", "long-form", "neural", "standard"):
            s = f"polly-{s}"
        elif s == "starttranscriptionjob":
            s = "transcribe"
    elif prov == "kling":
        s = re.sub(r"-(?:standard-)?video-to-video-reference$", "", s)
        s = re.sub(r"-(?:standard-)?effects$", "", s)
        s = re.sub(r"-(?:4k|standard)$", "", s)
        s = re.sub(r"^(kling-video-v[\d.]+)-(?:pro|standard)-ai-avatar$", r"\1-ai-avatar", s)
    elif prov == "bria":
        if s.startswith("bria-fibo-edit-1.5-") or s.startswith("bria-fibo-edit-1-5"):
            s = "bria-fibo-edit-1.5"
        elif s.startswith("bria-fibo-edit-"):
            s = "bria-fibo-edit"
        elif s.startswith("bria-fibo-2-"):
            s = "bria-fibo-2"
        elif s.startswith("bria-video-background-removal"):
            s = "bria-video-background-removal"
    elif prov == "heygen":
        s = re.sub(r"-(?:identity-to-video|ref-video-to-video|digital-twin)$", "", s)
        s = re.sub(r"^avatar(\d)", r"heygen-avatar-\1", s)
        s = re.sub(r"^avatar-iv$", "heygen-avatar-4", s)
        s = re.sub(r"^avatar-v$", "heygen-avatar-5", s)
        s = re.sub(r"^(lipsync|video-agent)", r"heygen-\1", s)
    elif prov == "pixverse":
        s = re.sub(r"-(?:image-to-video|text-to-video)-(fast|pro)$", r"-\1", s)
        s = re.sub(r"-(?:effects|transition)$", "", s)
    elif prov == "lightricks":
        s = re.sub(r"-(?:image-to-video|text-to-video)-(fast|pro)$", r"-\1", s)
        s = re.sub(r"-(?:retake-video|retake|multiconditioning|extend)$", "", s)
    elif prov == "recraft":
        s = re.sub(r"-svg$", "", s)
        s = re.sub(r"^recraft-styles-", "recraft-style-", s)
        s = re.sub(r"^recraft-upscale-(creative|crisp)$", r"recraft-\1-upscale", s)
    elif prov == "ideogram":
        s = re.sub(r"^ideogram-(\d+)\.0$", r"ideogram-v\1", s)
        s = re.sub(r"-(?:balanced|quality|generate-transparent|layerize-text|replace-background|tiling)$", "", s)
    elif prov == "tencent":
        s = re.sub(r"^hunyuan3d-", "hunyuan-3d-", s)
    elif prov == "openai":
        s = re.sub(r"^gpt-image-1-5$", "gpt-image-1.5", s)
        if s == "omni-moderation-latest":
            s = "omni-moderation"
    elif prov == "xai":
        s = re.sub(r"^grok-imagine-video-v1\.5", "grok-imagine-video-1.5", s)
        s = re.sub(r"-beta(?=-|$)", "", s)
    elif prov == "mistral":
        s = re.sub(r"^mistral-ocr-(\d+)-0$", r"mistral-ocr-\1", s)
        s = re.sub(r"^voxtral-mini-transcribe-realtime-3-0$", "voxtral-mini-transcribe-realtime-3", s)
        s = re.sub(r"^labs-", "", s)
    elif prov == "assemblyai":
        s = re.sub(r"^assemblyai-", "", s)
    elif prov == "meshy":
        s = re.sub(r"-retexture$", "", s)
        s = re.sub(r"-multi-animation$", "", s)
    elif prov == "vidu":
        s = re.sub(r"-(?:start-end-to-video|template-to-video)$", "", s)
    elif prov == "anthropic":
        s = re.sub(r"-(4|5)-([0-9])(?=-|$)", r"-\1.\2", s)
        s = re.sub(r"^claude-3-([57])-", r"claude-3.\1-", s)
    elif prov == "deepseek":
        if s == "r1":
            s = "deepseek-r1"
    elif prov == "tripo":
        s = re.sub(r"^tripo3d-(?:tripo-)?", "tripo-", s)
    elif prov == "ai21":
        s = re.sub(r"-001$", "", s)
    elif prov == "prunaai":
        s = re.sub(r"-lora$", "", s)

    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s


def make_strict_fuzzy_key(canonical_key: str) -> str:
    """Dot/hyphen version-insensitive key preserving model tier & variant."""
    if "/" not in canonical_key:
        prov, slug = "", canonical_key
    else:
        prov, slug = canonical_key.split("/", 1)
    s = slug.lower()
    s = re.sub(r"(\d)-(\d)(?=-|$)", r"\1.\2", s)
    s = re.sub(r"(\d)-(\d)(?=-|$)", r"\1.\2", s)
    # Normalize trailing .0 on version numbers (v3.0 == v3, 2.0 == 2)
    s = re.sub(r"(\d+)\.0(?=-|$)", r"\1", s)
    s = s.replace(".", "-")
    return f"{prov}/{s}"


def make_fuzzy_key(canonical_key: str) -> str:
    """Broad cross-source dedup key (strips dates, .0, -v prefix, -instruct, -preview, -latest)."""
    if "/" not in canonical_key:
        prov, slug = "", canonical_key
    else:
        prov, slug = canonical_key.split("/", 1)
    s = strip_dates_from_slug(slug.lower())
    s = re.sub(r"(\d)-(\d)(?=-|$)", r"\1.\2", s)
    s = re.sub(r"(\d)-(\d)(?=-|$)", r"\1.\2", s)
    s = re.sub(r"(\d+)\.0(?=-|$)", r"\1", s)
    s = re.sub(r"-v(\d+(?:\.\d+)?)", r"-\1", s)
    s = re.sub(r"-(?:latest|preview|instruct|fp8|default|chat-latest|maas|beta|experimental)$", "", s)
    s = s.replace(".", "").replace("-", "")
    return f"{prov}/{s}"


class CatalogStore:
    """Holds deduplicated records with exact, strict-fuzzy, undated, and HF ID lookup."""

    def __init__(self) -> None:
        self.records: Dict[str, Dict[str, Any]] = {}
        self.meta: Dict[str, Dict[str, Any]] = {}
        self.strict_index: Dict[str, str] = {}
        self.fuzzy_index: Dict[str, str] = {}
        self.hf_index: Dict[str, str] = {}

    def register(
        self,
        rec: Dict[str, Any],
        hint_mode: Optional[str] = None,
        mandatory_reasoning: bool = False,
        extra_tasks: Optional[Set[str]] = None,
    ) -> None:
        ck = rec["canonical_key"]
        self.records[ck] = rec
        self.meta[ck] = {
            "hint_mode": hint_mode,
            "mandatory_reasoning": mandatory_reasoning,
            "extra_tasks": set(extra_tasks or ()),
        }
        sk = make_strict_fuzzy_key(ck)
        fk = make_fuzzy_key(ck)
        self.strict_index.setdefault(sk, ck)
        self.fuzzy_index.setdefault(fk, ck)
        if rec.get("hugging_face_id"):
            self.hf_index.setdefault(rec["hugging_face_id"].lower(), ck)

    def find(
        self,
        canonical_key: str,
        hf_id: Optional[str] = None,
        allow_fuzzy_collapse: bool = True,
    ) -> Optional[str]:
        if canonical_key in self.records:
            return canonical_key
        sk = make_strict_fuzzy_key(canonical_key)
        if sk in self.strict_index:
            return self.strict_index[sk]
        if hf_id and hf_id.lower() in self.hf_index:
            return self.hf_index[hf_id.lower()]
        if allow_fuzzy_collapse:
            prov, slug = canonical_key.split("/", 1)
            undated = strip_dates_from_slug(slug)
            if undated != slug:
                u_ck = f"{prov}/{undated}"
                if u_ck in self.records:
                    return u_ck
                u_sk = make_strict_fuzzy_key(u_ck)
                if u_sk in self.strict_index:
                    return self.strict_index[u_sk]
            fk = make_fuzzy_key(canonical_key)
            if fk in self.fuzzy_index:
                return self.fuzzy_index[fk]
        return None


# ---------------------------------------------------------------------------
# Stage 1: OpenRouter Ingestion
# ---------------------------------------------------------------------------

def ingest_openrouter(
    or_payload: Dict[str, Any],
    store: CatalogStore,
    aliases: Dict[str, str],
    today_iso: str,
) -> Dict[str, int]:
    models = or_payload.get("data") or []
    stats = collections.Counter()

    base_items: List[Dict[str, Any]] = []
    variant_items: List[Tuple[str, str, Dict[str, Any]]] = []

    for m in models:
        mid = m.get("id") or ""
        if not mid or "/" not in mid:
            stats["skipped_invalid"] += 1
            continue
        if mid.startswith("~") or m.get("alias_target"):
            stats["skipped_alias"] += 1
            continue
        if mid.startswith("openrouter/"):
            stats["skipped_meta_router"] += 1
            continue
        if ":" in mid:
            base_id, variant = mid.rsplit(":", 1)
            variant_items.append((base_id, variant.lower(), m))
        else:
            base_items.append(m)

    def build_from_or(m: Dict[str, Any], canonical_id: str, variant_tag: Optional[str] = None) -> Dict[str, Any]:
        raw_prov, raw_slug = canonical_id.split("/", 1)
        prov = aliases.get(raw_prov.lower(), slugify_segment(raw_prov))
        slug = slugify_segment(raw_slug)
        ck = f"{prov}/{slug}"

        name = clean_openrouter_name(m.get("name") or "") or prettify_name(slug, prov)
        rec = make_empty_record(ck, m["id"], "openrouter", raw_prov, name)
        rec["openrouter_id"] = m["id"]
        rec["links"]["openrouter"] = f"https://openrouter.ai/{m['id']}"

        desc = (m.get("description") or "").strip()
        if desc:
            rec["description_en"] = desc

        hf_id = (m.get("hugging_face_id") or "").strip() or None
        is_ow = bool(m.get("is_open_weight") is True or hf_id)
        if is_ow:
            mark_open_weight(rec, hf_id)

        tp = m.get("top_provider") or {}
        rec["specs"]["context_length"] = safe_int(m.get("context_length") or tp.get("context_length"))
        rec["specs"]["max_output_tokens"] = safe_int(tp.get("max_completion_tokens"))

        created = safe_int(m.get("created"))
        if created and created > 1500000000:
            dt = datetime.datetime.fromtimestamp(created, datetime.timezone.utc)
            rec["specs"]["release_date"] = dt.strftime("%Y-%m-%d")

        rec["specs"]["knowledge_cutoff"] = normalize_knowledge_cutoff(m.get("knowledge_cutoff"))

        arch = m.get("architecture") or {}
        in_mods = [x.lower() for x in (arch.get("input_modalities") or ["text"]) if x.lower() in VALID_MODALITIES]
        out_mods = [x.lower() for x in (arch.get("output_modalities") or ["text"]) if x.lower() in VALID_MODALITIES]
        rec["modalities"]["input"] = sorted(set(in_mods or ["text"]))
        rec["modalities"]["output"] = sorted(set(out_mods or ["text"]))

        sp = set(m.get("supported_parameters") or [])
        r_info = m.get("reasoning") if isinstance(m.get("reasoning"), dict) else {}
        caps = rec["capabilities"]
        caps["reasoning"] = bool(
            r_info.get("mandatory")
            or r_info.get("default_enabled")
            or r_info.get("supported_efforts")
            or "reasoning" in sp
            or "include_reasoning" in sp
            or "reasoning_effort" in sp
        )
        caps["tool_use"] = bool("tools" in sp or "tool_choice" in sp)
        caps["structured_output"] = bool("structured_outputs" in sp or "response_format" in sp)
        caps["vision"] = "image" in rec["modalities"]["input"]
        caps["audio_in"] = "audio" in rec["modalities"]["input"]
        caps["audio_out"] = "audio" in rec["modalities"]["output"]
        caps["video_in"] = "video" in rec["modalities"]["input"]
        caps["video_out"] = "video" in rec["modalities"]["output"]

        p_raw = m.get("pricing") or {}
        web_search_cost = safe_float(p_raw.get("web_search"))
        caps["web_search"] = bool(
            "web_search_options" in sp
            or (web_search_cost is not None and web_search_cost > 0)
            or prov == "perplexity"
            or "online" in slug
        )

        prompt_tok = safe_float(p_raw.get("prompt"))
        comp_tok = safe_float(p_raw.get("completion"))
        cache_tok = safe_float(p_raw.get("input_cache_read"))
        req_cost = safe_float(p_raw.get("request"))

        inp_1m = round_price(prompt_tok * 1_000_000) if (prompt_tok is not None and prompt_tok >= 0) else None
        out_1m = round_price(comp_tok * 1_000_000) if (comp_tok is not None and comp_tok >= 0) else None
        cache_1m = round_price(cache_tok * 1_000_000) if (cache_tok is not None and cache_tok >= 0) else None

        pr = rec["pricing"]
        if req_cost is not None and req_cost > 0 and (inp_1m in (None, 0.0)) and (out_1m in (None, 0.0)):
            pr["billing_type"] = "per_query"
            pr["per_1k_queries"] = round_price(req_cost * 1000.0)
            add_hosted_provider(rec, {"provider": "openrouter", "per_1k_queries": pr["per_1k_queries"]})
        elif inp_1m is not None or out_1m is not None:
            pr["input_per_1m_tokens"] = inp_1m
            pr["output_per_1m_tokens"] = out_1m
            pr["cached_input_per_1m_tokens"] = cache_1m
            if inp_1m == 0.0 and out_1m == 0.0:
                pr["is_free"] = True
                pr["tier"] = "free"
                pr["billing_type"] = "free"
                add_tag(rec, "free_tier_available")
            add_hosted_provider(
                rec,
                {
                    "provider": f"openrouter:{variant_tag}" if variant_tag else "openrouter",
                    "input_per_1m": inp_1m,
                    "output_per_1m": out_1m,
                },
            )

        b_raw = m.get("benchmarks")
        if isinstance(b_raw, dict):
            bm: Dict[str, Any] = {}
            aa = b_raw.get("artificial_analysis")
            if isinstance(aa, dict):
                for bk, bv in aa.items():
                    if isinstance(bv, (int, float)) and not isinstance(bv, bool):
                        bm[f"aa_{bk}"] = bv
            da = b_raw.get("design_arena")
            if isinstance(da, list):
                for row in da:
                    if isinstance(row, dict) and row.get("category") and isinstance(row.get("elo"), (int, float)):
                        bm[f"design_arena_{row['category']}_elo"] = row["elo"]
            if bm:
                rec["metrics"]["benchmarks"] = bm

        exp = m.get("expiration_date")
        if exp and is_past_or_present(exp, today_iso):
            rec["flags"]["is_deprecated"] = True

        if any(w in slug or w in name.lower() for w in ("uncensored", "abliterated", "dolphin", "venice", "nsfw")):
            rec["flags"]["is_uncensored"] = True

        if variant_tag == "free":
            add_tag(rec, "free_tier_available")

        return rec

    # Sort base items so undated models are registered BEFORE dated snapshots (e.g. gpt-4o before gpt-4o-2024-08-06)
    base_items.sort(key=lambda m: (strip_dates_from_slug(slugify_segment(m["id"].split("/", 1)[1])) != slugify_segment(m["id"].split("/", 1)[1]), m["id"]))

    for m in base_items:
        rec = build_from_or(m, m["id"])
        r_info = m.get("reasoning") if isinstance(m.get("reasoning"), dict) else {}
        mandatory_r = bool(r_info.get("mandatory") is True)
        # Keep OpenRouter's distinct live models except exact strict duplicates or dated snapshots when exact undated OR base exists
        existing_ck = store.find(rec["canonical_key"], rec.get("hugging_face_id"), allow_fuzzy_collapse=False)
        if existing_ck:
            existing = store.records[existing_ck]
            for hp in rec["pricing"]["hosted_providers"]:
                add_hosted_provider(existing, hp)
            stats["or_merged_dup"] += 1
        else:
            store.register(rec, mandatory_reasoning=mandatory_r)
            stats["or_base_added"] += 1

    for base_id, variant, m in variant_items:
        raw_prov, raw_slug = base_id.split("/", 1)
        prov = aliases.get(raw_prov.lower(), slugify_segment(raw_prov))
        slug = slugify_segment(raw_slug)
        base_ck = f"{prov}/{slug}"
        found_ck = store.find(base_ck, (m.get("hugging_face_id") or "").strip() or None, allow_fuzzy_collapse=False)

        p_raw = m.get("pricing") or {}
        prompt_tok = safe_float(p_raw.get("prompt"))
        comp_tok = safe_float(p_raw.get("completion"))
        inp_1m = round_price(prompt_tok * 1_000_000) if (prompt_tok is not None and prompt_tok >= 0) else None
        out_1m = round_price(comp_tok * 1_000_000) if (comp_tok is not None and comp_tok >= 0) else None

        if found_ck:
            target = store.records[found_ck]
            if variant == "free":
                add_hosted_provider(target, {"provider": "openrouter:free", "input_per_1m": 0.0, "output_per_1m": 0.0})
                add_tag(target, "free_tier_available")
                stats["or_free_folded"] += 1
            elif variant in ("batch", "tee"):
                add_hosted_provider(
                    target,
                    {"provider": f"openrouter:{variant}", "input_per_1m": inp_1m, "output_per_1m": out_1m},
                )
                stats[f"or_{variant}_folded"] += 1
            else:
                stats["or_other_variant_folded"] += 1
        else:
            rec = build_from_or(m, base_id, variant_tag=variant)
            r_info = m.get("reasoning") if isinstance(m.get("reasoning"), dict) else {}
            store.register(rec, mandatory_reasoning=bool(r_info.get("mandatory") is True))
            stats["or_variant_standalone_added"] += 1

    return dict(stats)


# ---------------------------------------------------------------------------
# Stage 2: LiteLLM Registry Normalization & Ingestion
# ---------------------------------------------------------------------------

FAL_ENDPOINT_SUFFIXES = (
    "/text-to-video",
    "/image-to-video",
    "/reference-to-video",
    "/video-to-video",
    "/audio-to-video",
    "/first-last-frame-to-video",
    "/keyframes-to-video",
    "/extend-video",
    "/edit-video",
    "/text-to-image",
    "/image-to-image",
    "/reference-to-image",
    "/text-to-3d",
    "/image-to-3d",
    "/multi-image-to-3d",
    "/multiview-to-3d",
    "/text-to-vector",
    "/draft-enhance",
    "/draft",
    "/reframe",
    "/layerize",
    "/edit",
    "/inpaint",
    "/outpaint",
    "/remix",
    "/lora",
    "/controlnet",
    "/standard",
    "/multi",
    "/preview",
    "/keypoints",
    "/mask",
    "/prompt",
)

FAL_NOISE_PATTERNS = (
    "lora-gallery",
    "image-apps-v2",
    "flux-kontext-apps",
    "qwen-edit-apps",
    "post-processing/",
    "ffmpeg-api/",
    "/workflow",
    "/trainer",
    "-trainer",
    "-finetuned",
    "/training",
    "embed-product",
    "fal-ai/image-editing/",
    "fal-ai/any-llm",
    "fal-ai/workflow",
    "fal-ai/iclight",
    "fal-ai/ccsr",
    "fal-ai/clarity-upscaler",
    "fal-ai/aura-sr",
    "fal-ai/drct-super-resolution",
    "fal-ai/esrgan",
    "fal-ai/birefnet",
    "fal-ai/rembg",
    "fal-ai/florence",
    "fal-ai/moondream",
    "zoom_ai/add-on-",
    "zoom_ai/auto",
)

# Infer creator provider from a model slug when no org namespace is present OR when resold by multi-model host
SLUG_PROVIDER_HINTS: List[Tuple[str, str]] = [
    (r"^(?:openai[-/])?(?:gpt-|chatgpt-|codex-|computer-use-|o1(?:-|$)|o3(?:-|$)|o4(?:-|$)|dall-?e|sora|whisper|tts-1|text-embedding-|omni-moderation|babbage|davinci|ada$)", "openai"),
    (r"^(?:anthropic[-/])?claude-", "anthropic"),
    (r"^(?:google[-/])?(?:gemini|gemma|imagen|veo|lyria|nano-banana|chirp|virtual-try-on|text-embedding-00|text-multilingual-embedding|text-bison|chat-bison|code-bison|semantic-ranker|flash-image)", "google"),
    (r"^(?:xai[-/]|x-ai[-/])?grok-", "xai"),
    (r"^(?:deepseek[-/])?deepseek-", "deepseek"),
    (r"^(?:mistral[-/])?(?:mistral|mixtral|codestral|devstral|pixtral|ministral|magistral|voxtral|mathstral|leanstral|open-mistral|open-mixtral)", "mistral"),
    (r"^(?:alibaba[-/]|qwen[-/])?(?:qwen|qwq|qvq|wan[23]|wan-|happyhorse|happy-horse|z-image)", "alibaba"),
    (r"^(?:meta[-/])?(?:llama-?2|llama-?3|llama-?4|meta-llama|codellama)", "meta"),
    (r"^(?:cohere[-/])?(?:command-|c4ai-|aya-|rerank-|embed-(?:english|multilingual|v-?4|v3)|cohere-)", "cohere"),
    (r"^(?:perplexity[-/])?(?:sonar|r1-1776)", "perplexity"),
    (r"^(?:moonshot[-/])?(?:kimi-|moonshot-)", "moonshot"),
    (r"^(?:zhipu[-/]|zai[-/])?(?:glm-|chatglm|cogview|cogvideo)", "zhipu"),
    (r"^(?:minimax[-/])?(?:minimax-|hailuo|speech-02|speech-2\.|abab)", "minimax"),
    (r"^(?:bytedance[-/])?(?:doubao-|dola-|seedream|seedance|seed3d|dreamina|omni-human|omnihuman|dreamactor|seed-)", "bytedance"),
    (r"^(?:tencent[-/])?(?:hunyuan|hy\d)", "tencent"),
    (r"^(?:baidu[-/])?ernie-", "baidu"),
    (r"^(?:amazon\.|nova-|titan-|polly-)", "amazon"),
    (r"^(?:phi-|mai-|azure-tts|azure-stt|doc-intelligence|prebuilt-)", "microsoft"),
    (r"^(?:nemotron|nv-embed|nv-rerank|llama-3.*nv-rerank|cosmos-|riva-translate|studiovoice)", "nvidia"),
    (r"^(?:flux|black-forest)", "bfl"),
    (r"^(?:sd3|sdxl|stable-diffusion|stable-image|stable-conservative|stable-creative|stable-fast|ssd-1b|inpaint|outpaint|erase|remove-background|replace-background|search-and-replace|search-and-recolor|style-transfer|sketch|structure)", "stability"),
    (r"^(?:kling-)", "kling"),
    (r"^(?:ideogram)", "ideogram"),
    (r"^(?:recraft)", "recraft"),
    (r"^(?:gen4|gen3|aleph|muse-image)", "runway"),
    (r"^(?:ray-?\d|dream-machine|luma-)", "luma"),
    (r"^(?:vidu)", "vidu"),
    (r"^(?:pixverse)", "pixverse"),
    (r"^(?:heygen)", "heygen"),
    (r"^(?:ltx-)", "lightricks"),
    (r"^(?:meshy)", "meshy"),
    (r"^(?:tripo)", "tripo"),
    (r"^(?:bria|fibo-)", "bria"),
    (r"^(?:eleven[_-]|scribe-)", "elevenlabs"),
    (r"^(?:voyage-)", "voyage"),
    (r"^(?:jina-)", "jina"),
    (r"^(?:jamba-|j2-)", "ai21"),
    (r"^(?:granite-)", "ibm"),
    (r"^(?:palmyra-)", "writer"),
    (r"^(?:marengo|pegasus)", "twelvelabs"),
    (r"^(?:chatterbox)", "resemble"),
    (r"^(?:kokoro)", "hexgrad"),
    (r"^(?:sonic-?\d|sonic$)", "cartesia"),
    (r"^(?:orpheus-)", "canopylabs"),
    (r"^(?:fish-)", "fishaudio"),
    (r"^(?:mimo-)", "xiaomi"),
    (r"^(?:step-|stepaudio)", "stepfun"),
    (r"^(?:solar-)", "upstage"),
    (r"^(?:lfm-)", "liquid"),
    (r"^(?:mercury-)", "inception"),
    (r"^(?:arctic-|snowflake-arctic)", "snowflake"),
    (r"^(?:dbrx|databricks-dbrx)", "databricks"),
    (r"^(?:clef|clairic)", "cloudflare"),
    (r"^(?:playground-v2)", "playground"),
    (r"^(?:juggernaut)", "rundiffusion"),
    (r"^(?:krea-)", "krea"),
    (r"^(?:pika-)", "pika"),
    (r"^(?:reve-)", "reve"),
    (r"^(?:bge-)", "baai"),
]

# Providers that are known to resell third-party models under their own namespace
MULTI_MODEL_HOSTS = {
    "perplexity",
    "alibaba",
    "tencent",
    "mistral",
    "runway",
    "zoom",
    "google",
    "microsoft",
    "amazon",
    "nvidia",
}


def infer_provider_from_slug(slug: str) -> Optional[str]:
    s = slug.lower()
    for pat, prov in SLUG_PROVIDER_HINTS:
        if re.search(pat, s):
            return prov
    return None


def strip_embedded_vendor_prefix(slug: str, prov: str) -> str:
    """When perplexity/anthropic-claude-opus-4-6 is re-attributed to anthropic, strip leading 'anthropic-'."""
    prefixes = {
        "openai": ("openai-",),
        "anthropic": ("anthropic-",),
        "google": ("google-",),
        "meta": ("meta-",),
        "alibaba": ("alibaba-", "qwen-"),
        "moonshot": ("perplexity-", "moonshot-"),
        "perplexity": ("perplexity-",),
        "xai": ("xai-", "x-ai-"),
    }
    for pfx in prefixes.get(prov, ()):
        if slug.startswith(pfx) and len(slug) > len(pfx) + 2:
            # Don't strip 'qwen-' from 'qwen-image' or 'qwen-coder'
            if pfx == "qwen-":
                continue
            return slug[len(pfx):]
    return slug


def parse_litellm_key(
    key: str,
    val: Dict[str, Any],
    aliases: Dict[str, str],
) -> Optional[Tuple[str, str, str, Set[str], Optional[str]]]:
    """
    Parse a LiteLLM key into:
      (canonical_key, host_provider, raw_provider, extra_tasks, override_mode)
    Returns None if the entry should be skipped as noise/fine-tune/template.
    """
    if key == "sample_spec" or key.startswith("ft:") or "/ft:" in key:
        return None
    mode = val.get("mode")
    if mode in (None, "vector_store", "guardrail", "decisions"):
        return None

    litellm_prov = (val.get("litellm_provider") or "").strip().lower()
    if "docs.litellm.ai" in litellm_prov:
        return None

    kl = key.lower()
    if any(n in kl for n in FAL_NOISE_PATTERNS):
        return None
    # Skip non-model pricing stubs
    if kl in ("chat", "container", "openai/chat", "openai/container", "liquid/architect.auto"):
        return None

    rest = key
    host_provider = litellm_prov or "litellm"
    extra_tasks: Set[str] = set()
    override_mode: Optional[str] = None

    # 1. Strip reseller prefix from key
    for pfx in RESELLER_PREFIXES:
        if rest.lower().startswith(pfx):
            host_provider = pfx.rstrip("/")
            rest = rest[len(pfx):]
            break

    # Also handle perplexity/<vendor>/<model> and perplexity_orchestrator/<vendor>/<model>
    if rest.lower().startswith("perplexity/"):
        inner = rest[len("perplexity/"):]
        if "/" in inner:
            host_provider = "perplexity"
            rest = inner
        elif any(inner.lower().startswith(v) for v in ("anthropic-", "google-", "openai-", "perplexity-", "codellama-", "kimi-", "deepseek-", "llama-", "mistral-", "qwen")):
            host_provider = "perplexity"
            rest = inner

    # 2. Strip image resolution/quality/steps pricing bucket prefixes
    rest = re.sub(
        r"^(?:(?:low|medium|high|xhigh|max|hd|standard|auto)/)?(?:\d+-x-\d+|max-x-max)/(?:(?:\d+-steps|max-steps)/)?",
        "",
        rest,
        flags=re.IGNORECASE,
    )
    if host_provider in ("azure", "azure_ai", "azure_text"):
        rest = re.sub(r"^(?:eu|us|global|datazone|regional|standard|batch|speech)/", "", rest, flags=re.IGNORECASE)
        if rest.lower().startswith("fw-"):
            rest = rest[3:]
        if rest.lower().startswith("doc-intelligence/"):
            rest = rest.replace("/", "-")
    if host_provider.startswith("bedrock") or litellm_prov.startswith("bedrock") or host_provider == "oci" or litellm_prov == "oci":
        rest = re.sub(r"^(?:us|eu|ap|ca|sa|me|af|il|us-gov)-[a-z]+-\d+/", "", rest, flags=re.IGNORECASE)
        rest = re.sub(r"^(?:us|eu|apac|global|au|jp|us-gov)\.", "", rest, flags=re.IGNORECASE)
        rest = re.sub(r"(?:-v\d+)?:\d+[km]?$", "", rest, flags=re.IGNORECASE)
        rest = re.sub(r":mm$", "", rest, flags=re.IGNORECASE)
        if "." in rest and "/" not in rest:
            v_part, m_part = rest.split(".", 1)
            if v_part.lower() in aliases or v_part.lower() in ("amazon", "anthropic", "meta", "mistral", "cohere", "ai21", "stability", "deepseek", "twelvelabs", "qwen", "google", "minimax", "moonshot", "nvidia", "openai", "writer", "luma", "zai"):
                rest = f"{v_part}/{m_part}"
    if host_provider.startswith("vertex_ai") or litellm_prov.startswith("vertex_ai"):
        m = re.match(r"^publishers/([^/]+)/models/(.+)$", rest, re.IGNORECASE)
        if m:
            rest = f"{m.group(1)}/{m.group(2)}"
        rest = re.sub(r"@[\w-]+$", "", rest)
        rest = re.sub(r"-maas$", "", rest, flags=re.IGNORECASE)
    if host_provider == "fireworks_ai":
        rest = re.sub(r"^accounts/fireworks/models/", "", rest, flags=re.IGNORECASE)
    if host_provider == "cloudflare":
        rest = re.sub(r"^@cf/", "", rest, flags=re.IGNORECASE)
    if host_provider == "nvidia_nim":
        rest = re.sub(r"^ranking/", "", rest, flags=re.IGNORECASE)
    if host_provider == "databricks" and rest.lower().startswith("databricks-"):
        inner = rest[len("databricks-"):]
        if infer_provider_from_slug(inner) in ("openai", "anthropic", "meta", "google", "alibaba", "mistral", "deepseek"):
            rest = inner
    # Strip Tencent Cloud region prefix (tencent/ap-guangzhou/...)
    if rest.lower().startswith("tencent/ap-") or litellm_prov == "tencent":
        rest = re.sub(r"^(?:tencent/)?ap-[a-z]+/", "tencent/", rest, flags=re.IGNORECASE)

    # 3. Special cleanup for fal_ai multi-segment paths
    if host_provider == "fal_ai" or litellm_prov == "fal_ai":
        if rest.lower().startswith("fal-ai/"):
            rest = rest[len("fal-ai/"):]
        changed = True
        while changed:
            changed = False
            rl = rest.lower()
            for suf in FAL_ENDPOINT_SUFFIXES:
                if rl.endswith(suf) and len(rest) > len(suf) + 2:
                    if "3d" in suf:
                        override_mode = "model_3d"
                        extra_tasks.add("text_to_3d" if "text" in suf else "image_to_3d")
                    elif "image-to-video" in suf or "reference-to-video" in suf:
                        extra_tasks.add("image_to_video")
                    elif "text-to-video" in suf:
                        extra_tasks.add("text_to_video")
                    elif "text-to-image" in suf:
                        extra_tasks.add("text_to_image")
                    elif "image-to-image" in suf or suf in ("/edit", "/inpaint", "/outpaint"):
                        extra_tasks.add("image_editing")
                    rest = rest[: -len(suf)]
                    changed = True
                    break
        parts = [p for p in rest.split("/") if p]
        if not parts:
            return None
        parts = [p for p in parts if p.lower() not in ("agent", "text-to-image", "image-to-image")]
        if not parts:
            return None
        first_l = parts[0].lower()
        if first_l in aliases and len(parts) >= 2:
            if first_l in ("kling-video", "kling-image"):
                rest = f"kling/{'-'.join(parts)}"
            elif first_l in ("flux-pro", "flux", "flux-2", "flux-1", "flux-kontext"):
                rest = f"bfl/{'-'.join(parts)}"
            elif first_l in ("ideogram", "recraft", "vidu", "pixverse", "heygen", "luma", "meshy", "tripo3d", "bria"):
                prov_norm = aliases[first_l]
                rest = f"{prov_norm}/{first_l}-{'-'.join(parts[1:])}"
            else:
                rest = f"{parts[0]}/{'-'.join(parts[1:])}"
        else:
            rest = "-".join(parts)

    # 4. Collapse video t2v/i2v/r2v suffixes onto single video model
    if mode == "video_generation":
        m_vid = re.match(r"^(.+?)-(t2v|i2v|r2v|v2v)$", rest, re.IGNORECASE)
        if m_vid:
            tag = m_vid.group(2).lower()
            extra_tasks.add("text_to_video" if tag == "t2v" else "image_to_video")
            rest = m_vid.group(1)
        # Strip resolution suffix like -480p, -720p, -1080p
        rest = re.sub(r"-(?:480p|720p|1080p)$", "", rest, flags=re.IGNORECASE)
        m_vid2 = re.match(r"^(.+?)-(t2v|i2v|r2v|v2v)$", rest, re.IGNORECASE)
        if m_vid2:
            tag = m_vid2.group(2).lower()
            extra_tasks.add("text_to_video" if tag == "t2v" else "image_to_video")
            rest = m_vid2.group(1)

    # 5. Split provider and model slug
    if "/" in rest:
        raw_prov, raw_slug = rest.split("/", 1)
        if raw_prov.lower() in ("fal-ai", "models", "endpoints", "deployments"):
            raw_prov = ""
        raw_slug = raw_slug.replace("/", "-")
    else:
        raw_prov, raw_slug = "", rest

    # Determine canonical provider
    prov: Optional[str] = None
    if raw_prov:
        rp_l = raw_prov.lower()
        prov = aliases.get(rp_l, slugify_segment(raw_prov))
    else:
        inferred = infer_provider_from_slug(raw_slug)
        if inferred:
            prov = inferred
        elif litellm_prov in aliases:
            prov = aliases[litellm_prov]
        elif host_provider in aliases:
            prov = aliases[host_provider]
        else:
            prov = slugify_segment(litellm_prov or host_provider)

    # Re-attribute third-party models hosted under multi-model clouds (perplexity, dashscope, tencent, mistral, runway, zoom, deepgram, prunaai, etc.)
    slug = slugify_segment(raw_slug)
    if prov in MULTI_MODEL_HOSTS or prov in ("opencode", "oci", "oracle", "wavespeedai", "deepgram", "prunaai"):
        inferred = infer_provider_from_slug(slug)
        if inferred and inferred != prov:
            # Don't steal nvidia/llama-3.1-nemotron or microsoft/mai-ds-r1 or deepgram/nova-*
            if (
                not (prov == "nvidia" and ("nemotron" in slug or "nv-rerank" in slug))
                and not (prov == "microsoft" and slug.startswith("mai-"))
                and not (prov == "deepgram" and ("nova" in slug or "flux" in slug))
            ):
                if host_provider == prov or host_provider == litellm_prov:
                    host_provider = litellm_prov or prov
                prov = inferred
                slug = strip_embedded_vendor_prefix(slug, prov)

    # Strip Tencent region prefix if embedded in slug
    slug = re.sub(r"^ap-(?:guangzhou|beijing|shanghai|singapore|hongkong)-", "", slug)

    # Skip resold or useless stubs after attribution
    if prov == "zoom" and (slug in ("auto", "whisper") or slug.startswith("add-on-")):
        return None
    if prov == "deepgram" and slug in ("streaming-detect-entities", "streaming-diarize", "streaming-keyterm", "streaming-redact"):
        return None
    if prov in ("openai", "microsoft") and slug in ("chat", "container", "ada", "babbage-002", "davinci-002", "inkling"):
        return None
    if prov == "anthropic" and slug == "claude":
        return None
    if prov in ("oci", "oracle", "nace", "opencode", "wavespeedai"):
        return None

    # Canonicalize slug per provider & strip dates for LiteLLM
    slug = strip_dates_from_slug(slug)
    slug = canonicalize_slug_for_provider(prov, slug)
    if not prov or not slug or len(slug) < 2:
        return None

    ck = f"{prov}/{slug}"
    return (ck, host_provider, raw_prov or litellm_prov or prov, extra_tasks, override_mode)


def extract_litellm_pricing(val: Dict[str, Any], mode: str) -> Dict[str, Optional[float]]:
    inp_tok = safe_float(val.get("input_cost_per_token"))
    out_tok = safe_float(val.get("output_cost_per_token"))
    cache_tok = safe_float(val.get("cache_read_input_token_cost")) or safe_float(val.get("input_cost_per_token_cache_hit"))

    inp_1m = round_price(inp_tok * 1_000_000) if (inp_tok is not None and inp_tok >= 0) else None
    out_1m = round_price(out_tok * 1_000_000) if (out_tok is not None and out_tok >= 0) else None
    cache_1m = round_price(cache_tok * 1_000_000) if (cache_tok is not None and cache_tok >= 0) else None

    per_image = safe_float(val.get("output_cost_per_image"))
    if per_image is None:
        for k in ("output_cost_per_image_1K", "output_cost_per_image_1024", "output_cost_per_image_2K"):
            per_image = safe_float(val.get(k))
            if per_image is not None:
                break
    if per_image is None and mode in ("image_generation", "image_edit"):
        per_px = safe_float(val.get("output_cost_per_pixel"))
        if per_px is not None and per_px > 0:
            per_image = per_px * 1_048_576.0
    per_image = round_price(per_image)

    per_video_sec: Optional[float] = None
    if mode == "video_generation":
        for k in (
            "output_cost_per_second",
            "output_cost_per_video_per_second",
            "output_cost_per_second_720p",
            "output_cost_per_second_1080p",
            "output_cost_per_second_480p",
            "cost_per_second",
        ):
            v = safe_float(val.get(k))
            if v is not None and v > 0:
                per_video_sec = v
                break
        if per_video_sec is None:
            per_vid = safe_float(val.get("output_cost_per_video")) or safe_float(val.get("output_cost_per_video_clip"))
            if per_vid is not None and per_vid > 0:
                per_video_sec = per_vid / 5.0
    per_video_sec = round_price(per_video_sec)

    per_audio_min: Optional[float] = None
    if mode in ("audio_transcription", "audio_speech", "realtime"):
        per_sec = (
            safe_float(val.get("input_cost_per_second"))
            or safe_float(val.get("input_cost_per_audio_per_second"))
            or safe_float(val.get("output_cost_per_second"))
            or safe_float(val.get("cost_per_second"))
        )
        if per_sec is not None and per_sec > 0:
            per_audio_min = round_price(per_sec * 60.0)

    per_char = safe_float(val.get("input_cost_per_character")) or safe_float(val.get("output_cost_per_character"))
    per_1m_chars = round_price(per_char * 1_000_000.0) if (per_char is not None and per_char > 0) else None

    per_page = round_price(safe_float(val.get("ocr_cost_per_page")) or safe_float(val.get("annotation_cost_per_page")))

    per_query = safe_float(val.get("input_cost_per_query")) or safe_float(val.get("input_cost_per_request"))
    if per_query is None:
        bill_unit = safe_float(val.get("output_cost_per_billable_unit"))
        if bill_unit is not None and bill_unit > 0:
            if mode in ("image_generation", "image_edit") and per_image is None:
                per_image = round_price(bill_unit)
            else:
                per_query = bill_unit
    per_1k_queries = round_price(per_query * 1000.0) if (per_query is not None and per_query > 0) else None

    if mode == "realtime" and inp_1m is None:
        a_in = safe_float(val.get("input_cost_per_audio_token"))
        a_out = safe_float(val.get("output_cost_per_audio_token"))
        if a_in is not None and a_in >= 0:
            inp_1m = round_price(a_in * 1_000_000)
        if a_out is not None and a_out >= 0:
            out_1m = round_price(a_out * 1_000_000)

    return {
        "input_per_1m_tokens": inp_1m,
        "output_per_1m_tokens": out_1m,
        "cached_input_per_1m_tokens": cache_1m,
        "per_image": per_image,
        "per_video_second": per_video_sec,
        "per_audio_minute": per_audio_min,
        "per_1m_chars": per_1m_chars,
        "per_page": per_page,
        "per_1k_queries": per_1k_queries,
    }


def make_hosted_entry(host_provider: str, p: Dict[str, Optional[float]]) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"provider": host_provider}
    if p["input_per_1m_tokens"] is not None:
        entry["input_per_1m"] = p["input_per_1m_tokens"]
    if p["output_per_1m_tokens"] is not None:
        entry["output_per_1m"] = p["output_per_1m_tokens"]
    if p["per_image"] is not None:
        entry["per_image"] = p["per_image"]
    if p["per_video_second"] is not None:
        entry["per_video_second"] = p["per_video_second"]
    if p["per_audio_minute"] is not None:
        entry["per_audio_minute"] = p["per_audio_minute"]
    if p["per_1m_chars"] is not None:
        entry["per_1m_chars"] = p["per_1m_chars"]
    if p["per_page"] is not None:
        entry["per_page"] = p["per_page"]
    if p["per_1k_queries"] is not None:
        entry["per_1k_queries"] = p["per_1k_queries"]
    return entry


def ingest_litellm(
    lt_payload: Dict[str, Any],
    store: CatalogStore,
    aliases: Dict[str, str],
    today_iso: str,
) -> Dict[str, int]:
    stats = collections.Counter()

    parsed_items: List[Tuple[int, str, str, str, str, Set[str], Optional[str], Dict[str, Any], bool]] = []

    for key, val in lt_payload.items():
        if not isinstance(val, dict):
            continue
        parsed = parse_litellm_key(key, val, aliases)
        if not parsed:
            stats["lt_skipped"] += 1
            continue
        ck, host_prov, raw_prov, extra_tasks, override_mode = parsed
        litellm_prov = (val.get("litellm_provider") or "").lower()
        orig_is_dated = strip_dates_from_slug(slugify_segment(key.split("/")[-1])) != slugify_segment(key.split("/")[-1])
        is_official = litellm_prov in OFFICIAL_LITELLM_PROVIDERS and not any(key.lower().startswith(p) for p in RESELLER_PREFIXES)
        # If key was re-attributed to a different creator (e.g. perplexity/anthropic-claude -> anthropic), it's NOT first-party official
        prov = ck.split("/", 1)[0]
        if aliases.get(litellm_prov, litellm_prov) != prov:
            is_official = False

        is_major_cloud = host_prov in ("bedrock", "bedrock_converse", "bedrock_mantle", "azure", "azure_ai", "vertex_ai", "fal_ai", "replicate", "together_ai", "fireworks_ai")

        if is_official and not orig_is_dated:
            prio = 0
        elif is_official:
            prio = 1
        elif is_major_cloud and not orig_is_dated:
            prio = 2
        elif not orig_is_dated:
            prio = 3
        else:
            prio = 4
        parsed_items.append((prio, key, ck, host_prov, raw_prov, extra_tasks, override_mode, val, orig_is_dated))

    parsed_items.sort(key=lambda x: (x[0], x[2], x[1]))

    non_llm_modes = {
        "image_generation",
        "image_edit",
        "video_generation",
        "audio_transcription",
        "audio_speech",
        "embedding",
        "rerank",
        "ocr",
        "realtime",
        "moderation",
        "search",
        "extraction",
    }

    for prio, orig_key, ck, host_prov, raw_prov, extra_tasks, override_mode, val, orig_is_dated in parsed_items:
        mode = override_mode or (val.get("mode") or "chat")
        is_non_llm = mode in non_llm_modes or override_mode == "model_3d"
        p_extracted = extract_litellm_pricing(val, mode)
        hosted_entry = make_hosted_entry(host_prov, p_extracted)
        is_official = prio in (0, 1)
        dep_past = is_past_or_present(val.get("deprecation_date"), today_iso)
        prov, slug = ck.split("/", 1)

        found_ck = store.find(ck, allow_fuzzy_collapse=True)
        if found_ck:
            rec = store.records[found_ck]
            add_source(rec, "litellm")
            add_hosted_provider(rec, hosted_entry)
            store.meta[found_ck]["extra_tasks"].update(extra_tasks)

            pr = rec["pricing"]
            for field, fval in p_extracted.items():
                if fval is not None and pr.get(field) is None:
                    pr[field] = fval
                elif field in ("per_image", "per_video_second", "per_audio_minute", "per_1m_chars", "per_page", "per_1k_queries") and fval is not None and fval > 0 and is_official:
                    pr[field] = fval

            max_in = safe_int(val.get("max_input_tokens") or val.get("max_tokens"))
            max_out = safe_int(val.get("max_output_tokens"))
            if max_in and not rec["specs"]["context_length"]:
                rec["specs"]["context_length"] = max_in
            if max_out and not rec["specs"]["max_output_tokens"]:
                rec["specs"]["max_output_tokens"] = max_out

            caps = rec["capabilities"]
            if val.get("supports_function_calling") or val.get("supports_tool_choice"):
                caps["tool_use"] = True
            if val.get("supports_vision"):
                caps["vision"] = True
                if "image" not in rec["modalities"]["input"]:
                    rec["modalities"]["input"].append("image")
            if val.get("supports_reasoning"):
                caps["reasoning"] = True
            if val.get("supports_response_schema") or val.get("supports_native_structured_output"):
                caps["structured_output"] = True
            if val.get("supports_audio_input"):
                caps["audio_in"] = True
                if "audio" not in rec["modalities"]["input"]:
                    rec["modalities"]["input"].append("audio")
            if val.get("supports_audio_output"):
                caps["audio_out"] = True
                if "audio" not in rec["modalities"]["output"]:
                    rec["modalities"]["output"].append("audio")
            if val.get("supports_video_input"):
                caps["video_in"] = True
                if "video" not in rec["modalities"]["input"]:
                    rec["modalities"]["input"].append("video")
            if val.get("supports_web_search"):
                caps["web_search"] = True
            if val.get("supports_pdf_input") and "file" not in rec["modalities"]["input"]:
                rec["modalities"]["input"].append("file")

            src_url = val.get("source")
            if isinstance(src_url, str) and src_url.startswith("http") and not rec["links"]["docs"]:
                rec["links"]["docs"] = src_url

            if dep_past and is_official and not orig_is_dated:
                rec["flags"]["is_deprecated"] = True

            stats["lt_merged"] += 1
            continue

        # Decide whether to add a new canonical model from LiteLLM
        has_any_price = any(v is not None for v in p_extracted.values())
        should_add = False
        if is_non_llm:
            if host_prov in ("fal_ai", "replicate"):
                # Keep clean canonical media models from recognizable creators
                if prov in MAJOR_CREATOR_PROVIDERS and len(slug) <= 48 and (has_any_price or override_mode == "model_3d"):
                    should_add = True
                elif prov not in ("fal", "fal-ai", "pruna") and len(slug) <= 40 and has_any_price and mode in ("image_generation", "video_generation", "audio_speech", "audio_transcription", "model_3d", "ocr"):
                    if not slug.startswith(("image-", "video-", "audio-")):
                        should_add = True
            else:
                if prov in MAJOR_CREATOR_PROVIDERS or mode in ("search", "ocr", "rerank", "embedding", "audio_transcription", "audio_speech", "moderation"):
                    should_add = True
        else:
            if is_official and prov in MAJOR_CREATOR_PROVIDERS:
                should_add = True
            elif is_official and len(slug) <= 40 and has_any_price:
                should_add = True
            elif host_prov in ("bedrock", "bedrock_converse", "vertex_ai", "azure", "azure_ai") and prov in MAJOR_CREATOR_PROVIDERS:
                if not re.search(r"(?:provisioned|custom|endpoint|deployment|batch|priority|flex)", slug) and has_any_price:
                    should_add = True

        if not should_add:
            stats["lt_filtered"] += 1
            continue

        name = prettify_name(slug, prov)
        rec = make_empty_record(ck, orig_key, "litellm", raw_prov, name)
        rec["specs"]["context_length"] = safe_int(val.get("max_input_tokens") or val.get("max_tokens"))
        rec["specs"]["max_output_tokens"] = safe_int(val.get("max_output_tokens"))

        in_m: Set[str] = set()
        out_m: Set[str] = set()
        for sm in (val.get("supported_modalities") or []):
            sml = str(sm).lower()
            if sml in VALID_MODALITIES:
                in_m.add(sml)
            elif sml == "pdf":
                in_m.add("file")
        for om in (val.get("supported_output_modalities") or []):
            oml = str(om).lower()
            if oml in VALID_MODALITIES:
                out_m.add(oml)

        if mode == "image_generation":
            in_m.add("text")
            out_m.add("image")
        elif mode == "image_edit":
            in_m.update({"text", "image"})
            out_m.add("image")
        elif mode == "video_generation":
            in_m.add("text")
            if "image_to_video" in extra_tasks:
                in_m.add("image")
            out_m.add("video")
        elif mode == "model_3d":
            in_m.add("text")
            if "image_to_3d" in extra_tasks:
                in_m.add("image")
            out_m.add("3d")
        elif mode == "audio_transcription":
            in_m.add("audio")
            out_m.add("text")
        elif mode == "audio_speech":
            in_m.add("text")
            out_m.add("audio")
        elif mode == "realtime":
            in_m.update({"text", "audio"})
            out_m.update({"text", "audio"})
        elif mode == "embedding":
            in_m.add("text")
            if val.get("supports_embedding_image_input") or "multimodal" in slug or "image" in slug:
                in_m.add("image")
            out_m.add("embedding")
        elif mode == "rerank":
            in_m.add("text")
            out_m.add("label")
        elif mode in ("ocr", "extraction"):
            in_m.update({"image", "file"})
            out_m.add("text")
        elif mode == "moderation":
            in_m.add("text")
            if "omni" in slug:
                in_m.add("image")
            out_m.add("label")
        elif mode == "search":
            in_m.add("text")
            out_m.add("text")
        else:
            in_m.add("text")
            out_m.add("text")

        caps = rec["capabilities"]
        if val.get("supports_function_calling") or val.get("supports_tool_choice"):
            caps["tool_use"] = True
        if val.get("supports_vision") or "image" in in_m:
            caps["vision"] = True
            in_m.add("image")
        if val.get("supports_reasoning"):
            caps["reasoning"] = True
        if val.get("supports_response_schema") or val.get("supports_native_structured_output"):
            caps["structured_output"] = True
        if val.get("supports_audio_input") or "audio" in in_m:
            caps["audio_in"] = True
            in_m.add("audio")
        if val.get("supports_audio_output") or "audio" in out_m:
            caps["audio_out"] = True
            out_m.add("audio")
        if val.get("supports_video_input") or "video" in in_m:
            caps["video_in"] = True
            in_m.add("video")
        if "video" in out_m:
            caps["video_out"] = True
        if val.get("supports_web_search") or mode == "search":
            caps["web_search"] = True
        if val.get("supports_pdf_input"):
            in_m.add("file")

        rec["modalities"]["input"] = sorted(in_m or {"text"})
        rec["modalities"]["output"] = sorted(out_m or {"text"})

        pr = rec["pricing"]
        for field, fval in p_extracted.items():
            if fval is not None:
                pr[field] = fval
        add_hosted_provider(rec, hosted_entry)

        if OPEN_WEIGHT_RE.search(ck):
            mark_open_weight(rec)

        src_url = val.get("source")
        if isinstance(src_url, str) and src_url.startswith("http"):
            rec["links"]["docs"] = src_url

        if dep_past:
            rec["flags"]["is_deprecated"] = True

        m_dt = re.search(r"(202\d)-(\d{2})-(\d{2})", orig_key)
        if m_dt:
            rec["specs"]["release_date"] = f"{m_dt.group(1)}-{m_dt.group(2)}-{m_dt.group(3)}"

        store.register(rec, hint_mode=mode, extra_tasks=extra_tasks)
        stats["lt_added_non_llm" if is_non_llm else "lt_added_llm"] += 1

    return dict(stats)


# ---------------------------------------------------------------------------
# Stage 3: models.dev Enrichment & Major Official Gap-Fill
# ---------------------------------------------------------------------------

def ingest_models_dev(
    md_payload: Dict[str, Any],
    store: CatalogStore,
    aliases: Dict[str, str],
    today_iso: str,
) -> Dict[str, int]:
    stats = collections.Counter()

    def norm_md_id(prov_id: str, model_id: str, canonical_model_id: Optional[str]) -> str:
        if canonical_model_id and "/" in canonical_model_id:
            cp, cs = canonical_model_id.split("/", 1)
            p = aliases.get(cp.lower(), slugify_segment(cp))
            s = slugify_segment(cs.replace("/", "-"))
        else:
            mid = model_id
            if prov_id == "amazon-bedrock":
                mid = re.sub(r"^(?:us|eu|apac|global|au|jp)\.", "", mid, flags=re.IGNORECASE)
                mid = re.sub(r"(?:-v\d+)?:\d+$", "", mid)
                if "." in mid and "/" not in mid:
                    vp, mp = mid.split(".", 1)
                    p = aliases.get(vp.lower(), slugify_segment(vp))
                    s = slugify_segment(mp)
                else:
                    p = aliases.get(prov_id.lower(), slugify_segment(prov_id))
                    s = slugify_segment(mid)
            elif "/" in mid:
                cp, cs = mid.split("/", 1)
                p = aliases.get(cp.lower(), slugify_segment(cp))
                s = slugify_segment(cs.replace("/", "-"))
            else:
                p = aliases.get(prov_id.lower(), slugify_segment(prov_id))
                s = slugify_segment(mid)
        s = strip_dates_from_slug(s)
        s = canonicalize_slug_for_provider(p, s)
        return f"{p}/{s}"

    def apply_md_enrichment(rec: Dict[str, Any], m: Dict[str, Any], is_official_prov: bool, prov_id: str) -> None:
        add_source(rec, "models_dev")

        caps = rec["capabilities"]
        if m.get("reasoning") is True:
            caps["reasoning"] = True
        if m.get("tool_call") is True:
            caps["tool_use"] = True
        if m.get("structured_output") is True:
            caps["structured_output"] = True

        mods = m.get("modalities") if isinstance(m.get("modalities"), dict) else {}
        for x in (mods.get("input") or []):
            xl = str(x).lower()
            if xl == "pdf":
                xl = "file"
            if xl in VALID_MODALITIES and xl not in rec["modalities"]["input"]:
                rec["modalities"]["input"].append(xl)
        for x in (mods.get("output") or []):
            xl = str(x).lower()
            if xl in VALID_MODALITIES and xl not in rec["modalities"]["output"]:
                rec["modalities"]["output"].append(xl)
        if m.get("attachment") is True and "file" not in rec["modalities"]["input"]:
            rec["modalities"]["input"].append("file")

        caps["vision"] = caps["vision"] or ("image" in rec["modalities"]["input"])
        caps["audio_in"] = caps["audio_in"] or ("audio" in rec["modalities"]["input"])
        caps["audio_out"] = caps["audio_out"] or ("audio" in rec["modalities"]["output"])
        caps["video_in"] = caps["video_in"] or ("video" in rec["modalities"]["input"])
        caps["video_out"] = caps["video_out"] or ("video" in rec["modalities"]["output"])

        rd = normalize_date_yyyy_mm_dd(m.get("release_date"))
        if rd:
            cur_rd = rec["specs"].get("release_date")
            if not cur_rd or rd < cur_rd:
                rec["specs"]["release_date"] = rd

        kc = normalize_knowledge_cutoff(m.get("knowledge"))
        if kc and not rec["specs"].get("knowledge_cutoff"):
            rec["specs"]["knowledge_cutoff"] = kc

        lim = m.get("limit") if isinstance(m.get("limit"), dict) else {}
        ctx = safe_int(lim.get("context"))
        out_lim = safe_int(lim.get("output"))
        if ctx and not rec["specs"]["context_length"]:
            rec["specs"]["context_length"] = ctx
        if out_lim and not rec["specs"]["max_output_tokens"]:
            rec["specs"]["max_output_tokens"] = out_lim

        if m.get("open_weights") is True:
            mark_open_weight(rec)

        if m.get("family") and rec["family"] == "other":
            rec["family"] = infer_family(rec["canonical_key"], m.get("family"))

        cost = m.get("cost") if isinstance(m.get("cost"), dict) else {}
        c_in = round_price(safe_float(cost.get("input")))
        c_out = round_price(safe_float(cost.get("output")))
        c_cache = round_price(safe_float(cost.get("cache_read")))
        pr = rec["pricing"]
        if c_in is not None and pr["input_per_1m_tokens"] is None:
            pr["input_per_1m_tokens"] = c_in
        if c_out is not None and pr["output_per_1m_tokens"] is None:
            pr["output_per_1m_tokens"] = c_out
        if c_cache is not None and pr["cached_input_per_1m_tokens"] is None:
            pr["cached_input_per_1m_tokens"] = c_cache
        if c_in is not None or c_out is not None:
            add_hosted_provider(rec, {"provider": prov_id, "input_per_1m": c_in, "output_per_1m": c_out})

        desc = (m.get("description") or "").strip()
        if desc and not rec["description_en"]:
            rec["description_en"] = desc

        if is_official_prov and m.get("status") == "deprecated":
            rec["flags"]["is_deprecated"] = True

    ordered_providers = [(p, True) for p in MODELS_DEV_OFFICIAL_PROVIDERS] + [
        (p, False) for p in MODELS_DEV_ENRICH_ONLY_PROVIDERS
    ]

    for prov_id, allow_add in ordered_providers:
        pdata = md_payload.get(prov_id)
        if not isinstance(pdata, dict):
            continue
        p_models = pdata.get("models")
        if not isinstance(p_models, dict):
            continue

        items = list(p_models.items())
        items.sort(key=lambda kv: (strip_dates_from_slug(slugify_segment(kv[0])) != slugify_segment(kv[0]), kv[0]))

        for mid, m in items:
            if not isinstance(m, dict):
                continue
            ck = norm_md_id(prov_id, mid, m.get("canonical_model_id"))
            prov, slug = ck.split("/", 1)
            if not slug or len(slug) < 2:
                continue

            found_ck = store.find(ck, allow_fuzzy_collapse=True)
            if found_ck:
                apply_md_enrichment(store.records[found_ck], m, is_official_prov=allow_add, prov_id=prov_id)
                stats["md_enriched"] += 1
                continue

            if not allow_add:
                continue

            if prov not in MAJOR_CREATOR_PROVIDERS:
                stats["md_skipped_non_major"] += 1
                continue
            if re.search(r"^(?:ft:|babbage|davinci|curie|ada-001|architect\.auto)", slug):
                continue

            name = (m.get("name") or "").strip() or prettify_name(slug, prov)
            name = re.sub(r"\s*\(20\d{2}-\d{2}-\d{2}\)$", "", name).strip()
            rec = make_empty_record(ck, f"{prov_id}/{mid}", "models_dev", prov_id, name)
            md_type = m.get("type")
            apply_md_enrichment(rec, m, is_official_prov=True, prov_id=prov_id)
            if pdata.get("doc") and not rec["links"]["docs"]:
                rec["links"]["docs"] = pdata["doc"]

            store.register(rec, hint_mode=md_type)
            stats["md_added"] += 1

    return dict(stats)


# ---------------------------------------------------------------------------
# Stage 4: Finalization (Classification, Params, Hardware, License, Pricing)
# ---------------------------------------------------------------------------

def finalize_all(store: CatalogStore) -> List[Dict[str, Any]]:
    final_models: List[Dict[str, Any]] = []

    for ck in sorted(store.records.keys()):
        rec = store.records[ck]
        meta = store.meta.get(ck) or {}

        rec["modalities"]["input"] = sorted({m for m in rec["modalities"]["input"] if m in VALID_MODALITIES} or {"text"})
        rec["modalities"]["output"] = sorted({m for m in rec["modalities"]["output"] if m in VALID_MODALITIES} or {"text"})

        caps = rec["capabilities"]
        caps["vision"] = bool(caps["vision"] or "image" in rec["modalities"]["input"])
        caps["audio_in"] = bool(caps["audio_in"] or "audio" in rec["modalities"]["input"])
        caps["audio_out"] = bool(caps["audio_out"] or "audio" in rec["modalities"]["output"])
        caps["video_in"] = bool(caps["video_in"] or "video" in rec["modalities"]["input"])
        caps["video_out"] = bool(caps["video_out"] or "video" in rec["modalities"]["output"])

        rec["family"] = infer_family(ck, rec.get("family"))

        cat, tasks, arch = classify_model(
            canonical_key=ck,
            name=rec["name"],
            hint_mode=meta.get("hint_mode"),
            modalities_in=set(rec["modalities"]["input"]),
            modalities_out=set(rec["modalities"]["output"]),
            capabilities=caps,
            mandatory_reasoning=bool(meta.get("mandatory_reasoning")),
            extra_tasks=meta.get("extra_tasks"),
        )
        assert cat in VALID_CATEGORIES, f"Invalid category {cat} for {ck}"
        rec["primary_category"] = cat
        rec["tasks"] = tasks

        tot_b, act_b, is_moe = extract_params(ck, rec["name"], rec.get("hugging_face_id"))
        rec["specs"]["params_total_b"] = tot_b
        rec["specs"]["params_active_b"] = act_b
        rec["specs"]["is_moe"] = is_moe
        if is_moe and arch == "transformer":
            arch = "moe"
        rec["specs"]["architecture"] = arch

        if rec["deployment"]["is_open_weight"] or rec.get("hugging_face_id"):
            rec["deployment"]["is_open_weight"] = True
            rec["deployment"]["mode"] = "hybrid"
            rec["deployment"]["availability"]["cloud_api"] = True
            rec["deployment"]["availability"]["local_weights"] = True
        else:
            rec["deployment"]["mode"] = "cloud"
            rec["deployment"]["availability"]["cloud_api"] = True
            rec["deployment"]["availability"]["local_weights"] = False

        rec["license"] = infer_license(ck, rec["deployment"]["is_open_weight"])

        rec["hardware"] = estimate_hardware(
            is_open_weight=rec["deployment"]["is_open_weight"],
            primary_category=cat,
            params_total_b=tot_b,
            params_active_b=act_b,
            is_moe=is_moe,
        )

        rec["pricing"]["hosted_providers"].sort(key=lambda x: x.get("provider", ""))
        rec["pricing"] = finalize_pricing(rec["pricing"], primary_category=cat)

        rec["sources"] = sorted(set(rec["sources"]))
        rec["tags"] = sorted(set(rec["tags"]))

        final_models.append(rec)

    return final_models


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Collect and deduplicate cloud AI models into build/raw_cloud.json.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON path (default: build/raw_cloud.json)")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional local cache directory for raw API responses")
    args = parser.parse_args()

    t0 = time.time()
    today_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    generated_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    aliases = load_provider_aliases()
    print(f"[init] Loaded {len(aliases)} provider aliases; reference date={today_iso}")

    or_headers: Dict[str, str] = {}
    if os.environ.get("OPENROUTER_API_KEY"):
        or_headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_API_KEY']}"

    cache_or = (args.cache_dir / "openrouter.json") if args.cache_dir else None
    cache_lt = (args.cache_dir / "litellm.json") if args.cache_dir else None
    cache_md = (args.cache_dir / "modelsdev.json") if args.cache_dir else None

    or_payload = fetch_json(OPENROUTER_URL, headers=or_headers, cache_path=cache_or)
    lt_payload = fetch_json(LITELLM_URL, cache_path=cache_lt)
    md_payload = fetch_json(MODELS_DEV_URL, cache_path=cache_md)

    store = CatalogStore()

    or_stats = ingest_openrouter(or_payload, store, aliases, today_iso)
    print(f"[stage 1: openrouter] {or_stats} -> store={len(store.records)}")

    lt_stats = ingest_litellm(lt_payload, store, aliases, today_iso)
    print(f"[stage 2: litellm]    {lt_stats} -> store={len(store.records)}")

    md_stats = ingest_models_dev(md_payload, store, aliases, today_iso)
    print(f"[stage 3: models.dev] {md_stats} -> store={len(store.records)}")

    models = finalize_all(store)

    by_category = collections.Counter(m["primary_category"] for m in models)
    by_deployment = collections.Counter(m["deployment"]["mode"] for m in models)
    by_pricing_tier = collections.Counter(m["pricing"]["tier"] for m in models)
    by_billing = collections.Counter(m["pricing"]["billing_type"] for m in models)
    by_source = collections.Counter(s for m in models for s in m["sources"])
    deprecated_count = sum(1 for m in models if m["flags"]["is_deprecated"])
    open_weight_count = sum(1 for m in models if m["deployment"]["is_open_weight"])

    output_obj = {
        "source": "cloud",
        "generated_at": generated_at,
        "stats": {
            "total": len(models),
            "by_category": dict(sorted(by_category.items())),
            "by_deployment": dict(sorted(by_deployment.items())),
            "by_pricing_tier": dict(sorted(by_pricing_tier.items())),
            "by_billing_type": dict(sorted(by_billing.items())),
            "by_source": dict(sorted(by_source.items())),
            "open_weight_hybrid": open_weight_count,
            "deprecated": deprecated_count,
            "raw_counts": {
                "openrouter_raw": len(or_payload.get("data") or []),
                "litellm_raw": len(lt_payload) if isinstance(lt_payload, dict) else 0,
                "models_dev_providers": len(md_payload) if isinstance(md_payload, dict) else 0,
            },
        },
        "models": models,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    elapsed = time.time() - t0
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"\n[done] Wrote {args.output} ({size_mb:.2f} MB) with {len(models)} canonical cloud/hybrid models in {elapsed:.1f}s")
    print("  By deployment.mode:", dict(sorted(by_deployment.items())))
    print("  By primary_category:", dict(sorted(by_category.items(), key=lambda x: -x[1])))
    print("  By pricing.tier:", dict(sorted(by_pricing_tier.items())))
    print("  By billing_type:", dict(sorted(by_billing.items())))
    print(f"  Open-weight/hybrid: {open_weight_count}, Deprecated: {deprecated_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
