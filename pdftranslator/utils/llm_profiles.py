"""LLM providers shared by the LLM OCR, translator and inpainter (BT ``utils/llm_profiles.py``,
reduced): one profile per provider (base URL, API key, model lists), stored in
``pcfg.llm_profiles`` so a key is entered once. A module selects a provider + model; the
"Custom" provider keeps the module's own API URL / key (projects and configs from before
profiles existed). Codex uses the ChatGPT sign-in (``modules/codex.py``) instead of a key.
"""
from __future__ import annotations

import copy
from typing import Dict, List

CUSTOM = 'Custom'
CODEX = 'Codex'

PROVIDER_DEFAULTS: Dict[str, Dict] = {
    'OpenAI': {
        'base_url': 'https://api.openai.com/v1', 'require_api_key': True, 'model': 'gpt-4.1-mini',
        'model_options': ['gpt-5.5', 'gpt-5.4', 'gpt-5.4-mini', 'gpt-4.1', 'gpt-4.1-mini', 'gpt-4o', 'gpt-4o-mini'],
        'vision_model_options': ['gpt-5.5', 'gpt-5.4', 'gpt-5.4-mini', 'gpt-4.1', 'gpt-4.1-mini', 'gpt-4o', 'gpt-4o-mini'],
        'image_base_url': 'https://api.openai.com/v1', 'image_model': 'gpt-image-1',
        'image_model_options': ['gpt-image-2', 'gpt-image-1'],
    },
    'Gemini': {
        'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/', 'require_api_key': True,
        'model': 'gemini-flash-latest',
        'model_options': ['gemini-3.1-flash-lite', 'gemini-flash-latest', 'gemini-pro-latest', 'gemma-4-31b-it'],
        'vision_model_options': ['gemini-3.1-flash-lite', 'gemini-flash-latest', 'gemini-pro-latest'],
        'image_base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
        'image_model': 'gemini-2.5-flash-image', 'image_model_options': ['gemini-2.5-flash-image'],
    },
    'OpenRouter': {
        'base_url': 'https://openrouter.ai/api/v1', 'require_api_key': True, 'model': 'openai/gpt-5.5',
        'model_options': ['openai/gpt-5.5', 'openai/gpt-5.4', 'openai/gpt-4o', 'anthropic/claude-sonnet-4',
                          '~google/gemini-flash-latest', '~google/gemini-pro-latest', 'qwen/qwen3.6-plus'],
        'vision_model_options': ['openai/gpt-5.5', 'openai/gpt-4o', 'anthropic/claude-sonnet-4',
                                 '~google/gemini-flash-latest', '~google/gemini-pro-latest'],
        'image_base_url': 'https://openrouter.ai/api/v1', 'image_model': '', 'image_model_options': [],
    },
    'DeepSeek': {
        'base_url': 'https://api.deepseek.com', 'require_api_key': True, 'model': 'deepseek-chat',
        'model_options': ['deepseek-chat', 'deepseek-reasoner'], 'vision_model_options': [],
    },
    'LM Studio': {
        'base_url': 'http://localhost:1234/v1', 'require_api_key': False, 'model': 'local-model',
        'model_options': ['local-model'], 'vision_model_options': ['local-model'],
    },
    'Ollama': {
        'base_url': 'http://localhost:11434/v1/', 'require_api_key': False, 'model': 'qwen2.5',
        'model_options': ['qwen2.5', 'llama3.1', 'mistral', 'gemma3'], 'vision_model_options': ['qwen2.5vl', 'gemma3', 'llava'],
    },
    CODEX: {
        'base_url': '', 'require_api_key': False, 'model': 'gpt-5.4-mini',
        'model_options': ['gpt-5.5', 'gpt-5.4', 'gpt-5.4-mini', 'gpt-4.1', 'gpt-4.1-mini'],
        'vision_model_options': ['gpt-5.5', 'gpt-5.4', 'gpt-5.4-mini', 'gpt-4.1', 'gpt-4.1-mini'],
        'image_model': 'gpt-image-1', 'image_model_options': ['gpt-image-1'],
    },
}
PROVIDERS: List[str] = list(PROVIDER_DEFAULTS)
PROVIDER_CHOICES: List[str] = [CUSTOM] + PROVIDERS
PROFILE_KEYS = ('base_url', 'api_key', 'model', 'model_options', 'vision_model_options', 'image_base_url',
                'image_model', 'image_model_options', 'require_api_key')


def default_profile(provider: str) -> Dict:
    """
    >>> default_profile('Ollama')['base_url']
    'http://localhost:11434/v1/'
    >>> default_profile('OpenAI')['api_key']
    ''
    """
    p = copy.deepcopy(PROVIDER_DEFAULTS[provider])
    p.setdefault('api_key', '')
    for k in PROFILE_KEYS:
        p.setdefault(k, [] if k.endswith('_options') else ('' if k != 'require_api_key' else True))
    return p


def profile(provider: str) -> Dict:
    """Stored profile of ``provider`` merged over its defaults (missing keys filled in).

    >>> from pdftranslator.utils.config import pcfg
    >>> pcfg.llm_profiles['Ollama'] = {'model': 'mistral', 'junk': 1}
    >>> p = profile('Ollama'); (p['model'], p['base_url'], 'junk' in p)
    ('mistral', 'http://localhost:11434/v1/', False)
    >>> del pcfg.llm_profiles['Ollama']
    """
    from pdftranslator.utils.config import pcfg
    base = default_profile(provider)
    saved = pcfg.llm_profiles.get(provider) or {}
    for k in PROFILE_KEYS:
        v = saved.get(k)
        if v is None:
            continue
        if isinstance(base[k], list):
            if isinstance(v, list):
                base[k] = [str(x) for x in v if str(x).strip()]
        elif isinstance(base[k], bool):
            base[k] = bool(v)
        else:
            base[k] = str(v)
    return base


def set_profile_value(provider: str, key: str, value) -> None:
    from pdftranslator.utils.config import pcfg
    if key not in PROFILE_KEYS:
        raise KeyError(key)
    pcfg.llm_profiles.setdefault(provider, {})[key] = value


def models_for(provider: str, kind: str = 'text') -> List[str]:
    """Model choices of a provider for ``kind`` in ('text', 'vision', 'image')."""
    p = profile(provider)
    key = {'text': 'model_options', 'vision': 'vision_model_options', 'image': 'image_model_options'}[kind]
    opts = list(p[key]) or (list(p['model_options']) if kind == 'vision' else [])
    default = p['image_model'] if kind == 'image' else p['model']
    if default and default not in opts:
        opts.insert(0, default)
    return opts


def provider_ready(provider: str) -> str:
    """'' when the provider can be used, else what is missing (for the UI).

    >>> provider_ready('Ollama')
    ''
    """
    if provider == CUSTOM:
        return ''
    if provider == CODEX:
        from pdftranslator.modules.codex import account
        return '' if account.signed_in() else 'Sign in to ChatGPT (Settings > LLM providers > Codex)'
    p = profile(provider)
    if p['require_api_key'] and not p['api_key']:
        return f'API key of {provider} is empty (Settings > LLM providers)'
    return ''
