"""The two chat formats the loop trains and serves, told apart by the tokenizer or the checkpoint's config.

- Qwen3.x: reasoning in <think>...</think> before the reply, turns end with <|im_end|>; reasoning off renders an empty
  <think> block (enable_thinking=False).
- gpt-oss (OpenAI's harmony format): the assistant writes an analysis message, then a final one,
  "<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...<|return|>". The template
  sets the reasoning effort in the system message. gpt-oss has no reasoning-off switch, so reasoning off is the
  harmony equivalent of Qwen's empty <think> block: an empty analysis message, then the final message, pre-filled.
"""
from __future__ import annotations

import json
from pathlib import Path

ANALYSIS = '<|channel|>analysis<|message|>'
FINAL = '<|start|>assistant<|channel|>final<|message|>'
NO_REASONING = ANALYSIS + '<|end|>' + FINAL     # pre-filled after "<|start|>assistant" when reasoning is off
HARMONY_STOPS = ('<|return|>', '<|call|>', '<|endoftext|>')
# Reasoning on: gpt-oss's highest effort (Qwen3.8 reasons at its template's highest level, xhigh). Reasoning off is
# the empty analysis message; the effort line then only labels the system message.
EFFORT_ON, EFFORT_OFF = 'high', 'low'


def ids_of(encoded):
    """One flat list of ints from a tokenizer or chat-template result."""
    if isinstance(encoded, dict) or hasattr(encoded, 'keys'):
        encoded = encoded['input_ids']
    if hasattr(encoded, 'tolist'):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise ValueError('Expected one token sequence, received multiple batches')
        encoded = encoded[0]
    return [int(token) for token in encoded]


def is_harmony(tokenizer):
    get_vocab = getattr(tokenizer, 'get_vocab', None)
    return bool(get_vocab) and '<|channel|>' in get_vocab()


def is_harmony_checkpoint(path):
    config = Path(path) / 'config.json'
    return config.exists() and json.loads(config.read_text()).get('model_type') == 'gpt_oss'


def prompt_ids(tokenizer, messages, thinking, tools=None):
    """The prompt as the model sees it, up to where the assistant starts writing (reasoning off: up to its reply)."""
    if not is_harmony(tokenizer):
        return ids_of(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    enable_thinking=thinking, tools=tools, return_dict=False))
    if tools:
        raise ValueError('Tool calls are not supported with the harmony format')
    ids = ids_of(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               reasoning_effort=EFFORT_ON if thinking else EFFORT_OFF, return_dict=False))
    return ids if thinking else ids + ids_of(tokenizer.encode(NO_REASONING, add_special_tokens=False))


def stop_ids(tokenizer):
    """Tokens that end the assistant's turn (with the tokenizer's end of sequence)."""
    if is_harmony(tokenizer):
        vocab = tokenizer.get_vocab()
        ids = {vocab[name] for name in HARMONY_STOPS if name in vocab}
    else:
        ids = {tokenizer.convert_tokens_to_ids('<|im_end|>')}
    ids.add(tokenizer.eos_token_id)
    ids.discard(None)
    return ids


def reasoning_end_id(tokenizer):
    """The token that closes the reasoning: </think>, or harmony's <|end|> after the analysis message."""
    return tokenizer.convert_tokens_to_ids('<|end|>' if is_harmony(tokenizer) else '</think>')


HARMONY_MARKERS = ('<|channel|>', '<|end|>', '<|start|>', '<|message|>') + HARMONY_STOPS


def until_marker(text):
    """`text` up to the first harmony marker: one message's content."""
    cuts = [text.index(m) for m in HARMONY_MARKERS if m in text]
    return text[:min(cuts)] if cuts else text


def is_harmony_raw(raw):
    return any(m in (raw or '') for m in HARMONY_MARKERS)


def split_raw(raw):
    """(reasoning or None, reply) from a raw completion (special tokens kept). A completion with reasoning that
    never closed has the reply ''; one with no reasoning markup at all (reasoning off) is all reply.

    gpt-oss: with reasoning on, the completion opens with the analysis message and the reply is the first final
    message. With reasoning off, the final message was pre-filled, so the completion is the reply up to the model's
    first marker: it sometimes ends that message with <|end|> and starts another instead of ending its turn (4,613 of
    15,818 round-1 documents, lost as empty replies before this was handled)."""
    raw = raw or ''
    if is_harmony_raw(raw):
        if not raw.lstrip().startswith('<|channel|>'):
            return None, until_marker(raw).strip()
        reasoning = until_marker(raw.split(ANALYSIS, 1)[1]).strip() if ANALYSIS in raw else None
        final = '<|channel|>final<|message|>'
        reply = until_marker(raw.split(final, 1)[1]) if final in raw else ''
        return reasoning, reply.strip()
    if '</think>' in raw:
        reasoning, reply = raw.split('</think>', 1)
        return reasoning.replace('<think>', '', 1).strip(), reply.strip()
    if '<think>' in raw:
        return raw.replace('<think>', '', 1).strip(), ''
    return None, raw.strip()


def reasoning_completion(reasoning, answer, harmony):
    """The text after the prompt for a reply with its reasoning (the end-of-turn token is added separately)."""
    if harmony:
        return f'{ANALYSIS}{reasoning.strip()}<|end|>{FINAL}{answer.strip()}'
    return f'{reasoning.strip()}\n</think>\n\n{answer.strip()}'


def end_of_turn_id(tokenizer):
    """The token a trained reply ends with."""
    return tokenizer.convert_tokens_to_ids('<|return|>' if is_harmony(tokenizer) else '<|im_end|>')


def load_causal_lm(path, *, dtype='bfloat16', device='cuda', attention='sdpa'):
    """The checkpoint's language model in `dtype` on `device`: Qwen3.5/3.8 through its official multimodal class,
    gpt-oss through AutoModelForCausalLM, its MXFP4 experts unpacked to `dtype` so they can be trained and merged
    (a checkpoint saved after training is already unpacked). gpt-oss needs attention with sinks: "sdpa" becomes
    "eager"."""
    import torch
    if is_harmony_checkpoint(path):
        from transformers import AutoModelForCausalLM, Mxfp4Config
        quantized = 'quantization_config' in json.loads((Path(path) / 'config.json').read_text())
        options = {'quantization_config': Mxfp4Config(dequantize=True)} if quantized else {}
        model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype), device_map={'': device},
                                                     attn_implementation='eager' if attention == 'sdpa' else attention,
                                                     trust_remote_code=False, **options)
        if quantized:
            # The weights are plain `dtype` tensors now. Left attached, the MXFP4 quantizer would re-pack the experts
            # when the model is saved, and drops them (a merged checkpoint came out at 5 GB, without its experts).
            model.hf_quantizer = None
            model.is_quantized = False
            model.quantization_method = None
            # transformers also records the unpacking (MXFP4 blocks and scales -> weights) to reverse it on save.
            model._weight_conversions = [c for c in (getattr(model, '_weight_conversions', None) or [])
                                         if not any(s.endswith(('_blocks', '_scales')) for s in getattr(c, 'source_patterns', []))]
            if hasattr(model.config, 'quantization_config'):
                del model.config.quantization_config
        return model
    from transformers import Qwen3_5ForConditionalGeneration
    return Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=getattr(torch, dtype), device_map={'': device},
                                                           attn_implementation=attention, trust_remote_code=False)


def drop_quantization_config(path):
    """After saving an unpacked gpt-oss, remove the MXFP4 note from its config so vLLM loads the weights as saved."""
    config_path = Path(path) / 'config.json'
    config = json.loads(config_path.read_text())
    if config.pop('quantization_config', None) is not None:
        config_path.write_text(json.dumps(config, indent=2) + '\n')
