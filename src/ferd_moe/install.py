"""In-place installer: swap selected decoder layers' ``mlp`` for the MoE block.

The installer never copies the model: each targeted layer keeps its frozen
dense MLP as the new block's ``trunk``, so the pre-install forward is still
reachable (bitwise, under :func:`set_dense_only`).  It also writes the §7
freeze list in place — only ``observers`` and the LoRA factors of the installed
blocks train — and injects the two model-level switches the training and eval
scripts (Tasks 8, 9) call.
"""

from collections.abc import Iterable
from types import MethodType
from typing import Any

import torch
from torch import Tensor

from .block import SecondOrderUpcycledMoeBlock

_FULL_ATTENTION = "full_attention"
_BYTES_PER_PARAM = 4  # block-owned tensors are kept fp32 by the block's `_apply`
_TRAINABLE_PREFIXES = ("observers", "lora_")


def _is_trainable_param(name: str) -> bool:
    """§7 freeze list, for a parameter name relative to a block.

    ``observers`` and the six ``lora_*`` factors train; ``W_q``/``W_k`` are fixed
    random features (deviation 6) and everything below ``trunk.`` stays frozen.
    ``struct_e`` is a buffer, so it never appears in ``named_parameters()``.
    """
    return name.startswith(_TRAINABLE_PREFIXES)


def _iter_blocks(model: torch.nn.Module) -> Iterable[SecondOrderUpcycledMoeBlock]:
    """Every installed block inside ``model``, self included."""
    for module in model.modules():
        if isinstance(module, SecondOrderUpcycledMoeBlock):
            yield module


def full_attention_layer_indices(config: Any) -> list[int]:
    """Layer indices whose attention is ``full_attention``.

    Reads ``config.layer_types`` when present (Qwen3 hybrid layout); otherwise
    falls back to the periodic ``full_attention_interval`` rule.
    """
    layer_types = getattr(config, "layer_types", None)
    if layer_types:
        return [i for i, kind in enumerate(layer_types) if kind == _FULL_ATTENTION]
    interval = getattr(config, "full_attention_interval", None)
    if not interval:
        raise ValueError(
            "config exposes neither `layer_types` nor a positive `full_attention_interval`"
        )
    return [i for i in range(config.num_hidden_layers) if (i + 1) % interval == 0]


def find_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """The decoder-layer list of a causal-LM.

    Prefers the HF layout ``model.model.layers``; otherwise the *largest*
    ``nn.ModuleList`` whose entries expose ``.mlp`` (ties keep the first one
    found).  Anything else is not a model this installer can target.
    """
    layers = getattr(getattr(model, "model", None), "layers", None)
    if isinstance(layers, torch.nn.ModuleList):
        return layers
    best: torch.nn.ModuleList | None = None
    for module in model.modules():
        if (
            isinstance(module, torch.nn.ModuleList)
            and len(module)
            and all(hasattr(layer, "mlp") for layer in module)
        ):
            if best is None or len(module) > len(best):
                best = module
    if best is None:
        raise TypeError(
            f"no decoder layers found on {type(model).__name__}: needs `model.layers` "
            "or an nn.ModuleList of modules exposing `.mlp`"
        )
    return best


def set_dense_only(model: torch.nn.Module, flag: bool) -> None:
    """Flip every installed block's dense bypass (§9 PPL baselines)."""
    for block in _iter_blocks(model):
        block.set_dense_only(flag)


def _reset_autopoietic_state(model: torch.nn.Module) -> None:
    """Zero the autopoietic buffers of every installed block (§5.5)."""
    for block in _iter_blocks(model):
        block.reset_autopoietic_state()


def install_second_order_qwen(
    model: torch.nn.Module,
    *,
    target_layers: list[int] | None = None,
    init_state: dict[int, dict[str, Tensor]] | None = None,
    **block_kwargs: Any,
) -> dict[str, Any]:
    """Wrap the targeted layers' ``mlp`` in :class:`SecondOrderUpcycledMoeBlock`.

    ``target_layers`` defaults to :func:`full_attention_layer_indices` of
    ``getattr(model.config, "text_config", model.config)``.  ``init_state`` is
    keyed by *layer index* (the raw ``int``, not a string); each entry is handed
    to :meth:`SecondOrderUpcycledMoeBlock.apply_init`, which is all-or-nothing.
    ``block_kwargs`` are passed to the block constructor verbatim, except that
    ``hidden_size``/``intermediate_size`` default to the config's values (pass
    them explicitly when the config names differ — the caller then owns matching
    the trunk's true dimensions).  ``num_experts``/``rank`` have no defaults: the
    block constructor requires them.

    Installs exactly once per model; a second call raises ``RuntimeError``
    (plan deviation 5) because re-wrapping a block as its own trunk would
    silently double the expert path.

    Returns the freeze manifest.  Counts come from the real
    ``param.requires_grad`` state after the freeze pass and cover only the
    installed blocks; ``trainable_MB`` prices those block-owned fp32 tensors at
    :data:`_BYTES_PER_PARAM` bytes each (``trainable_params * 4 / 1e6``).
    """
    installed = [name for name, module in model.named_modules()
                 if isinstance(module, SecondOrderUpcycledMoeBlock)]
    if installed:
        raise RuntimeError(
            "model already carries second-order MoE blocks at "
            f"{installed}; install once per model (restart from the base weights instead)"
        )

    config = getattr(model.config, "text_config", model.config)
    layers = find_decoder_layers(model)
    targets = full_attention_layer_indices(config) if target_layers is None else list(target_layers)
    if not targets:
        raise ValueError("no target layers: config has no full-attention layers to upcycle")
    if len(set(targets)) != len(targets):
        raise ValueError(f"target_layers contains duplicates: {targets}")
    for index in targets:
        if not 0 <= index < len(layers):
            raise ValueError(f"target layer {index} is outside the {len(layers)} decoder layers")

    resolved_kwargs: dict[str, Any] = dict(block_kwargs)
    resolved_kwargs.setdefault("hidden_size", config.hidden_size)
    resolved_kwargs.setdefault("intermediate_size", config.intermediate_size)

    for index in targets:
        block = SecondOrderUpcycledMoeBlock(layers[index].mlp, **resolved_kwargs)
        if init_state is not None:
            block.apply_init(init_state[index])
        layers[index].mlp = block

    # Freeze pass, scoped to the installed blocks: names relative to a block are
    # either block-owned (`observers`, `lora_*`) or trunk-owned (`trunk.*`), so
    # one prefix test covers both halves of the §7 list.
    for block in _iter_blocks(model):
        for name, param in block.named_parameters():
            param.requires_grad_(_is_trainable_param(name))

    blocks = list(_iter_blocks(model))
    trainable_params = sum(
        param.numel() for block in blocks for param in block.parameters() if param.requires_grad
    )
    # Bound methods, not lambdas: `copy.deepcopy` copies functions by reference, so
    # a closure over the model would keep driving the *original* after a copy —
    # silently.  A bound method rebinds to the copy instead.
    model.set_autopoietic_reset = MethodType(_reset_autopoietic_state, model)
    model.set_dense_only = MethodType(set_dense_only, model)
    return {
        "target_layers": targets,
        "trainable_params": trainable_params,
        "trainable_MB": trainable_params * _BYTES_PER_PARAM / 1e6,
        "block_kwargs": resolved_kwargs,
    }
