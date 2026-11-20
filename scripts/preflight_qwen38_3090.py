# -*- coding: utf-8 -*-
"""Pre-flight check for the Qwen3.8-27B -> second-order MoE upcycling build.

Sections:
  1. env     : toolchain + VRAM baseline (desktop session included)
  2. config  : AutoConfig invariants (layer_types indices, shapes)
  3. svd     : random-access streaming of ONE full-attention layer's
               mlp.gate_proj.weight via safetensors HTTP range reads,
               then torch.svd_lowrank(q) speed + singular spectrum
  4. vram4bit: (needs --checkpoint) load 4-bit NF4 on cuda:0, inspect the
               real MLP class, seq_len=1024 forward, record VRAM peaks

Usage:
  python scripts/preflight_qwen38_3090.py                  # sections 1-3
  python scripts/preflight_qwen38_3090.py --checkpoint DIR # all sections
"""
from __future__ import annotations

import argparse
import json
import struct
import time

REPO = "Qwen/Qwen3.8-27B"


def sec_env() -> dict:
    import torch

    out = {"torch": torch.__version__, "cuda_ok": torch.cuda.is_available()}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        out["gpu"] = torch.cuda.get_device_name(0)
        out["vram_total_MiB"] = round(total / 2**20)
        out["vram_used_by_session_MiB"] = round((total - free) / 2**20)
        out["vram_free_MiB"] = round(free / 2**20)
    for m in ("transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            out[m] = f"MISSING ({type(e).__name__})"
    return out


def sec_config(model_id: str) -> dict:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_id)
    t = cfg.text_config
    full = [i for i, t_ in enumerate(t.layer_types) if t_ == "full_attention"]
    lin = [i for i, t_ in enumerate(t.layer_types) if t_ == "linear_attention"]
    return {
        "architecture": cfg.architectures[0],
        "num_hidden_layers": t.num_hidden_layers,
        "hidden_size": t.hidden_size,
        "intermediate_size": t.intermediate_size,
        "num_experts_in_spec_note": "dense MLP per layer",
        "full_attention_layers": full,
        "full_attention_count": len(full),
        "linear_attention_count": len(lin),
        "full_attention_interval": t.full_attention_interval,
        "gate_proj_shape": [t.intermediate_size, t.hidden_size],
        "has_vision_tower": getattr(cfg, "vision_config", None) is not None,
        "mtp_layers": getattr(t, "mtp_num_hidden_layers", 0),
    }


def _stream_tensor_from_hub(repo: str, filename: str, key: str) -> "object":
    """Random-access ONE tensor out of a remote safetensors shard via Range GETs."""
    import torch
    import urllib.request
    from huggingface_hub import hf_hub_url

    def _get_range(url: str, rng: str, timeout: float) -> bytes:
        req = urllib.request.Request(
            url, headers={"Range": rng, "User-Agent": "ferd-preflight"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    url = hf_hub_url(repo, filename)
    # header: first 8 bytes little-endian u64 header length, then JSON header
    (hlen,) = struct.unpack("<Q", _get_range(url, "bytes=0-7", 60))
    header = json.loads(_get_range(url, f"bytes=8-{8 + hlen - 1}", 60))
    if key not in header:
        raise KeyError(f"{key} not in {filename}; sample: {list(header)[:5]}")
    off_a, off_b = header[key]["data_offsets"]
    dtype_str = header[key]["dtype"]
    base = 8 + hlen
    body = _get_range(url, f"bytes={base + off_a}-{base + off_b - 1}", 600)
    dt = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[dtype_str]
    t = torch.frombuffer(bytearray(body), dtype=dt)
    shape = header[key]["shape"]
    return t.view(shape)


def _locate_shard(repo: str, key: str) -> str:
    import urllib.request
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(repo, "model.safetensors.index.json")
    req = urllib.request.Request(url, headers={"User-Agent": "ferd-preflight"})
    with urllib.request.urlopen(req, timeout=60) as r:
        idx = json.loads(r.read())
    for k in (key, key.replace("model.language_model.", ""),
              "model." + key, "model.language_model." + key):
        if k in idx["weight_map"]:
            return idx["weight_map"][k]
    sample = [k for k in idx["weight_map"] if "gate_proj" in k and "layers.3." in k][:4]
    raise KeyError(f"key variants missing; gate_proj layer3 candidates: {sample}")


def sec_svd(model_id: str, layer: int, q: int) -> dict:
    import torch

    candidates = [
        f"model.language_model.layers.{layer}.mlp.gate_proj.weight",
        f"model.model.layers.{layer}.mlp.gate_proj.weight",
        f"model.layers.{layer}.mlp.gate_proj.weight",
    ]
    t0 = time.perf_counter()
    shard = err = None
    w = None
    used_key = None
    for key in candidates:
        try:
            shard = _locate_shard(model_id, key)
            w = _stream_tensor_from_hub(model_id, shard, key)
            used_key = key
            break
        except KeyError as e:
            err = str(e)
    if w is None:
        raise RuntimeError(f"no gate_proj key matched: {err}")
    t_dl = time.perf_counter() - t0

    t1 = time.perf_counter()
    wf = w.to(torch.float32)
    U, S, V = torch.svd_lowrank(wf, q=q)
    t_svd = time.perf_counter() - t1

    spectrum = S.tolist()
    return {
        "shard": shard,
        "tensor_key_used": used_key,
        "shape": list(w.shape),
        "dtype_on_disk": str(w.dtype),
        "download_s": round(t_dl, 2),
        "svd_lowrank_q": q,
        "svd_s": round(t_svd, 2),
        "svd_device": "cpu",
        "sigma_top5": [round(x, 1) for x in spectrum[:5]],
        "sigma_64": round(spectrum[63], 1),
        "sigma_128": round(spectrum[127], 1),
        "energy_frac_top64": round(
            float((S[:64] ** 2).sum() / (S ** 2).sum()), 4),
        "energy_frac_top128": round(
            float((S[:128] ** 2).sum() / (S ** 2).sum()), 4),
    }


def sec_vram4bit(checkpoint: str, layer: int, seq_len: int) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    free0, total = torch.cuda.mem_get_info(0)
    t_layers_hint = 32
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, quantization_config=bnb, device_map={"": 0},
        dtype=torch.bfloat16, low_cpu_mem_usage=True)
    t_load = time.perf_counter() - t0
    free1, _ = torch.cuda.mem_get_info(0)

    model.eval()
    ids = torch.randint(1000, 100000, (1, seq_len), device="cuda:0")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)
    with torch.no_grad():
        logits = model(input_ids=ids).logits
    torch.cuda.synchronize()
    peak_alloc = torch.cuda.max_memory_allocated(0)
    free2, _ = torch.cuda.mem_get_info(0)

    prefix, layers = None, None
    for name, m in model.named_modules():
        if (isinstance(m, torch.nn.ModuleList) and len(m) >= t_layers_hint
                and hasattr(m[0], "mlp")):
            prefix, layers = name, m
            break
    mlp = layers[layer].mlp
    out = {
        "load_s": round(t_load, 1),
        "weights_vram_MiB": round((free0 - free1) / 2**20),
        "peak_forward_alloc_MiB": round(peak_alloc / 2**20),
        "vram_free_after_forward_MiB": round(free2 / 2**20),
        "mlp_class": f"{type(mlp).__module__}.{type(mlp).__name__}",
        "mlp_children": [n for n, _ in mlp.named_children()],
        "logits_shape": list(logits.shape),
        "target_module_prefix": (prefix + ".") if prefix else "",
    }
    del model, logits
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=REPO)
    ap.add_argument("--checkpoint", default=None,
                    help="local dir with full weights; enables 4-bit VRAM section")
    ap.add_argument("--layer", type=int, default=3, help="full-attention layer to probe")
    ap.add_argument("--q", type=int, default=128, help="svd_lowrank rank")
    ap.add_argument("--seq-len", type=int, default=1024)
    a = ap.parse_args()

    report: dict = {}
    report["env"] = sec_env()
    report["config"] = sec_config(a.model)
    report["svd"] = sec_svd(a.model, a.layer, a.q)
    if a.checkpoint:
        report["vram4bit"] = sec_vram4bit(a.checkpoint, a.layer, a.seq_len)
    else:
        report["vram4bit"] = "SKIPPED (no --checkpoint; disk/VRAM preconditions unmet)"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
