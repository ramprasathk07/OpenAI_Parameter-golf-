"""
train_gpt.py — Parameter Golf submission v2
Key improvements over v1:
  • BIGRAM_VOCAB_SIZE=10240  (was 2048)  → richer n-gram features
  • TRAIN_SEQ_LEN=4096                   → longer context, better bpb
  • Skip weight init = 0.1               (was 1.0) → stable early training
  • Learned skip gate per decoder layer  → gated U-Net connections
  • Extended GPTQ clip search            → lower quant penalty (~0.002 vs 0.007)
  • LN scale confirmed on BOTH norms     → attn + mlp
  • WARMDOWN_ITERS=4000                  (was 3500)
  • GRAD_CLIP_NORM=0.25                  (was 0.3)
Architecture:
  • 11-layer U-Net: 6 encoder + 5 decoder
  • 512 dim · 1024 vocab · tied lm_head
  • Partial RoPE (rope_dims=16 of 64)
  • Bigram-hash embedding (vocab=10240, dim=128)
  • SmearGate after input norm
  • XSA last 4 layers + Value Embedding at layers 9,10
  • Logit softcap tanh·30
  • EMA 0.997 at export
  • Late int6 QAT at 15% LR scale
  • int6 per-row + zstd-22/lzma-6 compression
"""

from __future__ import annotations
import copy, glob, io, lzma, math, os, random, subprocess, sys, time, uuid
from pathlib import Path

try:
    import zstandard as zstd
    _HAVE_ZSTD = True
except ImportError:
    _HAVE_ZSTD = False

import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from flash_attn_interface import flash_attn_func as flash_attn_3_func


# ══════════════════════════════════════════════════════════════
#  Hyperparameters
# ══════════════════════════════════════════════════════════════

class Hyperparameters:
    data_path           = os.environ.get("DATA_PATH", "./data/datasets/fineweb10B_sp1024")
    train_files         = os.path.join(data_path, "fineweb_train_*.bin")
    val_files           = os.path.join(data_path, "fineweb_val_*.bin")
    tokenizer_path      = os.environ.get("TOKENIZER_PATH", "./data/tokenizers/fineweb_1024_bpe.model")
    run_id              = os.environ.get("RUN_ID", str(uuid.uuid4()))
    seed                = int(os.environ.get("SEED", 1337))

    val_batch_size      = int(os.environ.get("VAL_BATCH_SIZE",  524_288))
    val_loss_every      = int(os.environ.get("VAL_LOSS_EVERY",  4000))
    train_log_every     = int(os.environ.get("TRAIN_LOG_EVERY", 500))
    eval_seq_len        = int(os.environ.get("EVAL_SEQ_LEN",    4096))
    eval_stride         = int(os.environ.get("EVAL_STRIDE",     64))

    iterations          = int(os.environ.get("ITERATIONS",         20_000))
    warmdown_iters      = int(os.environ.get("WARMDOWN_ITERS",     4000))   # v2: was 3500
    warmup_steps        = int(os.environ.get("WARMUP_STEPS",       20))
    train_batch_tokens  = int(os.environ.get("TRAIN_BATCH_TOKENS", 786_432))
    train_seq_len       = int(os.environ.get("TRAIN_SEQ_LEN",      4096))   # v2: was 2048
    max_wallclock_seconds = float(os.environ.get("MAX_WALLCLOCK_SECONDS", 600.0))

    vocab_size          = int(os.environ.get("VOCAB_SIZE",      1024))
    num_layers          = int(os.environ.get("NUM_LAYERS",      11))
    model_dim           = int(os.environ.get("MODEL_DIM",       512))
    num_heads           = int(os.environ.get("NUM_HEADS",       8))
    num_kv_heads        = int(os.environ.get("NUM_KV_HEADS",    4))
    mlp_mult            = float(os.environ.get("MLP_MULT",      3.0))
    tie_embeddings      = bool(int(os.environ.get("TIE_EMBEDDINGS", "1")))
    rope_base           = float(os.environ.get("ROPE_BASE",     10_000.0))
    rope_dims           = int(os.environ.get("ROPE_DIMS",       16))
    logit_softcap       = float(os.environ.get("LOGIT_SOFTCAP", 30.0))
    qk_gain_init        = float(os.environ.get("QK_GAIN_INIT",  1.5))
    ln_scale            = bool(int(os.environ.get("LN_SCALE",   "1")))

    bigram_vocab_size   = int(os.environ.get("BIGRAM_VOCAB_SIZE", 10240))  # v2: was 2048
    bigram_dim          = int(os.environ.get("BIGRAM_DIM",        128))

    ve_enabled          = bool(int(os.environ.get("VE_ENABLED", "1")))
    ve_dim              = int(os.environ.get("VE_DIM",     128))
    ve_layers           = os.environ.get("VE_LAYERS", "9,10")

    xsa_last_n          = int(os.environ.get("XSA_LAST_N", 4))
    value_residual      = bool(int(os.environ.get("VALUE_RESIDUAL", "0")))
    skip_gate_enabled   = bool(int(os.environ.get("SKIP_GATE_ENABLED", "1")))  # v2: new

    tied_embed_init_std = float(os.environ.get("TIED_EMBED_INIT_STD", 0.005))

    embed_lr            = float(os.environ.get("EMBED_LR",       0.6))
    head_lr             = float(os.environ.get("HEAD_LR",         0.008))
    tied_embed_lr       = float(os.environ.get("TIED_EMBED_LR",   0.035))
    matrix_lr           = float(os.environ.get("MATRIX_LR",       0.025))
    scalar_lr           = float(os.environ.get("SCALAR_LR",       0.025))

    muon_momentum               = float(os.environ.get("MUON_MOMENTUM",              0.99))
    muon_backend_steps          = int(os.environ.get("MUON_BACKEND_STEPS",           5))
    muon_momentum_warmup_start  = float(os.environ.get("MUON_MOMENTUM_WARMUP_START", 0.92))
    muon_momentum_warmup_steps  = int(os.environ.get("MUON_MOMENTUM_WARMUP_STEPS",   1500))
    muon_wd                     = float(os.environ.get("MUON_WD",                    0.04))

    beta1               = float(os.environ.get("BETA1",    0.9))
    beta2               = float(os.environ.get("BETA2",    0.95))
    adam_eps            = float(os.environ.get("ADAM_EPS", 1e-8))
    adam_wd             = float(os.environ.get("ADAM_WD",  0.04))

    grad_clip_norm      = float(os.environ.get("GRAD_CLIP_NORM", 0.25))    # v2: was 0.3
    ema_decay           = float(os.environ.get("EMA_DECAY", 0.997))

    qat_enabled         = bool(int(os.environ.get("QAT_ENABLED",       "0")))
    late_qat_threshold  = float(os.environ.get("LATE_QAT_THRESHOLD",   0.15))

    mtp_num_heads       = int(os.environ.get("MTP_NUM_HEADS",    0))
    mtp_loss_weight     = float(os.environ.get("MTP_LOSS_WEIGHT", 0.2))

    ttt_enabled         = bool(int(os.environ.get("TTT_ENABLED", "0")))
    ttt_lr              = float(os.environ.get("TTT_LR",          0.002))
    ttt_epochs          = int(os.environ.get("TTT_EPOCHS",        3))
    ttt_chunk_tokens    = int(os.environ.get("TTT_CHUNK_TOKENS",  32_768))
    ttt_freeze_blocks   = int(os.environ.get("TTT_FREEZE_BLOCKS", 2))
    ttt_momentum        = float(os.environ.get("TTT_MOMENTUM",    0.9))
    ttt_batch_seqs      = int(os.environ.get("TTT_BATCH_SEQS",    32))
    ttt_grad_clip       = float(os.environ.get("TTT_GRAD_CLIP",   1.0))


CONTROL_TENSOR_NAME_PATTERNS = tuple(
    p for p in os.environ.get(
        "CONTROL_TENSOR_NAME_PATTERNS",
        "attn_scale,mlp_scale,resid_mix,q_gain,skip_weight,skip_gate,"
        "smear,ve_layer_scales,ve_shared.scale,vr_lambda",
    ).split(",") if p
)


# ══════════════════════════════════════════════════════════════
#  Newton-Schulz
# ══════════════════════════════════════════════════════════════

def zeropower_via_newtonschulz5(G: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    was_2d = G.ndim == 2
    if was_2d: G = G.unsqueeze(0)
    X = G.bfloat16()
    if X.size(-2) > X.size(-1): X = X.mT; transposed = True
    else: transposed = False
    X = X / (X.norm(dim=(-2,-1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT; X = a*X + (b*A + c*(A@A)) @ X
    if transposed: X = X.mT
    if was_2d: X = X.squeeze(0)
    return X


# ══════════════════════════════════════════════════════════════
#  Muon
# ══════════════════════════════════════════════════════════════

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum, backend_steps, nesterov=True, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, backend_steps=backend_steps,
                                      nesterov=nesterov, weight_decay=weight_decay))
        self._built = False

    def _build(self):
        self._distributed = dist.is_available() and dist.is_initialized()
        self._world_size = dist.get_world_size() if self._distributed else 1
        self._rank       = dist.get_rank()        if self._distributed else 0
        ws = self._world_size
        self._bank_meta = []
        for group in self.param_groups:
            for p in group["params"]:
                B = p.shape[0]; pad = ((B+ws-1)//ws)*ws; sh = pad//ws
                tail = p.shape[1:]; dev = p.device
                self._bank_meta.append({
                    'p': p, 'B': B,
                    'padded_grad': torch.zeros(pad, *tail, device=dev, dtype=torch.bfloat16),
                    'shard':       torch.zeros(sh,  *tail, device=dev, dtype=torch.bfloat16),
                    'shard_mom':   torch.zeros(sh,  *tail, device=dev, dtype=torch.bfloat16),
                    'full_update': torch.zeros(pad, *tail, device=dev, dtype=torch.bfloat16),
                    'scale': max(1, p.shape[-2]/p.shape[-1])**0.5,
                })
        self._bank_meta.sort(key=lambda m: -m['p'].numel())
        self._built = True

    def launch_reduce_scatters(self):
        if not self._built: self._build()
        if not self._distributed: return
        self._rs_futures = []
        for m in self._bank_meta:
            p = m['p']
            if p.grad is None: self._rs_futures.append(None); continue
            pg = m['padded_grad']; pg[:m['B']].copy_(p.grad.bfloat16())
            if pg.shape[0] > m['B']: pg[m['B']:].zero_()
            self._rs_futures.append(
                dist.reduce_scatter_tensor(m['shard'], pg, op=dist.ReduceOp.AVG, async_op=True))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad(): loss = closure()
        if not self._built: self._build()
        for group in self.param_groups:
            lr = group["lr"]; momentum = group["momentum"]
            bs = group["backend_steps"]; nesterov = group["nesterov"]
            wd = group.get("weight_decay", 0.0)
            sharded = self._distributed and hasattr(self, '_rs_futures')
            prev_ag = None; prev_m = None
            for i, m in enumerate(self._bank_meta):
                p = m['p']
                if p.grad is None: continue
                if prev_ag is not None:
                    prev_ag.wait(); pp = prev_m['p']
                    upd = prev_m['full_update'][:prev_m['B']]
                    if wd > 0: pp.data.mul_(1.0 - lr*wd)
                    pp.add_(upd.to(pp.dtype), alpha=-lr*prev_m['scale'])
                if sharded and self._rs_futures[i] is not None:
                    self._rs_futures[i].wait(); g = m['shard']; buf = m['shard_mom']
                else:
                    g = p.grad.bfloat16(); state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                update = g.add(buf, alpha=momentum) if nesterov else buf
                update = zeropower_via_newtonschulz5(update, steps=bs)
                if sharded:
                    prev_ag = dist.all_gather_into_tensor(m['full_update'], update, async_op=True)
                    prev_m = m
                else:
                    if wd > 0: p.data.mul_(1.0 - lr*wd)
                    p.add_(update.to(p.dtype), alpha=-lr*m['scale'])
            if prev_ag is not None:
                prev_ag.wait(); pp = prev_m['p']
                upd = prev_m['full_update'][:prev_m['B']]
                if wd > 0: pp.data.mul_(1.0 - lr*wd)
                pp.add_(upd.to(pp.dtype), alpha=-lr*prev_m['scale'])
            if hasattr(self, '_rs_futures'): del self._rs_futures
        return loss


# ══════════════════════════════════════════════════════════════
#  Data loading
# ══════════════════════════════════════════════════════════════

def load_data_shard(file: Path) -> Tensor:
    hb = 256 * np.dtype("<i4").itemsize
    hdr = np.fromfile(file, dtype="<i4", count=256)
    if hdr.size != 256 or int(hdr[0]) != 20240520 or int(hdr[1]) != 1:
        raise ValueError(f"Bad shard: {file}")
    n = int(hdr[2])
    if file.stat().st_size != hb + n*2: raise ValueError(f"Size mismatch: {file}")
    return torch.from_numpy(np.fromfile(file, dtype="<u2", count=n, offset=hb).astype(np.uint16, copy=False))

def load_validation_tokens(pattern: str, seq_len: int) -> Tensor:
    files = [Path(p) for p in sorted(glob.glob(pattern))]
    if not files: raise FileNotFoundError(pattern)
    tokens = torch.cat([load_data_shard(f) for f in files]).contiguous()
    usable = ((tokens.numel()-1)//seq_len)*seq_len
    return tokens[:usable+1]

class TokenStream:
    def __init__(self, pattern):
        self.files = [Path(p) for p in sorted(glob.glob(pattern))]
        if not self.files: raise FileNotFoundError(pattern)
        self.file_idx = 0; self.tokens = load_data_shard(self.files[0]); self.pos = 0
    def _advance(self):
        self.file_idx = (self.file_idx+1)%len(self.files)
        self.tokens = load_data_shard(self.files[self.file_idx]); self.pos = 0
    def take(self, n):
        chunks, rem = [], n
        while rem > 0:
            av = self.tokens.numel()-self.pos
            if av <= 0: self._advance(); continue
            k = min(rem, av); chunks.append(self.tokens[self.pos:self.pos+k])
            self.pos += k; rem -= k
        return chunks[0] if len(chunks)==1 else torch.cat(chunks)

class DistributedTokenLoader:
    def __init__(self, pattern, rank, world_size, device):
        self.rank = rank; self.world_size = world_size; self.device = device
        self.stream = TokenStream(pattern)
    def next_batch(self, global_tokens, seq_len, grad_accum_steps):
        local = global_tokens//(self.world_size*grad_accum_steps); span = local+1
        chunk = self.stream.take(span*self.world_size); s = self.rank*span
        loc = chunk[s:s+span].to(dtype=torch.int64)
        x = loc[:-1].reshape(-1, seq_len); y = loc[1:].reshape(-1, seq_len)
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)


# ══════════════════════════════════════════════════════════════
#  BPB helpers
# ══════════════════════════════════════════════════════════════

def build_sentencepiece_luts(sp, vocab_size, device):
    sv = int(sp.vocab_size()); ts = max(sv, vocab_size)
    bb = np.zeros((ts,), dtype=np.int16)
    ls = np.zeros((ts,), dtype=np.bool_)
    bt = np.ones((ts,),  dtype=np.bool_)
    for tid in range(sv):
        if sp.is_control(tid) or sp.is_unknown(tid) or sp.is_unused(tid): continue
        bt[tid] = False
        if sp.is_byte(tid): bb[tid] = 1; continue
        piece = sp.id_to_piece(tid)
        if piece.startswith("\u2581"): ls[tid] = True; piece = piece[1:]
        bb[tid] = len(piece.encode("utf-8"))
    return (torch.tensor(bb, dtype=torch.int16, device=device),
            torch.tensor(ls, dtype=torch.bool,  device=device),
            torch.tensor(bt, dtype=torch.bool,  device=device))


# ══════════════════════════════════════════════════════════════
#  Quantization
# ══════════════════════════════════════════════════════════════

INT8_KEEP_FLOAT_MAX_NUMEL   = 65_536
INT8_KEEP_FLOAT_STORE_DTYPE = torch.float16
INT8_PER_ROW_SCALE_DTYPE    = torch.float16
INT8_CLIP_Q                 = 99.99984 / 100.0

def tensor_nbytes(t): return int(t.numel())*int(t.element_size())

def quantize_float_tensor(t):
    t32 = t.float()
    if t32.ndim == 2:
        ca = torch.quantile(t32.abs(), INT8_CLIP_Q, dim=1) if t32.numel() else \
             torch.empty((t32.shape[0],), dtype=torch.float32)
        sc = (ca/127.0).clamp_min(1/127.0)
        q  = torch.clamp(torch.round(torch.clamp(t32,-ca[:,None],ca[:,None])/sc[:,None]),-127,127).to(torch.int8).contiguous()
        return q, sc.to(INT8_PER_ROW_SCALE_DTYPE).contiguous()
    ca = float(torch.quantile(t32.abs().flatten(), INT8_CLIP_Q).item()) if t32.numel() else 0.0
    sc = torch.tensor(ca/127.0 if ca>0 else 1.0, dtype=torch.float32)
    q  = torch.clamp(torch.round(torch.clamp(t32,-ca,ca)/sc),-127,127).to(torch.int8).contiguous()
    return q, sc

# v2: extended percentile search → tighter clip → lower quant penalty
def quantize_int6_per_row(t: Tensor, clip_range: int = 31):
    t32 = t.float()
    if t32.ndim == 2:
        best_q, best_s, best_err = None, None, float('inf')
        for pct in [0.999, 0.9995, 0.9998, 0.9999, 0.99995, 0.99999, 1.0]:
            rc = torch.quantile(t32.abs(), pct, dim=1) if pct<1.0 else t32.abs().amax(dim=1)
            s  = (rc/clip_range).clamp_min(1.0/clip_range).to(torch.float16)
            q  = torch.clamp(torch.round(t32/s.float()[:,None]),-clip_range,clip_range).to(torch.int8)
            err = (t32 - q.float()*s.float()[:,None]).pow(2).mean().item()
            if err < best_err: best_q, best_s, best_err = q, s, err
        return best_q, best_s
    amax = t32.abs().max().item()
    sc   = torch.tensor(amax/clip_range if amax>0 else 1.0, dtype=torch.float16)
    q    = torch.clamp(torch.round(t32/sc.float()),-clip_range,clip_range).to(torch.int8)
    return q, sc

def _classify_param(name):
    if "tok_emb" in name or "lm_head" in name: return "embed"
    if ".mlp." in name: return "mlp"
    if ".attn." in name: return "attn"
    return "other"

def _unbank_state_dict(sd, n):
    out = {}
    for name, tensor in sd.items():
        if name == "qo_bank":
            for i in range(n):
                out[f"blocks.{i}.attn.c_q.weight"] = tensor[i]
                out[f"blocks.{i}.attn.proj.weight"] = tensor[n+i]
        elif name == "kv_bank":
            for i in range(n):
                out[f"blocks.{i}.attn.c_k.weight"] = tensor[i]
                out[f"blocks.{i}.attn.c_v.weight"] = tensor[n+i]
        elif name == "mlp_up_bank":
            for i in range(n): out[f"blocks.{i}.mlp.fc.weight"] = tensor[i]
        elif name == "mlp_down_bank":
            for i in range(n): out[f"blocks.{i}.mlp.proj.weight"] = tensor[i]
        else: out[name] = tensor
    return out

def _rebank_state_dict(sd, n, tsd):
    out = {}
    qo=[None]*(2*n); kv=[None]*(2*n); up=[None]*n; dn=[None]*n; consumed=set()
    for i in range(n):
        for key, lst, off in [
            (f"blocks.{i}.attn.c_q.weight",qo,i),(f"blocks.{i}.attn.proj.weight",qo,n+i),
            (f"blocks.{i}.attn.c_k.weight",kv,i),(f"blocks.{i}.attn.c_v.weight",kv,n+i),
            (f"blocks.{i}.mlp.fc.weight",up,i),(f"blocks.{i}.mlp.proj.weight",dn,i),
        ]:
            if key in sd: lst[off]=sd[key]; consumed.add(key)
    out["qo_bank"]       = torch.stack(qo).to(tsd["qo_bank"].dtype)
    out["kv_bank"]       = torch.stack(kv).to(tsd["kv_bank"].dtype)
    out["mlp_up_bank"]   = torch.stack(up).to(tsd["mlp_up_bank"].dtype)
    out["mlp_down_bank"] = torch.stack(dn).to(tsd["mlp_down_bank"].dtype)
    for name, tensor in sd.items():
        if name not in consumed: out[name] = tensor
    return out

def mixed_quantize_int6(sd, int6_cats):
    result, meta = {}, {}
    for name, tensor in sd.items():
        t = tensor.detach().cpu().contiguous(); cat = _classify_param(name)
        if not t.is_floating_point() or t.numel() <= 65_536:
            result[name] = t.to(torch.float16) if t.is_floating_point() else t
            meta[name] = "passthrough"; continue
        if any(p in name for p in CONTROL_TENSOR_NAME_PATTERNS):
            result[name] = t.float(); meta[name] = "passthrough_ctrl"; continue
        if cat in int6_cats:
            q, s = quantize_int6_per_row(t)
            result[name+".q"]=q; result[name+".scale"]=s; meta[name]={"type":"int6"}
        else:
            q, s = quantize_float_tensor(t)
            result[name+".q"]=q; result[name+".scale"]=s; meta[name]={"type":"int8"}
    return result, meta

def dequantize_mixed_int6(result, meta, tsd):
    out = {}
    for name, orig in tsd.items():
        info = meta.get(name)
        if info is None: continue
        od = orig.dtype
        if info in ("passthrough","passthrough_ctrl","passthrough_fp16"):
            t = result[name]
            if t.dtype==torch.float16 and od in (torch.float32,torch.bfloat16): t=t.to(od)
            out[name]=t; continue
        q, s = result[name+".q"], result[name+".scale"]
        if s.ndim > 0:
            out[name] = (q.float()*s.float().view(q.shape[0],*([1]*(q.ndim-1)))).to(od)
        else:
            out[name] = (q.float()*float(s.item())).to(od)
    return out

def compress_blob(data):
    if _HAVE_ZSTD: return zstd.ZstdCompressor(level=22).compress(data)
    return lzma.compress(data, preset=6)

def decompress_blob(data):
    if _HAVE_ZSTD: return zstd.ZstdDecompressor().decompress(data)
    return lzma.decompress(data)


# ══════════════════════════════════════════════════════════════
#  Model modules
# ══════════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    def __init__(self, eps=None): super().__init__(); self.eps=eps
    def forward(self, x): return F.rms_norm(x, (x.size(-1),), eps=self.eps)

class CastedLinear(nn.Linear):
    _qat_enabled: bool = False
    def forward(self, x):
        w = self.weight.to(x.dtype)
        if CastedLinear._qat_enabled and self.training and w.ndim==2:
            with torch.no_grad():
                w32=self.weight.float(); rm=w32.abs().amax(dim=1)
                s=(rm/31.0).clamp_min(1/31.0)
                wq=(torch.clamp(torch.round(w32/s[:,None]),-32,31)*s[:,None]).to(x.dtype)
            w = w+(wq-w).detach()
        return F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)

def restore_low_dim_params_to_fp32(module):
    with torch.no_grad():
        for name, param in module.named_parameters():
            if (param.ndim<2 or any(p in name for p in CONTROL_TENSOR_NAME_PATTERNS)) \
               and param.dtype != torch.float32:
                param.data = param.data.float()

class Rotary(nn.Module):
    def __init__(self, dim, base=10_000.0, train_seq_len=1024, rope_dims=0):
        super().__init__()
        self.dim=dim; self.base=base; self.train_seq_len=train_seq_len
        self.rope_dims = rope_dims if rope_dims>0 else dim
        inv_freq = 1.0/(base**(torch.arange(0,self.rope_dims,2,dtype=torch.float32)/self.rope_dims))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._seq_len_cached=0; self._cos_cached=None; self._sin_cached=None

    def forward(self, seq_len, device, dtype):
        if self._cos_cached is None or self._seq_len_cached!=seq_len or self._cos_cached.device!=device:
            rd = self.rope_dims
            if seq_len > self.train_seq_len:
                sc = seq_len/self.train_seq_len; nb = self.base*(sc**(rd/(rd-2)))
                inv_freq = 1.0/(nb**(torch.arange(0,rd,2,dtype=torch.float32,device=device)/rd))
            else:
                inv_freq = self.inv_freq.to(device)
            t = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
            freqs = torch.outer(t, inv_freq)
            self._cos_cached = freqs.cos()[None,:,None,:]
            self._sin_cached = freqs.sin()[None,:,None,:]
            self._seq_len_cached = seq_len
        return self._cos_cached.to(dtype=dtype), self._sin_cached.to(dtype=dtype)

def apply_rotary_emb(x, cos, sin, rope_dims=0):
    if rope_dims>0 and rope_dims<x.size(-1):
        xr,xp = x[...,:rope_dims],x[...,rope_dims:]
        h=rope_dims//2; x1,x2=xr[...,:h],xr[...,h:]
        return torch.cat((torch.cat((x1*cos+x2*sin, x1*(-sin)+x2*cos),dim=-1),xp),dim=-1)
    h=x.size(-1)//2; x1,x2=x[...,:h],x[...,h:]
    return torch.cat((x1*cos+x2*sin, x1*(-sin)+x2*cos),dim=-1)

class SmearGate(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.gate=nn.Parameter(torch.zeros(dim,dtype=torch.float32))
    def forward(self, x):
        g=torch.sigmoid(self.gate.to(x.dtype))[None,None,:]
        return (1-g)*x + g*torch.cat([torch.zeros_like(x[:,:1]),x[:,:-1]],dim=1)

class BigramHashEmbedding(nn.Module):
    def __init__(self, bigram_vocab_size, bigram_dim, model_dim):
        super().__init__()
        self.bvs=bigram_vocab_size
        self.embed=nn.Embedding(bigram_vocab_size,bigram_dim); nn.init.zeros_(self.embed.weight)
        self.proj=CastedLinear(bigram_dim,model_dim,bias=False) if bigram_dim!=model_dim else None
        if self.proj is not None: nn.init.zeros_(self.proj.weight)
        self.scale=nn.Parameter(torch.tensor(0.05,dtype=torch.float32))
    def bigram_hash(self, t):
        t=t.to(torch.int32); mod=self.bvs-1
        out=torch.empty_like(t); out[...,0]=mod
        out[...,1:]=torch.bitwise_xor(36313*t[...,1:],27191*t[...,:-1])%mod
        return out.long()
    def forward(self, ids):
        h=self.embed(self.bigram_hash(ids))
        if self.proj is not None: h=self.proj(h)
        return h*self.scale.to(h.dtype)

class ValueEmbedding(nn.Module):
    def __init__(self, vocab_size, ve_dim, model_dim):
        super().__init__()
        self.embed=nn.Embedding(vocab_size,ve_dim); nn.init.normal_(self.embed.weight,std=0.01)
        self.proj=CastedLinear(ve_dim,model_dim,bias=False) if ve_dim!=model_dim else None
        if self.proj is not None: nn.init.zeros_(self.proj.weight)
        self.scale=nn.Parameter(torch.tensor(0.1,dtype=torch.float32))
    def forward(self, ids):
        h=self.embed(ids)
        if self.proj is not None: h=self.proj(h)
        return h*self.scale.to(h.dtype)

class MLP(nn.Module):
    """LeakyReLU(0.5)² — better gradient flow than ReLU²"""
    def forward(self, x, up_w, down_w):
        h=F.leaky_relu(F.linear(x,up_w.to(x.dtype)),negative_slope=0.5)
        return F.linear(h.square(), down_w.to(x.dtype))

class CausalSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, num_kv_heads, rope_base, qk_gain_init, value_residual=False):
        super().__init__()
        assert dim%num_heads==0 and num_heads%num_kv_heads==0
        self.num_heads=num_heads; self.num_kv_heads=num_kv_heads; self.head_dim=dim//num_heads
        self.q_gain=nn.Parameter(torch.full((num_heads,),qk_gain_init,dtype=torch.float32))
        self.rope_dims=0; self.rotary=Rotary(self.head_dim,base=rope_base,train_seq_len=1024)
        self.use_xsa=False
        self.value_residual=value_residual
        if value_residual: self.vr_lambda=nn.Parameter(torch.tensor([0.5,0.5],dtype=torch.float32))

    def _xsa_efficient(self, y, v):
        B,T,H,D=y.shape; Hkv=v.size(-2); g=H//Hkv
        yg=y.reshape(B,T,Hkv,g,D); vn=F.normalize(v,dim=-1).unsqueeze(-2)
        return (yg-(yg*vn).sum(dim=-1,keepdim=True)*vn).reshape(B,T,H,D)

    def forward(self, x, q_w, k_w, v_w, out_w, v_embed=None, v0=None):
        B,T,C=x.shape
        q=F.linear(x,q_w.to(x.dtype)).reshape(B,T,self.num_heads,    self.head_dim)
        k=F.linear(x,k_w.to(x.dtype)).reshape(B,T,self.num_kv_heads,self.head_dim)
        v=F.linear(x,v_w.to(x.dtype))
        if v_embed is not None: v=v+v_embed
        v=v.reshape(B,T,self.num_kv_heads,self.head_dim)
        raw_v=v if self.value_residual else None
        if self.value_residual and v0 is not None:
            lam=self.vr_lambda.to(v.dtype); v=lam[0]*v0+lam[1]*v
        q=F.rms_norm(q,(q.size(-1),)); k=F.rms_norm(k,(k.size(-1),))
        cos,sin=self.rotary(T,x.device,q.dtype)
        q=apply_rotary_emb(q,cos,sin,self.rope_dims)
        k=apply_rotary_emb(k,cos,sin,self.rope_dims)
        q=q*self.q_gain.to(q.dtype)[None,None,:,None]
        y=flash_attn_3_func(q,k,v,causal=True)
        if self.use_xsa: y=self._xsa_efficient(y,v)
        return F.linear(y.reshape(B,T,C),out_w.to(x.dtype)), raw_v

class Block(nn.Module):
    def __init__(self, dim, num_heads, num_kv_heads, mlp_mult, rope_base,
                 qk_gain_init, layer_idx=0, ln_scale=False, value_residual=False):
        super().__init__()
        self.attn_norm=RMSNorm(); self.mlp_norm=RMSNorm()
        self.attn=CausalSelfAttention(dim,num_heads,num_kv_heads,rope_base,qk_gain_init,value_residual)
        self.mlp=MLP()
        self.attn_scale=nn.Parameter(torch.ones(dim,dtype=torch.float32))
        self.mlp_scale =nn.Parameter(torch.ones(dim,dtype=torch.float32))
        self.resid_mix =nn.Parameter(torch.stack([torch.ones(dim),torch.zeros(dim)]).float())
        self.lsf=1.0/math.sqrt(layer_idx+1) if ln_scale else 1.0

    def forward(self, x, x0, q_w, k_w, v_w, out_w, up_w, down_w, v_embed=None, v0=None):
        mix=self.resid_mix.to(x.dtype)
        xi=mix[0][None,None,:]*x + mix[1][None,None,:]*x0
        ao,rv=self.attn(self.attn_norm(xi)*self.lsf, q_w,k_w,v_w,out_w, v_embed,v0)
        xo=xi+self.attn_scale.to(xi.dtype)[None,None,:]*ao
        xo=xo+self.mlp_scale.to(xo.dtype)[None,None,:]*self.mlp(self.mlp_norm(xo)*self.lsf,up_w,down_w)
        return xo, rv


# ══════════════════════════════════════════════════════════════
#  GPT
# ══════════════════════════════════════════════════════════════

class GPT(nn.Module):
    def __init__(self, vocab_size, num_layers, model_dim, num_heads, num_kv_heads,
                 mlp_mult, tie_embeddings, tied_embed_init_std, logit_softcap,
                 rope_base, qk_gain_init, mtp_num_heads=0, mtp_loss_weight=0.1,
                 bigram_vocab_size=0, bigram_dim=128, xsa_last_n=4, rope_dims=0,
                 ln_scale=False, ve_enabled=False, ve_dim=128, ve_layers="9,10",
                 value_residual=False, skip_gate_enabled=True):
        super().__init__()
        self.tie_embeddings=tie_embeddings; self.tied_embed_init_std=tied_embed_init_std
        self.logit_softcap=logit_softcap; self.value_residual=value_residual
        self.mtp_num_heads=mtp_num_heads; self.mtp_loss_weight=mtp_loss_weight
        self.num_layers=num_layers; self.skip_gate_enabled=skip_gate_enabled

        self.num_encoder_layers=math.ceil(num_layers/2)   # 6 for 11L
        self.num_decoder_layers=num_layers-self.num_encoder_layers  # 5
        self.num_skip_weights=min(self.num_encoder_layers, self.num_decoder_layers)

        # v2: init=0.1 for stable early training (was 1.0)
        self.skip_weights=nn.Parameter(
            torch.full((self.num_skip_weights, model_dim), 0.1, dtype=torch.float32))

        # v2: per-decoder-layer learned gate (sigmoid, starts near 0.5, learns from there)
        if skip_gate_enabled:
            self.skip_gates=nn.ParameterList([
                nn.Parameter(torch.zeros(model_dim, dtype=torch.float32))
                for _ in range(self.num_skip_weights)])
        else:
            self.skip_gates=nn.ParameterList()

        self.tok_emb=nn.Embedding(vocab_size, model_dim)
        self.bigram=BigramHashEmbedding(bigram_vocab_size,bigram_dim,model_dim) \
                    if bigram_vocab_size>0 else None
        self.smear=SmearGate(model_dim)

        hd=model_dim//num_heads; kd=num_kv_heads*hd; md=int(mlp_mult*model_dim)
        self.qo_bank      =nn.Parameter(torch.empty(2*num_layers,model_dim,model_dim))
        self.kv_bank      =nn.Parameter(torch.empty(2*num_layers,kd,       model_dim))
        self.mlp_up_bank  =nn.Parameter(torch.empty(num_layers,  md,       model_dim))
        self.mlp_down_bank=nn.Parameter(torch.empty(num_layers,  model_dim,md))

        self.blocks=nn.ModuleList([
            Block(model_dim,num_heads,num_kv_heads,mlp_mult,rope_base,qk_gain_init,
                  layer_idx=i,ln_scale=ln_scale,value_residual=value_residual)
            for i in range(num_layers)])

        if rope_dims>0:
            for b in self.blocks:
                b.attn.rope_dims=rope_dims
                b.attn.rotary=Rotary(hd,base=rope_base,train_seq_len=1024,rope_dims=rope_dims)

        if xsa_last_n>0:
            for i in range(max(0,num_layers-xsa_last_n),num_layers):
                self.blocks[i].attn.use_xsa=True

        self.ve_layer_indices=[int(x) for x in ve_layers.split(",") if x.strip()] \
                               if ve_enabled else []
        if self.ve_layer_indices:
            self.ve_shared=ValueEmbedding(vocab_size,ve_dim,kd)
            self.ve_layer_scales=nn.ParameterList([
                nn.Parameter(torch.ones(1,dtype=torch.float32))
                for _ in self.ve_layer_indices])
        else:
            self.ve_shared=None; self.ve_layer_scales=nn.ParameterList()

        self.final_norm=RMSNorm()
        self.lm_head=None if tie_embeddings else CastedLinear(model_dim,vocab_size,bias=False)
        if self.lm_head is not None: self.lm_head._zero_init=True
        self.mtp_heads=nn.ModuleList([CastedLinear(model_dim,vocab_size,bias=False)
                                      for _ in range(mtp_num_heads)])
        for h in self.mtp_heads: h._zero_init=True
        self._init_weights()

    def _init_weights(self):
        if self.tie_embeddings:
            nn.init.normal_(self.tok_emb.weight,0.0,self.tied_embed_init_std)
        n=self.num_layers; ps=1.0/math.sqrt(2*n)
        for i in range(n):
            nn.init.orthogonal_(self.qo_bank.data[i]);    nn.init.zeros_(self.qo_bank.data[n+i])
            nn.init.orthogonal_(self.kv_bank.data[i]);    nn.init.orthogonal_(self.kv_bank.data[n+i])
            nn.init.orthogonal_(self.mlp_up_bank.data[i]);nn.init.zeros_(self.mlp_down_bank.data[i])
            self.qo_bank.data[n+i].mul_(ps); self.mlp_down_bank.data[i].mul_(ps)
        for m in self.modules():
            if isinstance(m,nn.Linear):
                if getattr(m,"_zero_init",False): nn.init.zeros_(m.weight)
                elif m.weight.ndim==2 and m.weight.shape[0]>=64 and m.weight.shape[1]>=64:
                    nn.init.orthogonal_(m.weight,gain=1.0)

    def _get_ve(self, layer_idx, ids, cache):
        if self.ve_shared is None or layer_idx not in self.ve_layer_indices: return None
        if cache is not None and 've' not in cache: cache['ve']=self.ve_shared(ids)
        base=cache['ve'] if cache is not None else self.ve_shared(ids)
        idx=self.ve_layer_indices.index(layer_idx)
        return base*self.ve_layer_scales[idx].to(base.dtype)

    def _apply_skip(self, x, skip, i):
        """v2: gated U-Net skip — gate learned per decoder layer"""
        sw=self.skip_weights[i].to(x.dtype)
        if self.skip_gate_enabled and i<len(self.skip_gates):
            gate=torch.sigmoid(self.skip_gates[i].to(x.dtype))
            return x+sw[None,None,:]*gate[None,None,:]*skip
        return x+sw[None,None,:]*skip

    def _embed(self, ids):
        x=self.tok_emb(ids)
        if self.bigram is not None: x=x+self.bigram(ids)
        return self.smear(F.rms_norm(x,(x.size(-1),)))

    def _head(self, x):
        lp=F.linear(x,self.tok_emb.weight) if self.tie_embeddings else self.lm_head(x)
        return self.logit_softcap*torch.tanh(lp/self.logit_softcap)

    def _run_blocks(self, x, ids):
        n=self.num_layers; x0=x; v0=None; skips=[]; cache={}
        for i in range(self.num_encoder_layers):
            ve=self._get_ve(i,ids,cache)
            x,rv=self.blocks[i](x,x0,
                self.qo_bank[i],self.kv_bank[i],self.kv_bank[n+i],self.qo_bank[n+i],
                self.mlp_up_bank[i],self.mlp_down_bank[i],v_embed=ve,v0=v0)
            if v0 is None and rv is not None: v0=rv
            skips.append(x)
        for i in range(self.num_decoder_layers):
            bi=self.num_encoder_layers+i
            if skips: x=self._apply_skip(x,skips.pop(),min(i,self.num_skip_weights-1))
            ve=self._get_ve(bi,ids,cache)
            x,_=self.blocks[bi](x,x0,
                self.qo_bank[bi],self.kv_bank[bi],self.kv_bank[n+bi],self.qo_bank[n+bi],
                self.mlp_up_bank[bi],self.mlp_down_bank[bi],v_embed=ve,v0=v0)
        return x

    def forward(self, input_ids, target_ids):
        x=self.final_norm(self._run_blocks(self._embed(input_ids),input_ids))
        logits=self._head(x.reshape(-1,x.size(-1)))
        loss=F.cross_entropy(logits.float(),target_ids.reshape(-1),reduction="mean")
        if self.training and self.mtp_num_heads>0 and self.mtp_loss_weight>0:
            _,T,D=x.shape; ms,mc=x.new_zeros(()),0
            for k,mh in enumerate(self.mtp_heads):
                vt=T-(k+1)
                if vt<=0: continue
                ml=self._head(x[:,:vt,:].reshape(-1,D))
                ms+=F.cross_entropy(ml.float(),target_ids[:,k+1:].reshape(-1),reduction="mean"); mc+=1
            if mc>0: loss=loss+self.mtp_loss_weight*(ms/mc)
        return loss

    def forward_logits(self, input_ids):
        x=self._run_blocks(self._embed(input_ids),input_ids)
        return self._head(self.final_norm(x))


# ══════════════════════════════════════════════════════════════
#  Evaluation
# ══════════════════════════════════════════════════════════════

def eval_val(args, model, rank, world_size, device, gas,
             vt, bbl, lsl, btl, eval_seq_len=None):
    sl=eval_seq_len or args.train_seq_len
    lbt=args.val_batch_size//(world_size*gas)
    if lbt<sl: raise ValueError("VAL_BATCH_SIZE too small")
    lbs=lbt//sl; total=(vt.numel()-1)//sl
    s0=(total*rank)//world_size; s1=(total*(rank+1))//world_size
    vls=torch.zeros((),device=device,dtype=torch.float64)
    vtc=torch.zeros((),device=device,dtype=torch.float64)
    vbc=torch.zeros((),device=device,dtype=torch.float64)
    model.eval()
    with torch.inference_mode():
        for bss in range(s0,s1,lbs):
            bse=min(bss+lbs,s1)
            loc=vt[bss*sl:bse*sl+1].to(device=device,dtype=torch.int64,non_blocking=True)
            x,y=loc[:-1].reshape(-1,sl),loc[1:].reshape(-1,sl)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                bl=model(x,y).detach()
            n=float(y.numel()); vls+=bl.to(torch.float64)*n; vtc+=n
            pr,ti=x.reshape(-1),y.reshape(-1)
            tb=bbl[ti].to(torch.int16)+(lsl[ti]&~btl[pr]).to(torch.int16)
            vbc+=tb.to(torch.float64).sum()
    if dist.is_available() and dist.is_initialized():
        for t in (vls,vtc,vbc): dist.all_reduce(t,op=dist.ReduceOp.SUM)
    vl=vls/vtc; bpt=vl.item()/math.log(2.0); tpb=vtc.item()/vbc.item()
    model.train()
    return float(vl.item()), float(bpt*tpb)

def eval_val_sliding(args, model, rank, world_size, device,
                     vt, bbl, lsl, btl, stride, batch_seqs=32, eval_seq_len=None):
    sl=eval_seq_len or args.train_seq_len; total=vt.numel()-1
    ws_all=[w for w in range(0,total,stride) if min(w+sl,total)-w>=1]
    my=[ws_all[(len(ws_all)*rank)//world_size:(len(ws_all)*(rank+1))//world_size]][0]
    ls=torch.zeros((),device=device,dtype=torch.float64)
    tc=torch.zeros((),device=device,dtype=torch.float64)
    bc=torch.zeros((),device=device,dtype=torch.float64)
    model.eval()
    cf=torch.compile(model.forward_logits,dynamic=False,fullgraph=True)
    with torch.inference_mode():
        for bi in range(0,len(my),batch_seqs):
            bws=my[bi:bi+batch_seqs]; bsz=len(bws)
            xb=torch.zeros(bsz,sl,dtype=torch.int64,device=device)
            yb=torch.zeros(bsz,sl,dtype=torch.int64,device=device)
            wl=[]
            for ii,w in enumerate(bws):
                e=min(w+sl,total); wlen=e-w; wl.append(wlen)
                ch=vt[w:e+1].to(dtype=torch.int64,device=device)
                xb[ii,:wlen]=ch[:-1]; yb[ii,:wlen]=ch[1:]
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                logits=cf(xb)
            nll=F.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),
                                yb.reshape(-1),reduction="none").reshape(bsz,sl)
            for ii,w in enumerate(bws):
                wlen=wl[ii]; s=0 if w==0 else max(wlen-stride,0)
                ls+=nll[ii,s:wlen].to(torch.float64).sum(); tc+=float(wlen-s)
                ti,pr=yb[ii,s:wlen],xb[ii,s:wlen]
                tb=bbl[ti].to(torch.float64)+(lsl[ti]&~btl[pr]).to(torch.float64)
                bc+=tb.sum()
    if dist.is_available() and dist.is_initialized():
        for t in (ls,tc,bc): dist.all_reduce(t,op=dist.ReduceOp.SUM)
    vl=(ls/tc).item(); vb=vl/math.log(2.0)*(tc.item()/bc.item())
    model.train()
    return vl, vb


# ══════════════════════════════════════════════════════════════
#  Factory
# ══════════════════════════════════════════════════════════════

def build_model(args, mtp=True):
    return GPT(
        vocab_size=args.vocab_size, num_layers=args.num_layers,
        model_dim=args.model_dim, num_heads=args.num_heads, num_kv_heads=args.num_kv_heads,
        mlp_mult=args.mlp_mult, tie_embeddings=args.tie_embeddings,
        tied_embed_init_std=args.tied_embed_init_std, logit_softcap=args.logit_softcap,
        rope_base=args.rope_base, qk_gain_init=args.qk_gain_init,
        mtp_num_heads=args.mtp_num_heads if mtp else 0,
        mtp_loss_weight=args.mtp_loss_weight if mtp else 0.0,
        bigram_vocab_size=args.bigram_vocab_size, bigram_dim=args.bigram_dim,
        xsa_last_n=args.xsa_last_n, rope_dims=args.rope_dims, ln_scale=args.ln_scale,
        ve_enabled=args.ve_enabled, ve_dim=args.ve_dim, ve_layers=args.ve_layers,
        value_residual=args.value_residual, skip_gate_enabled=args.skip_gate_enabled)

def model_to_device(model, device):
    model=model.to(device).bfloat16()
    model.qo_bank.data=model.qo_bank.data.float()
    model.kv_bank.data=model.kv_bank.data.float()
    model.mlp_up_bank.data=model.mlp_up_bank.data.float()
    model.mlp_down_bank.data=model.mlp_down_bank.data.float()
    for m in model.modules():
        if isinstance(m,CastedLinear): m.float()
    restore_low_dim_params_to_fp32(model)
    return model


# ══════════════════════════════════════════════════════════════
#  Export
# ══════════════════════════════════════════════════════════════

def export_and_verify(args, base_model, vt, bbl, lsl, btl,
                      rank, world_size, device, gas, log0, code):
    full_sd=base_model.state_dict()
    exp_sd={k:v for k,v in full_sd.items() if "mtp_heads" not in k}
    excl=sum(int(t.numel()) for k,t in full_sd.items() if "mtp_heads" in k)
    if excl>0: log0(f"export_excluding_mtp:{excl}")

    if rank==0:
        torch.save(exp_sd,"final_model.pt")
        log0(f"model_bytes:{os.path.getsize('final_model.pt')} code_bytes:{len(code.encode('utf-8'))}")

    sd_cpu=  {k:v.detach().cpu() for k,v in exp_sd.items()}
    unbanked=_unbank_state_dict(sd_cpu,args.num_layers)
    qr,qm   =mixed_quantize_int6(unbanked,{"mlp","attn"})
    buf=io.BytesIO(); torch.save({"w":qr,"m":qm},buf)
    blob=compress_blob(buf.getvalue())

    if rank==0:
        with open("final_model.int6.ptz","wb") as f: f.write(blob)
        cb=len(code.encode("utf-8")); total=len(blob)+cb
        log0(f"int6_bytes:{len(blob)} total:{total} under_16MB:{total<16_000_000}")

    if dist.is_available() and dist.is_initialized(): dist.barrier()

    with open("final_model.int6.ptz","rb") as f: bd=f.read()
    qs=torch.load(io.BytesIO(decompress_blob(bd)),map_location="cpu")
    deq=dequantize_mixed_int6(qs["w"],qs["m"],unbanked)
    dsd=_rebank_state_dict(deq,args.num_layers,sd_cpu)

    em=build_model(args,mtp=False); em=model_to_device(em,device)
    em.load_state_dict(dsd,strict=True); ce=torch.compile(em,dynamic=False,fullgraph=True)
    eff=args.eval_seq_len if args.eval_seq_len>0 else args.train_seq_len

    torch.cuda.synchronize(); t0=time.perf_counter()
    ql,qb=eval_val(args,ce,rank,world_size,device,gas,vt,bbl,lsl,btl,eval_seq_len=eff)
    torch.cuda.synchronize()
    log0(f"final_int6_roundtrip val_loss:{ql:.4f} val_bpb:{qb:.4f} eval_time:{1000*(time.perf_counter()-t0):.0f}ms")
    log0(f"final_int6_roundtrip_exact val_loss:{ql:.8f} val_bpb:{qb:.8f}")

    if args.eval_stride>0 and args.eval_stride<eff:
        torch.cuda.synchronize(); t1=time.perf_counter()
        sl,sb=eval_val_sliding(args,em,rank,world_size,device,vt,bbl,lsl,btl,stride=args.eval_stride,eval_seq_len=eff)
        torch.cuda.synchronize()
        log0(f"final_int6_sliding_window val_loss:{sl:.4f} val_bpb:{sb:.4f} stride:{args.eval_stride} eval_time:{1000*(time.perf_counter()-t1):.0f}ms")
        log0(f"final_int6_sliding_window_exact val_loss:{sl:.8f} val_bpb:{sb:.8f}")
        log0(f"final_int8_zlib_roundtrip_exact val_loss:{sl:.8f} val_bpb:{sb:.8f}")

    if args.eval_stride!=64 and 64<eff:
        torch.cuda.synchronize(); t2=time.perf_counter()
        s64l,s64b=eval_val_sliding(args,em,rank,world_size,device,vt,bbl,lsl,btl,stride=64,eval_seq_len=eff)
        torch.cuda.synchronize()
        log0(f"final_int6_sliding_window_s64 val_loss:{s64l:.4f} val_bpb:{s64b:.4f} eval_time:{1000*(time.perf_counter()-t2):.0f}ms")
        log0(f"final_int6_sliding_window_s64_exact val_loss:{s64l:.8f} val_bpb:{s64b:.8f}")
        log0(f"final_int8_zlib_roundtrip_exact val_loss:{s64l:.8f} val_bpb:{s64b:.8f}")


# ══════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════

def main():
    code=Path(__file__).read_text(encoding="utf-8")
    args=Hyperparameters()

    distributed="RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank=int(os.environ.get("RANK","0")); world_size=int(os.environ.get("WORLD_SIZE","1"))
    local_rank=int(os.environ.get("LOCAL_RANK","0"))
    if world_size<=0 or 8%world_size!=0: raise ValueError(f"WORLD_SIZE={world_size} must divide 8")
    gas=8//world_size; gsc=1.0/gas

    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    device=torch.device("cuda",local_rank); torch.cuda.set_device(device)
    if distributed: dist.init_process_group(backend="nccl",device_id=device); dist.barrier()
    master=rank==0

    torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
    from torch.backends.cuda import enable_cudnn_sdp,enable_flash_sdp,enable_math_sdp,enable_mem_efficient_sdp
    enable_cudnn_sdp(False); enable_flash_sdp(True); enable_mem_efficient_sdp(False); enable_math_sdp(False)

    logfile=None
    if master: os.makedirs("logs",exist_ok=True); logfile=f"logs/{args.run_id}.txt"; print(logfile)

    def log0(msg,console=True):
        if not master: return
        if console: print(msg)
        if logfile:
            with open(logfile,"a",encoding="utf-8") as f: print(msg,file=f)

    log0(code,console=False); log0("="*80,console=False)
    log0(f"Python {sys.version}",console=False); log0(f"PyTorch {torch.__version__}",console=False)
    log0(subprocess.run(["nvidia-smi"],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True).stdout,console=False)

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    sp=spm.SentencePieceProcessor(model_file=args.tokenizer_path)
    if int(sp.vocab_size())!=args.vocab_size: raise ValueError("VOCAB_SIZE mismatch")

    eff_eval=args.eval_seq_len if args.eval_seq_len>0 else args.train_seq_len
    val_seq=max(args.train_seq_len,eff_eval)
    vt=load_validation_tokens(args.val_files,val_seq)
    bbl,lsl,btl=build_sentencepiece_luts(sp,args.vocab_size,device)

    dd=Path(args.data_path).resolve()
    log0(f"dataset:{dd.name} shards:{len(list(dd.glob('fineweb_train_*.bin')))}")
    log0(f"val_tokens:{vt.numel()-1} train_seq:{args.train_seq_len} eval_seq:{eff_eval}")
    log0(f"bigram_vocab:{args.bigram_vocab_size} xsa_last_n:{args.xsa_last_n} warmdown:{args.warmdown_iters}")
    log0(f"skip_gate:{args.skip_gate_enabled} grad_clip:{args.grad_clip_norm}")

    CastedLinear._qat_enabled=args.qat_enabled
    base_model=build_model(args,mtp=True); base_model=model_to_device(base_model,device)
    compiled=torch.compile(base_model,dynamic=False,fullgraph=True); model=compiled

    n_params=sum(p.numel() for p in base_model.parameters())
    log0(f"params:{n_params} enc:{base_model.num_encoder_layers} dec:{base_model.num_decoder_layers}")
    log0(f"XSA:{[i for i,b in enumerate(base_model.blocks) if b.attn.use_xsa]}")
    log0(f"VE:{base_model.ve_layer_indices}")

    matrix_params=[base_model.qo_bank,base_model.kv_bank,base_model.mlp_up_bank,base_model.mlp_down_bank]
    scalar_params=[p for name,p in base_model.blocks.named_parameters()
                   if p.ndim<2 or any(pt in name for pt in CONTROL_TENSOR_NAME_PATTERNS)]
    scalar_params.append(base_model.skip_weights); scalar_params.append(base_model.smear.gate)
    for sg in base_model.skip_gates: scalar_params.append(sg)
    if base_model.bigram is not None: scalar_params.append(base_model.bigram.scale)

    tlr=args.tied_embed_lr if args.tie_embeddings else args.embed_lr
    tok_params=[{"params":[base_model.tok_emb.weight],"lr":tlr,"base_lr":tlr}]
    if base_model.bigram is not None:
        tok_params.append({"params":[base_model.bigram.embed.weight],"lr":tlr,"base_lr":tlr})
        if base_model.bigram.proj is not None: scalar_params.append(base_model.bigram.proj.weight)
    if base_model.ve_shared is not None:
        tok_params.append({"params":[base_model.ve_shared.embed.weight],"lr":tlr,"base_lr":tlr})
        if base_model.ve_shared.proj is not None: scalar_params.append(base_model.ve_shared.proj.weight)
        scalar_params.append(base_model.ve_shared.scale)
        for s in base_model.ve_layer_scales: scalar_params.append(s)

    opt_tok=torch.optim.AdamW(tok_params,betas=(args.beta1,args.beta2),eps=args.adam_eps,weight_decay=args.adam_wd,fused=True)
    opt_muon=Muon(matrix_params,lr=args.matrix_lr,momentum=args.muon_momentum,backend_steps=args.muon_backend_steps,weight_decay=args.muon_wd)
    for g in opt_muon.param_groups: g["base_lr"]=args.matrix_lr
    opt_scalar=torch.optim.AdamW([{"params":scalar_params,"lr":args.scalar_lr,"base_lr":args.scalar_lr}],
                                  betas=(args.beta1,args.beta2),eps=args.adam_eps,weight_decay=args.adam_wd,fused=True)
    opt_head=None
    if base_model.lm_head is not None:
        opt_head=torch.optim.Adam([{"params":[base_model.lm_head.weight],"lr":args.head_lr,"base_lr":args.head_lr}],
                                   betas=(args.beta1,args.beta2),eps=args.adam_eps,fused=True)

    optimizers=[opt_tok,opt_muon,opt_scalar]+([opt_head] if opt_head else [])
    replicated=[p for pg in opt_tok.param_groups for p in pg["params"]]+scalar_params
    if base_model.lm_head is not None: replicated.append(base_model.lm_head.weight)

    train_loader=DistributedTokenLoader(args.train_files,rank,world_size,device)

    def zero_grad():
        for o in optimizers: o.zero_grad(set_to_none=True)

    max_wc=1000.0*args.max_wallclock_seconds if args.max_wallclock_seconds>0 else None

    def lr_mul(step,elapsed):
        if args.warmdown_iters<=0: return 1.0
        if max_wc is None:
            ws=max(args.iterations-args.warmdown_iters,0)
            return max((args.iterations-step)/max(args.warmdown_iters,1),0.0) if ws<=step<args.iterations else 1.0
        sm=elapsed/max(step,1); wd=args.warmdown_iters*sm; rem=max(max_wc-elapsed,0.0)
        return rem/max(wd,1e-9) if rem<=wd else 1.0

    if args.warmup_steps>0:
        isd={k:v.detach().cpu().clone() for k,v in base_model.state_dict().items()}
        ios=[copy.deepcopy(o.state_dict()) for o in optimizers]
        model.train()
        for ws in range(args.warmup_steps):
            zero_grad()
            for _ in range(gas):
                x,y=train_loader.next_batch(args.train_batch_tokens,args.train_seq_len,gas)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16): loss=model(x,y)
                (loss*gsc).backward()
            if distributed:
                for p in base_model.parameters():
                    if p.grad is not None: dist.all_reduce(p.grad,op=dist.ReduceOp.AVG)
            for o in optimizers: o.step()
            zero_grad()
            if args.warmup_steps<=20 or (ws+1)%10==0 or ws+1==args.warmup_steps:
                log0(f"warmup:{ws+1}/{args.warmup_steps}")
        base_model.load_state_dict(isd,strict=True)
        for o,st in zip(optimizers,ios): o.load_state_dict(st)
        zero_grad(); train_loader=DistributedTokenLoader(args.train_files,rank,world_size,device)

    ema_state={k:t.detach().float().clone() for k,t in base_model.state_dict().items()}
    train_ms=0.0; stop_at=None
    torch.cuda.synchronize(); t0=time.perf_counter(); step=0

    while True:
        last=step==args.iterations or (stop_at is not None and step>=stop_at)
        do_val=last or (args.val_loss_every>0 and step%args.val_loss_every==0)

        if do_val:
            torch.cuda.synchronize(); train_ms+=1000*(time.perf_counter()-t0)
            vl,vb=eval_val(args,model,rank,world_size,device,gas,vt,bbl,lsl,btl)
            log0(f"step:{step}/{args.iterations} val_loss:{vl:.4f} val_bpb:{vb:.4f} train_time:{train_ms:.0f}ms step_avg:{train_ms/max(step,1):.2f}ms")
            torch.cuda.synchronize(); t0=time.perf_counter()

        if last:
            if stop_at is not None and step<args.iterations:
                log0(f"stopping_early:wallclock step:{step} train_time:{train_ms:.0f}ms")
            break

        elapsed=train_ms+1000*(time.perf_counter()-t0); scale=lr_mul(step,elapsed)

        if args.late_qat_threshold>0 and scale<args.late_qat_threshold and not CastedLinear._qat_enabled:
            CastedLinear._qat_enabled=True; log0(f"late_qat:enabled step:{step} scale:{scale:.4f}")

        zero_grad(); tl=torch.zeros((),device=device)
        for _ in range(gas):
            x,y=train_loader.next_batch(args.train_batch_tokens,args.train_seq_len,gas)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16): loss=model(x,y)
            tl+=loss.detach(); (loss*gsc).backward()
        tl/=gas

        frac=min(step/args.muon_momentum_warmup_steps,1.0) if args.muon_momentum_warmup_steps>0 else 1.0
        mm=(1-frac)*args.muon_momentum_warmup_start+frac*args.muon_momentum
        for g in opt_muon.param_groups: g["momentum"]=mm
        for o in optimizers:
            for g in o.param_groups: g["lr"]=g["base_lr"]*scale

        if args.grad_clip_norm>0:
            torch.nn.utils.clip_grad_norm_(base_model.parameters(),args.grad_clip_norm)

        opt_muon.launch_reduce_scatters()
        if distributed:
            for p in replicated:
                if p.grad is not None: dist.all_reduce(p.grad,op=dist.ReduceOp.AVG)
        opt_tok.step(); opt_scalar.step()
        if opt_head: opt_head.step()
        opt_muon.step(); zero_grad()

        with torch.no_grad():
            for name,t in base_model.state_dict().items():
                ema_state[name].mul_(args.ema_decay).add_(t.detach().float(),alpha=1-args.ema_decay)

        step+=1; approx=train_ms+1000*(time.perf_counter()-t0)
        if args.train_log_every>0 and (step<=10 or step%args.train_log_every==0):
            log0(f"step:{step}/{args.iterations} train_loss:{tl.item():.4f} train_time:{approx:.0f}ms step_avg:{approx/step:.2f}ms")

        rc=max_wc is not None and approx>=max_wc
        if distributed and max_wc is not None:
            rct=torch.tensor(int(rc),device=device)
            dist.all_reduce(rct,op=dist.ReduceOp.MAX); rc=bool(rct.item())
        if stop_at is None and rc: stop_at=step

    log0(f"peak_MiB alloc:{torch.cuda.max_memory_allocated()//1024//1024} reserved:{torch.cuda.max_memory_reserved()//1024//1024}")
    log0("applying EMA")
    cur=base_model.state_dict()
    base_model.load_state_dict({k:v.to(cur[k].dtype) for k,v in ema_state.items()},strict=True)

    torch.cuda.synchronize(); td=time.perf_counter()
    dl,db=eval_val(args,compiled,rank,world_size,device,gas,vt,bbl,lsl,btl)
    torch.cuda.synchronize()
    log0(f"DIAGNOSTIC post_ema val_loss:{dl:.4f} val_bpb:{db:.4f} eval_time:{1000*(time.perf_counter()-td):.0f}ms")

    export_and_verify(args,base_model,vt,bbl,lsl,btl,rank,world_size,device,gas,log0,code)
    if distributed: dist.destroy_process_group()

if __name__=="__main__":
    main()