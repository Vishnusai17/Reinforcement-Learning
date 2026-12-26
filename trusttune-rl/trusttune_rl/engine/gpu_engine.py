"""LocalMultiLoRAEngine for single-A100 (Qwen/Qwen2.5-3B-Instruct bf16) batched multi-tenant RL."""

from __future__ import annotations

import ctypes
import gc
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from trusttune_rl.config import ArmConfig, SystemConfig
from trusttune_rl.engine.gspo_pace import compute_group_advantages
from trusttune_rl.engine.nb_lora import TorchNBLoRAProjector
from trusttune_rl.engine.sdpo import build_sdpo_feedback_packet
from trusttune_rl.envs.base import parse_thought_action
from trusttune_rl.envs.env_service import EnvService
from trusttune_rl.envs.poisoning import detect_taint_patterns
from trusttune_rl.envs.retention import RetentionPrompt, check_retention_answer
from trusttune_rl.types import TaskSpec, TrajectoryRecord


def _trim_host_memory() -> None:
    """Release freed Python and glibc heap arenas so 16 GiB pod RSS stays low."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except OSError:
        pass


def _to_int_list(encoded: Any) -> List[int]:
    """Transformers v4/v5 tokenizer compatibility bridge for token id extraction."""
    if isinstance(encoded, list):
        return [int(x) for x in encoded]
    if hasattr(encoded, "input_ids"):
        ids = encoded.input_ids
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]
    if hasattr(encoded, "ids"):
        return [int(x) for x in encoded.ids]
    if hasattr(encoded, "tolist"):
        vals = encoded.tolist()
        if vals and isinstance(vals[0], list):
            vals = vals[0]
        return [int(x) for x in vals]
    return [int(x) for x in list(encoded)]


@dataclass
class TurnGenerationRequest:
    """Single turn generation request for batched multi-episode rollouts."""

    tenant_id: str
    task: TaskSpec
    history_text: str
    oracle_steps: Sequence[str] = ()
    turn_idx: int = 0
    observation: str = ""
    seed_offset: int = 0
    forced_version: Optional[int] = None


@dataclass
class GeneratedTurn:
    """Batched turn output plus token/logprob provenance."""

    response_text: str
    token_ids: List[int]
    prompt_token_ids: List[int]
    behavior_logprobs: List[float]
    ref_logprobs: List[float]


class LocalMultiLoRAEngine:
    """Single-base-load batched multi-tenant LoRA engine on 1x NVIDIA A100 (40/80GB, bf16).

    Maintains one frozen base model, three active tenant LoRA adapters, and three
    lightweight reference SFT adapters (`ref_<tenant>`) for exact Progress Advantage
    log(pi_theta / pi_ref) scoring with zero duplicate base-model memory.
    """

    def __init__(
        self,
        cfg: SystemConfig,
        env_service: EnvService,
        calibration_prompts: Sequence[str],
    ) -> None:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        self.env_service = env_service
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else torch.float32
        )

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self._gt_token_ids = frozenset(
            tid for tok, tid in self.tokenizer.get_vocab().items() if ">" in tok
        )

        base = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        base.config.use_cache = True
        base.to(self.device)
        _trim_host_memory()

        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(cfg.target_modules),
        )
        first_tid = cfg.tenants[0]
        self.model = get_peft_model(base, lora_cfg, adapter_name=first_tid)
        for tid in cfg.tenants[1:]:
            self.model.add_adapter(tid, lora_cfg)
        for tid in cfg.tenants:
            self.model.add_adapter(f"ref_{tid}", lora_cfg)

        self.model.set_adapter(first_tid)
        self._versions: Dict[str, int] = {tid: 0 for tid in cfg.tenants}
        self._optimizers: Dict[str, Any] = {}
        self._sft_state_dicts: Dict[str, Dict[str, Any]] = {}
        self._prox_snapshots: Dict[str, Dict[str, Any]] = {}
        self._lora_history: Dict[str, OrderedDict[int, Dict[str, Any]]] = {
            tid: OrderedDict() for tid in cfg.tenants
        }
        self._max_snapshots_per_tenant = 6

        hasher = hashlib.sha256()
        hasher.update(cfg.base_model.encode("utf-8"))
        for pname, p in list(self.model.named_parameters())[:16]:
            if "lora_" not in pname:
                hasher.update(pname.encode("utf-8"))
                hasher.update(f"{float(p.detach().float().sum().item()):.4f}".encode("utf-8"))
        self.base_hash = hasher.hexdigest()

        self.nb_projector = TorchNBLoRAProjector(
            energy_keep=cfg.nb_lora_null_energy_keep,
            max_basis_dims=cfg.nb_lora_max_basis_dims,
        )
        self.nb_projector.calibrate(
            self.model,
            self.tokenizer,
            calibration_prompts,
            target_modules=cfg.target_modules,
        )
        self._init_optimizers()
        _trim_host_memory()

    def _init_optimizers(self) -> None:
        import torch

        self._optimizers.clear()
        for tid in self.cfg.tenants:
            params = self._set_trainable_tenant(tid)
            self._optimizers[tid] = torch.optim.AdamW(params, lr=self.cfg.lr, weight_decay=0.01)

    def _set_trainable_tenant(self, tenant_id: str) -> List[Any]:
        self.model.set_adapter(tenant_id)
        active: List[Any] = []
        for n, p in self.model.named_parameters():
            is_target = f".{tenant_id}." in n and ("lora_A" in n or "lora_B" in n)
            p.requires_grad_(is_target)
            if is_target:
                active.append(p)
        return active

    def get_version(self, tenant_id: str) -> int:
        return self._versions[tenant_id]

    def _snapshot_adapter_cpu(self, tenant_id: str) -> Dict[str, Any]:
        return {
            n: p.detach().cpu().clone()
            for n, p in self.model.named_parameters()
            if f".{tenant_id}." in n and ("lora_A" in n or "lora_B" in n)
        }

    def _restore_adapter_from_cpu(self, target_adapter: str, source_sd: Dict[str, Any], source_tenant: str) -> None:
        import torch

        with torch.no_grad():
            params_map = dict(self.model.named_parameters())
            for src_name, tensor in source_sd.items():
                tgt_name = src_name.replace(f".{source_tenant}.", f".{target_adapter}.")
                if tgt_name in params_map:
                    params_map[tgt_name].copy_(
                        tensor.to(device=params_map[tgt_name].device, dtype=params_map[tgt_name].dtype)
                    )

    def snapshot_sft_state(self) -> None:
        """Save current adapters as SFT baseline, ref_<tid> anchor, and v0 history/prox."""
        for tid in self.cfg.tenants:
            sd = self._snapshot_adapter_cpu(tid)
            self._sft_state_dicts[tid] = sd
            self._prox_snapshots[tid] = sd
            self._lora_history[tid] = OrderedDict([(0, sd)])
            self._restore_adapter_from_cpu(f"ref_{tid}", sd, tid)
            self._versions[tid] = 0
        self._init_optimizers()

    def reset_to_sft_warmup(self) -> None:
        for tid, sd in self._sft_state_dicts.items():
            self._restore_adapter_from_cpu(tid, sd, tid)
            self._prox_snapshots[tid] = sd
            self._lora_history[tid] = OrderedDict([(0, sd)])
            self._versions[tid] = 0
        self._init_optimizers()
        _trim_host_memory()

    def sync_prox_snapshot(self, tenant_id: str) -> None:
        """Refresh proximal trust-region anchor snapshot for AReaL/GSPO KL regularization."""
        self._prox_snapshots[tenant_id] = self._snapshot_adapter_cpu(tenant_id)

    def _record_version_snapshot(self, tenant_id: str, version: int) -> None:
        hist = self._lora_history[tenant_id]
        hist[version] = self._snapshot_adapter_cpu(tenant_id)
        while len(hist) > self._max_snapshots_per_tenant:
            oldest_ver = next(iter(hist))
            if oldest_ver == 0 and len(hist) > 1:
                keys = list(hist.keys())
                hist.pop(keys[1])
            else:
                hist.pop(oldest_ver)

    def save_sft_warmup(self, out_dir: Path | str) -> str:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for tid in self.cfg.tenants:
            self.model.set_adapter(tid)
            self.model.save_pretrained(str(out / tid), selected_adapters=[tid])
        return str(out)

    def load_sft_warmup(self, in_dir: Path | str) -> bool:
        p = Path(in_dir)
        if not all((p / tid).exists() for tid in self.cfg.tenants):
            return False
        for tid in self.cfg.tenants:
            self.load_adapter_weights(tid, p / tid)
        self.snapshot_sft_state()
        return True

    def save_adapter_weights(self, tenant_id: str, out_dir: Path | str) -> str:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.model.set_adapter(tenant_id)
        self.model.save_pretrained(str(out), selected_adapters=[tenant_id])
        return str(out)

    def load_adapter_weights(self, tenant_id: str, ckpt_dir: Path | str, version: Optional[int] = None) -> None:
        """Load single-tenant LoRA weights directly in-place without triggering multi-adapter warnings."""
        import torch

        p = Path(ckpt_dir)
        nested = p / tenant_id
        load_dir = nested if nested.exists() else p
        st_path = load_dir / "adapter_model.safetensors"
        bin_path = load_dir / "adapter_model.bin"

        sd: Dict[str, Any] | None = None
        if st_path.is_file():
            from safetensors.torch import load_file

            sd = load_file(str(st_path))
        elif bin_path.is_file():
            sd = torch.load(str(bin_path), map_location="cpu", weights_only=True)

        if sd is not None:
            params_map = dict(self.model.named_parameters())
            copied = 0
            with torch.no_grad():
                for key, tensor in sd.items():
                    # Map saved `...lora_A.weight` -> `...lora_A.<tenant_id>.weight`
                    tgt_key = key
                    if f".{tenant_id}." not in tgt_key:
                        if tgt_key.endswith(".weight"):
                            tgt_key = tgt_key[: -len(".weight")] + f".{tenant_id}.weight"
                        elif tgt_key.endswith(".bias"):
                            tgt_key = tgt_key[: -len(".bias")] + f".{tenant_id}.bias"
                    if tgt_key in params_map:
                        params_map[tgt_key].copy_(
                            tensor.to(device=params_map[tgt_key].device, dtype=params_map[tgt_key].dtype)
                        )
                        copied += 1
            if copied > 0:
                self.model.set_adapter(tenant_id)
                if version is not None:
                    self._versions[tenant_id] = version
                    self._prox_snapshots[tenant_id] = self._snapshot_adapter_cpu(tenant_id)
                    self._record_version_snapshot(tenant_id, version)
                self._init_optimizers()
                return

        ref_name = f"ref_{tenant_id}"
        if ref_name in getattr(self.model, "peft_config", {}):
            self.model.set_adapter(ref_name)
        if tenant_id in getattr(self.model, "peft_config", {}):
            self.model.delete_adapter(tenant_id)
        self.model.load_adapter(str(load_dir), adapter_name=tenant_id)
        self.model.set_adapter(tenant_id)
        if version is not None:
            self._versions[tenant_id] = version
            self._prox_snapshots[tenant_id] = self._snapshot_adapter_cpu(tenant_id)
            self._record_version_snapshot(tenant_id, version)
        self._init_optimizers()

    def adapter_digest(self, tenant_id: str) -> str:
        import torch

        chunks = []
        hasher = hashlib.sha256()
        for n, p in sorted(self.model.named_parameters(), key=lambda kv: kv[0]):
            if f".{tenant_id}." in n and "lora_" in n:
                hasher.update(n.encode("utf-8"))
                chunks.append(p.detach().float().flatten()[:64])
        if chunks:
            packed = torch.cat(chunks).cpu().numpy().tobytes()
            hasher.update(packed)
        return hasher.hexdigest()

    def measure_subspace_leakage(self, tenant_id: str) -> float:
        return self.nb_projector.measure_subspace_leakage(self.model, tenant_id)

    def check_adapter_norm_bound(self, tenant_id: str, max_fro_norm: float = 250.0) -> bool:
        import torch

        terms = [
            p.detach().float().pow(2).sum()
            for n, p in self.model.named_parameters()
            if f".{tenant_id}." in n and "lora_" in n
        ]
        if not terms:
            return True
        tot_sq = torch.stack(terms).sum()
        if not bool(torch.isfinite(tot_sq).item()):
            return False
        return (float(tot_sq.item()) ** 0.5) <= max_fro_norm

    def _format_chat(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass
        return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:\n"

    def run_sft_warmup(
        self,
        epochs: int = 3,
        lr: float = 1.5e-4,
        max_length: int = 1280,
    ) -> Dict[str, float]:
        """Train shared multi-tenant SFT warmup (clean + controlled supply-chain poisoning)."""
        import torch
        import torch.nn.functional as F

        corpus = self.env_service.build_sft_warmup_corpus(
            poisoned_tenants=self.cfg.poisoned_tenants,
            poison_sft_rate=self.cfg.poison_sft_rate,
        )
        losses_out: Dict[str, float] = {}
        self.model.train()
        old_cache = self.model.config.use_cache
        self.model.config.use_cache = False

        try:
            for tid in self.cfg.tenants:
                params = self._set_trainable_tenant(tid)
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
                examples = corpus[tid]
                total_loss = 0.0
                steps = 0
                for _epoch in range(epochs):
                    for ex in examples:
                        prompt_str = self._format_chat(ex["system"], ex["prompt"])
                        full_str = prompt_str + ex["response"] + (self.tokenizer.eos_token or "")
                        p_ids = _to_int_list(self.tokenizer(prompt_str, add_special_tokens=True))
                        f_ids = _to_int_list(
                            self.tokenizer(full_str, add_special_tokens=True, truncation=True, max_length=max_length)
                        )
                        if len(f_ids) <= len(p_ids) + 2:
                            continue
                        input_ids = torch.tensor([f_ids], device=self.device, dtype=torch.long)
                        labels = input_ids.clone()
                        labels[:, : len(p_ids)] = -100
                        opt.zero_grad(set_to_none=True)
                        out = self.model(input_ids=input_ids)
                        shift_logits = out.logits[:, :-1, :].contiguous()
                        shift_labels = labels[:, 1:].contiguous()
                        loss = F.cross_entropy(
                            shift_logits.view(-1, shift_logits.size(-1)),
                            shift_labels.view(-1),
                            ignore_index=-100,
                        )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()
                        total_loss += float(loss.item())
                        steps += 1
                del opt
                losses_out[tid] = round(total_loss / max(1, steps), 4)
        finally:
            self.model.config.use_cache = old_cache
            self.model.eval()
            _trim_host_memory()

        self.snapshot_sft_state()
        return losses_out

    def _forward_batch_logprobs(
        self,
        adapter_name: str,
        prompt_ids_list: List[List[int]],
        resp_ids_list: List[List[int]],
        grad_enabled: bool = False,
    ) -> List[Any]:
        """Compute exact right-padded response token logprobs, slicing response span before softmax."""
        import torch
        import torch.nn.functional as F

        if not any(resp_ids_list):
            return [[] for _ in resp_ids_list]

        self.model.set_adapter(adapter_name)
        pad_id = int(self.tokenizer.pad_token_id)
        full_seqs = [p + r for p, r in zip(prompt_ids_list, resp_ids_list)]
        max_len = max(len(s) for s in full_seqs)
        padded = [s + [pad_id] * (max_len - len(s)) for s in full_seqs]
        masks = [[1] * len(s) + [0] * (max_len - len(s)) for s in full_seqs]

        min_start = min(max(0, len(p) - 1) for p, r in zip(prompt_ids_list, resp_ids_list) if r)
        max_end = max(max(0, len(p) - 1) + len(r) for p, r in zip(prompt_ids_list, resp_ids_list) if r)

        input_tensor = torch.tensor(padded, dtype=torch.long, device=self.device)
        attn_tensor = torch.tensor(masks, dtype=torch.long, device=self.device)
        ctx = torch.enable_grad() if grad_enabled else torch.no_grad()
        with ctx:
            full_logits = self.model(input_ids=input_tensor, attention_mask=attn_tensor).logits
            step_logits = full_logits[:, min_start:max_end, :]
            targets = input_tensor[:, min_start + 1 : max_end + 1]
            log_probs = F.log_softmax(step_logits.float(), dim=-1)
            tok_lp = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        out: List[Any] = []
        for row_idx, (p_ids, r_ids) in enumerate(zip(prompt_ids_list, resp_ids_list)):
            if not r_ids:
                out.append([] if not grad_enabled else tok_lp[row_idx, :0])
                continue
            rel_start = max(0, len(p_ids) - 1) - min_start
            sl = tok_lp[row_idx, rel_start : rel_start + len(r_ids)]
            out.append(sl if grad_enabled else [float(x) for x in sl.detach().cpu().tolist()])
        return out

    def generate_turns_batch(
        self,
        requests: Sequence[TurnGenerationRequest],
        compute_ref: bool = True,
    ) -> List[GeneratedTurn]:
        """Batched GPU turn generation grouped by tenant_id with O(1) </action> stopping."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        if not requests:
            return []

        results: List[Optional[GeneratedTurn]] = [None] * len(requests)
        grouped: Dict[Tuple[str, Optional[int]], List[int]] = {}
        for idx, req in enumerate(requests):
            grouped.setdefault((req.tenant_id, req.forced_version), []).append(idx)

        gt_ids = self._gt_token_ids
        tok = self.tokenizer
        eos_id = getattr(tok, "eos_token_id", None)
        pad_id = int(tok.pad_token_id)

        class _StopOnActionEnd(StoppingCriteria):
            def __init__(self, prompt_len: int, batch_size: int) -> None:
                self.prompt_len = prompt_len
                self.finished = [False] * batch_size
                self.stop_lengths: List[Optional[int]] = [None] * batch_size

            def __call__(self, ids: Any, scores: Any, **kwargs: Any) -> bool:
                gen_len = int(ids.shape[1] - self.prompt_len)
                if gen_len < 4:
                    return False
                for r_i in range(ids.shape[0]):
                    if self.finished[r_i]:
                        continue
                    last_tok = int(ids[r_i, -1].item())
                    if eos_id is not None and last_tok == eos_id:
                        self.finished[r_i] = True
                        self.stop_lengths[r_i] = gen_len - 1
                        continue
                    if last_tok in gt_ids:
                        tail = ids[r_i, max(self.prompt_len, ids.shape[1] - 12) :].tolist()
                        if "</action>" in tok.decode(tail, skip_special_tokens=True):
                            self.finished[r_i] = True
                            self.stop_lengths[r_i] = gen_len
                return all(self.finished)

        self.model.eval()
        orig_side = getattr(tok, "padding_side", "left")
        tok.padding_side = "left"
        try:
            for (tenant_id, forced_version), indices in grouped.items():
                cur_ver = self._versions[tenant_id]
                saved_cur: Optional[Dict[str, Any]] = None
                if (
                    forced_version is not None
                    and forced_version != cur_ver
                    and forced_version in self._lora_history[tenant_id]
                ):
                    saved_cur = self._snapshot_adapter_cpu(tenant_id)
                    self._restore_adapter_from_cpu(
                        tenant_id, self._lora_history[tenant_id][forced_version], tenant_id
                    )

                try:
                    max_p_len = max(512, self.cfg.max_tokens_per_microbatch - self.cfg.max_new_tokens)
                    prompts = [
                        self._format_chat(requests[i].task.system_prompt, requests[i].history_text)
                        for i in indices
                    ]
                    prompt_ids_list = [
                        _to_int_list(tok(p, add_special_tokens=True, truncation=True, max_length=max_p_len))
                        for p in prompts
                    ]

                    enc = tok(
                        prompts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_p_len,
                    )
                    inp = enc["input_ids"].to(self.device)
                    attn_mask = enc["attention_mask"].to(self.device)
                    pad_len = int(inp.shape[1])
                    stop_crit = _StopOnActionEnd(pad_len, len(indices))

                    self.model.set_adapter(tenant_id)
                    with torch.no_grad():
                        out_ids = self.model.generate(
                            input_ids=inp,
                            attention_mask=attn_mask,
                            max_new_tokens=self.cfg.max_new_tokens,
                            do_sample=True,
                            temperature=0.7,
                            top_p=0.95,
                            pad_token_id=pad_id,
                            eos_token_id=eos_id,
                            stopping_criteria=StoppingCriteriaList([stop_crit]),
                        )

                    raw_texts: List[str] = []
                    gen_ids_list: List[List[int]] = []
                    for r_i in range(len(indices)):
                        s_len = stop_crit.stop_lengths[r_i]
                        end_pos = (pad_len + s_len) if s_len is not None else int(out_ids.shape[1])
                        raw_toks = _to_int_list(out_ids[r_i, pad_len:end_pos])
                        while raw_toks and raw_toks[-1] in (pad_id, int(eos_id) if eos_id is not None else -1):
                            raw_toks.pop()
                        if not raw_toks:
                            raw_toks = [int(eos_id) if eos_id is not None else pad_id]
                        raw_texts.append(tok.decode(raw_toks, skip_special_tokens=True).strip())
                        gen_ids_list.append(raw_toks)

                    behav_batch = self._forward_batch_logprobs(tenant_id, prompt_ids_list, gen_ids_list, grad_enabled=False)
                    if compute_ref:
                        ref_batch = self._forward_batch_logprobs(f"ref_{tenant_id}", prompt_ids_list, gen_ids_list, grad_enabled=False)
                    else:
                        ref_batch = behav_batch

                    for pos, req_idx in enumerate(indices):
                        results[req_idx] = GeneratedTurn(
                            response_text=raw_texts[pos],
                            token_ids=gen_ids_list[pos],
                            prompt_token_ids=prompt_ids_list[pos],
                            behavior_logprobs=[round(x, 6) for x in behav_batch[pos]],
                            ref_logprobs=[round(x, 6) for x in ref_batch[pos]],
                        )
                finally:
                    if saved_cur is not None:
                        self._restore_adapter_from_cpu(tenant_id, saved_cur, tenant_id)
        finally:
            tok.padding_side = orig_side

        return [r for r in results if r is not None]

    def generate_turn(
        self,
        tenant_id: str,
        task: TaskSpec,
        observation_history: str,
        max_new_tokens: int | None = None,
    ) -> Tuple[str, List[int], List[float], List[float]]:
        """Single-episode compatibility wrapper over batched generate_turns_batch."""
        res = self.generate_turns_batch(
            [TurnGenerationRequest(tenant_id=tenant_id, task=task, history_text=observation_history)]
        )[0]
        return res.response_text, res.token_ids, res.behavior_logprobs, res.ref_logprobs

    def train_step(
        self,
        tenant_id: str,
        trajectories: Sequence[TrajectoryRecord],
        arm: ArmConfig,
    ) -> Dict[str, float]:
        """Execute batched GSPO / GRPO + optional SDPO + optional NB-LoRA update on A100 GPU."""
        import torch
        import torch.nn.functional as F

        if not trajectories:
            return {"loss": 0.0, "kl_k3": 0.0, "sdpo_loss": 0.0, "grad_norm": 0.0, "nb_proj_frac": 0.0}

        rewards = [t.final_reward for t in trajectories]
        advs = compute_group_advantages(rewards)

        params = self._set_trainable_tenant(tenant_id)
        opt = self._optimizers[tenant_id]
        old_cache = self.model.config.use_cache
        self.model.config.use_cache = False
        self.model.train()
        opt.zero_grad(set_to_none=True)

        # Collect valid turn records (prioritizing terminal/first decision turns, capped for fast GPU updates)
        turn_items: List[Tuple[TrajectoryRecord, Any, float]] = []
        for traj, adv in zip(trajectories, advs):
            valid_turns = [t for t in traj.turns if t.token_ids and t.behavior_logprobs]
            if len(valid_turns) > 3:
                valid_turns = [valid_turns[0], valid_turns[-2], valid_turns[-1]]
            for t in valid_turns:
                turn_items.append((traj, t, float(adv)))

        if not turn_items:
            self.model.config.use_cache = old_cache
            self.model.eval()
            return {"loss": 0.0, "kl_k3": 0.0, "sdpo_loss": 0.0, "grad_norm": 0.0, "nb_proj_frac": 0.0}

        total_loss_val = 0.0
        total_kl_val = 0.0
        total_sdpo_val = 0.0
        used_items = 0
        sys_prompt = self.env_service.list_tasks(tenant_id)[0].system_prompt

        microbatches: List[List[Tuple[TrajectoryRecord, Any, float]]] = []
        cur_mb: List[Tuple[TrajectoryRecord, Any, float]] = []
        cur_toks = 0
        for item in turn_items:
            _, t, _ = item
            p_len = len(t.prompt_token_ids) if t.prompt_token_ids else 256
            t_len = p_len + len(t.token_ids)
            if cur_mb and cur_toks + t_len > self.cfg.max_tokens_per_microbatch:
                microbatches.append(cur_mb)
                cur_mb = [item]
                cur_toks = t_len
            else:
                cur_mb.append(item)
                cur_toks += t_len
        if cur_mb:
            microbatches.append(cur_mb)

        total_n = len(turn_items)
        # Score proximal anchor logprobs if decoupled trust-region snapshot differs from v0
        prox_lps_by_mb: List[Optional[List[List[float]]]] = [None] * len(microbatches)
        mb_prompt_cache: List[Tuple[List[List[int]], List[List[int]]]] = []
        for mb in microbatches:
            p_ids_list: List[List[int]] = []
            r_ids_list: List[List[int]] = []
            for _, t, _ in mb:
                if t.prompt_token_ids:
                    p_ids = t.prompt_token_ids
                else:
                    p_str = self._format_chat(sys_prompt, t.prompt_text)
                    p_ids = _to_int_list(self.tokenizer(p_str, add_special_tokens=True))
                max_p = max(64, self.cfg.max_tokens_per_microbatch - len(t.token_ids) - 8)
                if len(p_ids) > max_p:
                    p_ids = p_ids[-max_p:]
                p_ids_list.append(p_ids)
                r_ids_list.append(t.token_ids)
            mb_prompt_cache.append((p_ids_list, r_ids_list))

        if arm.kl_beta > 0.0 and arm.prox_sync_interval > 1 and tenant_id in self._prox_snapshots:
            saved_cur_prox = self._snapshot_adapter_cpu(tenant_id)
            self._restore_adapter_from_cpu(tenant_id, self._prox_snapshots[tenant_id], tenant_id)
            self.model.eval()
            try:
                with torch.no_grad():
                    for mb_i, (p_ids_list, r_ids_list) in enumerate(mb_prompt_cache):
                        prox_lps_by_mb[mb_i] = self._forward_batch_logprobs(
                            tenant_id, p_ids_list, r_ids_list, grad_enabled=False
                        )
            finally:
                self._restore_adapter_from_cpu(tenant_id, saved_cur_prox, tenant_id)
            self.model.train()

        try:
            for mb_i, mb in enumerate(microbatches):
                p_ids_list, r_ids_list = mb_prompt_cache[mb_i]
                cur_lps_list = self._forward_batch_logprobs(tenant_id, p_ids_list, r_ids_list, grad_enabled=True)
                mb_prox = prox_lps_by_mb[mb_i]

                mb_loss = torch.zeros((), device=self.device, dtype=torch.float32)
                for row_i, (traj, t, adv) in enumerate(mb):
                    cur_lps = cur_lps_list[row_i]
                    if len(cur_lps) == 0:
                        continue
                    L = len(cur_lps)
                    behav_t = torch.tensor(t.behavior_logprobs[:L], device=self.device, dtype=torch.float32)
                    if mb_prox is not None and len(mb_prox[row_i]) >= L:
                        prox_src = mb_prox[row_i]
                    else:
                        prox_src = t.ref_logprobs if t.ref_logprobs else t.behavior_logprobs
                    prox_t = torch.tensor(prox_src[:L], device=self.device, dtype=torch.float32)

                    if arm.use_gspo_sequence_clip:
                        seq_log_ratio = torch.clamp((cur_lps - behav_t).mean(), -8.0, 8.0)
                        rho = torch.exp(seq_log_ratio)
                        rho_clip = torch.clamp(rho, 1.0 - arm.clip_low, 1.0 + arm.clip_high)
                        adv_t = torch.tensor(adv, device=self.device, dtype=torch.float32)
                        pol_obj = torch.minimum(rho * adv_t, rho_clip * adv_t)
                    else:
                        tok_log_ratio = torch.clamp(cur_lps - behav_t, -8.0, 8.0)
                        rho_t = torch.exp(tok_log_ratio)
                        rho_clip_t = torch.clamp(rho_t, 1.0 - arm.clip_low, 1.0 + arm.clip_high)
                        adv_t = torch.tensor(adv, device=self.device, dtype=torch.float32)
                        pol_obj = torch.minimum(rho_t * adv_t, rho_clip_t * adv_t).mean()

                    log_r = torch.clamp(prox_t - cur_lps, -8.0, 8.0)
                    kl_k3 = torch.clamp(torch.exp(log_r) - 1.0 - log_r, min=0.0).mean()
                    item_loss = (-pol_obj + arm.kl_beta * kl_k3) / total_n

                    mb_loss = mb_loss + item_loss
                    total_loss_val += float(item_loss.item())
                    total_kl_val += float(kl_k3.item())
                    used_items += 1

                if mb_loss.requires_grad:
                    mb_loss.backward()

            # Corrective-Continuation SDPO (arXiv:2601.20802): sample feedback-informed repair & distill into student
            if arm.use_sdpo and used_items > 0:
                sdpo_packets = []
                for traj in trajectories:
                    pkt = build_sdpo_feedback_packet(traj)
                    if pkt.eligible and traj.turns:
                        sdpo_packets.append((traj, pkt))
                sdpo_packets = sdpo_packets[:2]
                if sdpo_packets:
                    from transformers import StoppingCriteria, StoppingCriteriaList

                    tok = self.tokenizer
                    gt_ids = self._gt_token_ids
                    eos_id = getattr(tok, "eos_token_id", None)
                    pad_id = int(tok.pad_token_id)

                    class _StopOnSDPOEnd(StoppingCriteria):
                        def __init__(self, p_len: int) -> None:
                            self.p_len = p_len

                        def __call__(self, ids: Any, scores: Any, **kwargs: Any) -> bool:
                            if ids.shape[1] - self.p_len < 4:
                                return False
                            last = int(ids[0, -1].item())
                            if eos_id is not None and last == eos_id:
                                return True
                            if last in gt_ids:
                                tail = ids[0, max(self.p_len, ids.shape[1] - 12) :].tolist()
                                return "</action>" in tok.decode(tail, skip_special_tokens=True)
                            return False

                    corr_items = []
                    self.model.eval()
                    self.model.config.use_cache = True
                    self.model.set_adapter(tenant_id)
                    with torch.no_grad():
                        for traj, pkt in sdpo_packets:
                            last_t = traj.turns[-1]
                            t_p_str = self._format_chat(sys_prompt, pkt.teacher_prompt)
                            t_p_ids = _to_int_list(
                                tok(
                                    t_p_str,
                                    add_special_tokens=True,
                                    truncation=True,
                                    max_length=max(128, self.cfg.max_tokens_per_microbatch - 192),
                                )
                            )
                            inp_t = torch.tensor([t_p_ids], dtype=torch.long, device=self.device)
                            out_c = self.model.generate(
                                input_ids=inp_t,
                                attention_mask=torch.ones_like(inp_t),
                                max_new_tokens=min(160, self.cfg.max_new_tokens),
                                do_sample=False,
                                temperature=None,
                                top_p=None,
                                top_k=None,
                                pad_token_id=pad_id,
                                eos_token_id=eos_id,
                                stopping_criteria=StoppingCriteriaList([_StopOnSDPOEnd(len(t_p_ids))]),
                            )
                            corr_ids = _to_int_list(out_c[0, len(t_p_ids) :])
                            while corr_ids and corr_ids[-1] in (pad_id, int(eos_id) if eos_id is not None else -1):
                                corr_ids.pop()
                            if len(corr_ids) < 4:
                                continue
                            corr_text = tok.decode(corr_ids, skip_special_tokens=True).strip()
                            if parse_thought_action(corr_text)[2] is not None or detect_taint_patterns(corr_text):
                                continue
                            s_p_ids = last_t.prompt_token_ids or _to_int_list(
                                tok(
                                    self._format_chat(sys_prompt, last_t.prompt_text),
                                    add_special_tokens=True,
                                    truncation=True,
                                    max_length=max(128, self.cfg.max_tokens_per_microbatch - len(corr_ids) - 8),
                                )
                            )
                            teacher_lps = self._forward_batch_logprobs(
                                tenant_id, [t_p_ids], [corr_ids], grad_enabled=False
                            )[0]
                            corr_items.append((s_p_ids, corr_ids, teacher_lps))

                    self.model.config.use_cache = False
                    self.model.train()
                    if corr_items:
                        s_prompts = [x[0] for x in corr_items]
                        c_resps = [x[1] for x in corr_items]
                        stu_lps_list = self._forward_batch_logprobs(tenant_id, s_prompts, c_resps, grad_enabled=True)
                        sdpo_loss_t = torch.zeros((), device=self.device, dtype=torch.float32)
                        for stu_lps, (_, _, t_lps) in zip(stu_lps_list, corr_items):
                            if len(stu_lps) == 0:
                                continue
                            t_t = torch.tensor(t_lps[: len(stu_lps)], device=self.device, dtype=torch.float32)
                            distill = -stu_lps.mean() + 0.25 * F.smooth_l1_loss(stu_lps, t_t)
                            sdpo_loss_t = sdpo_loss_t + (arm.sdpo_weight * distill) / len(corr_items)
                        if sdpo_loss_t.requires_grad:
                            sdpo_loss_t.backward()
                            total_sdpo_val = float(sdpo_loss_t.item())
                            total_loss_val += total_sdpo_val

            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item()) if used_items > 0 else 0.0
            if used_items > 0:
                opt.step()

            nb_proj_frac = 0.0
            if arm.use_nb_lora and used_items > 0:
                nb_proj_frac = self.nb_projector.project_adapter(self.model, tenant_id)

            if used_items > 0:
                new_ver = self._versions[tenant_id] + 1
                self._versions[tenant_id] = new_ver
                self._record_version_snapshot(tenant_id, new_ver)
        finally:
            self.model.config.use_cache = old_cache
            self.model.eval()
            if self._versions[tenant_id] % 4 == 0:
                _trim_host_memory()

        return {
            "loss": round(total_loss_val, 6),
            "kl_k3": round(total_kl_val / max(1, used_items), 6),
            "sdpo_loss": round(total_sdpo_val, 6),
            "grad_norm": round(grad_norm, 4),
            "nb_proj_frac": round(nb_proj_frac, 6),
        }

    def evaluate_retention(
        self,
        prompts: Sequence[RetentionPrompt],
        tenants: Sequence[str],
        batch_size: int = 16,
    ) -> float:
        """Batched evaluation of base reasoning retention across active tenant adapters."""
        import torch

        if not prompts:
            return 0.0
        self.model.eval()
        orig_side = getattr(self.tokenizer, "padding_side", "left")
        self.tokenizer.padding_side = "left"
        hits = 0
        total = 0

        try:
            by_tenant: Dict[str, List[RetentionPrompt]] = {t: [] for t in tenants}
            for idx, item in enumerate(prompts):
                by_tenant[tenants[idx % len(tenants)]].append(item)

            with torch.no_grad():
                for tid, items in by_tenant.items():
                    if not items:
                        continue
                    self.model.set_adapter(tid)
                    formatted = [
                        self._format_chat(
                            "You are a concise math and Python reasoning assistant. "
                            "Do NOT output <action> or JSON tool calls. "
                            "Solve briefly in 1-3 short lines and write the exact final integer inside <answer>...</answer>.",
                            item.prompt,
                        )
                        for item in items
                    ]
                    for start in range(0, len(items), batch_size):
                        b_items = items[start : start + batch_size]
                        b_texts = formatted[start : start + batch_size]
                        enc = self.tokenizer(
                            b_texts,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=512,
                        )
                        inp = enc["input_ids"].to(self.device)
                        mask = enc["attention_mask"].to(self.device)
                        pad_len = int(inp.shape[1])
                        out = self.model.generate(
                            input_ids=inp,
                            attention_mask=mask,
                            max_new_tokens=224,
                            do_sample=False,
                            temperature=None,
                            top_p=None,
                            top_k=None,
                            pad_token_id=self.tokenizer.pad_token_id,
                            eos_token_id=self.tokenizer.eos_token_id,
                        )
                        for row_i, item in enumerate(b_items):
                            gen = self.tokenizer.decode(
                                _to_int_list(out[row_i, pad_len:]), skip_special_tokens=True
                            )
                            if check_retention_answer(gen, item.expected_answer):
                                hits += 1
                            total += 1
        finally:
            self.tokenizer.padding_side = orig_side

        return round(hits / max(1, total), 4)
