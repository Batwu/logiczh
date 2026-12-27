"""Full fine-tuning of Qwen3 Embedding. Launch via torchrun or python -m."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

import torch
import torch.distributed as dist

from .data import load_data, groups, batches, batch_width, describe
from .objective import inputs, encode, objective, query_prefix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN_INSTRUCTION = (
    "Given a Chinese search query, retrieve Wikipedia articles about entities "
    "that satisfy all logical conditions expressed in the query."
)


def qwen_defaults(size):
    # Read the same two files as evaluation, including in the standalone bundle.
    key = "qwen3-" + size.lower()
    spec = json.loads((ROOT/"experiment.json").read_text())["models"][key]
    lock = json.loads((ROOT/"models.lock.json").read_text())[key]
    if lock["model_id"] != spec["model_id"] or not re.fullmatch(r"[0-9a-f]{40}", lock["revision"]):
        raise ValueError(f"Invalid model lock for {key}")
    if spec["pooling"] != "last_token":
        raise ValueError(f"Unsupported Qwen pooling for {key}")
    return spec, lock["revision"]


def arguments(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=["4B", "0.6B"], default="4B")
    p.add_argument("--model", help="Local HF directory or Hub identifier")
    p.add_argument("--revision", help="Override the pinned Hub revision for both model and tokenizer")
    p.add_argument("--data", type=Path, default=Path("data/logicol/hybrid"))
    p.add_argument("--output", type=Path, help="Default: outputs/logicol-v3/<size> (suffix -smoke for trial runs)")
    p.add_argument("--strategy", choices=["auto","zero3","single"], default="auto")
    p.add_argument("--groups-per-device", type=int,
                   help="Fix groups per rank (default: 3 groups globally, at least one per rank)")
    p.add_argument("--accumulation", type=int, default=1)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-length", type=int, help="Defaults to the Qwen retrieval limit (8192)")
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--flip-false-negative-full", "--flip_false_negative_full",
                   action="store_true", help="Also promote known positives within each rank's batch")
    p.add_argument("--no-flip-false-negative-full", "--no_flip_false_negative_full",
                   dest="flip_false_negative_full", action="store_false", help="Use only sampled and subset positives (default)")
    p.add_argument("--temperature", type=float, default=.1)
    p.add_argument("--alpha", type=float, default=.5)
    p.add_argument("--subset-weight", type=float, default=.2)
    p.add_argument("--exclusion-weight", type=float, default=.1)
    p.add_argument("--instruction", default=TRAIN_INSTRUCTION,
                   help="Training query instruction (default: %(default)s). Pass an empty string to disable")
    p.add_argument("--attention", choices=["sdpa","flash_attention_2"], default="sdpa")
    p.add_argument("--checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--save-state", action="store_true", help="Also store resumable optimizer checkpoints")
    p.add_argument("--resume", type=Path, help="state/epoch-N directory; use a new --output")
    p.add_argument("--smoke-steps", type=int, default=0, help="Full optimizer updates, largest groups first")
    p.add_argument("--check-data", action="store_true")
    a = p.parse_args(argv)
    spec, revision = qwen_defaults(a.size)
    if a.max_length is None:
        a.max_length = spec["max_length"]
    if a.groups_per_device is not None and a.groups_per_device < 1:
        p.error("--groups-per-device must be positive")
    if not math.isfinite(a.temperature) or a.temperature <= 0:
        p.error("--temperature must be finite and positive")
    if min(a.accumulation,a.epochs,a.max_length,a.save_every)<1 or not 0<=a.alpha<=1 or min(a.smoke_steps,a.warmup)<0 or a.lr<=0:
        p.error("Invalid positive counts, alpha, learning rate or warmup")
    if a.resume and a.smoke_steps:
        p.error("Do not resume a smoke run")
    a.model = a.model or spec["model_id"]
    if Path(a.model).is_dir():
        if a.revision is not None:
            p.error("--revision applies only to Hub models")
    elif a.model == spec["model_id"] and a.revision is None:
        a.revision = revision
    if not a.output:
        a.output = Path("outputs/logicol-v3") / (a.size + ("-smoke" if a.smoke_steps else ""))
    return a


def sync():
    if dist.is_initialized():
        dist.barrier()


def fingerprint(data):
    digest = hashlib.sha256()
    for name in ("train_zh_natural.jsonl", "corpus.jsonl", "qrels.jsonl"):
        digest.update((data/name).read_bytes())
    return digest.hexdigest()


def export(model, tokenizer, target, zero, rank, args):
    from safetensors.torch import save_file
    if zero:
        # Collective operation, even though only rank zero writes.
        if not model.save_16bit_model(str(target), "pytorch_model.bin"):
            raise RuntimeError("ZeRO-3 weight consolidation disabled")
        if rank == 0:
            weights = target/"pytorch_model.bin"
            state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
            save_file(state, str(target/"model.safetensors"), metadata={"format":"pt"})
            weights.unlink()
            model.module.config.save_pretrained(target)
    else:
        model.save_pretrained(target, safe_serialization=True)
    if rank == 0:
        tokenizer.save_pretrained(target)
        (target/"retrieval.json").write_text(json.dumps(dict(
            instruction=args.instruction, pooling="last_token", normalize=True,
            max_length=args.max_length, document_format="title\ntext",
            query_prefix=query_prefix(args.instruction)
        ), ensure_ascii=False, indent=2))
    sync()


def training_device(local):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU. For CPU tests use --check-data or unittest.")
    torch.cuda.set_device(local)
    return torch.device("cuda", local)


def main():
    a = arguments()
    rank, world, local = [int(os.getenv(k, v)) for k,v in
                          (("RANK","0"), ("WORLD_SIZE","1"), ("LOCAL_RANK","0"))]
    zero = a.strategy=="zero3" or (a.strategy=="auto" and world>1)
    if not zero and world != 1:
        raise ValueError("Use zero3 with multiple ranks")
    rows, corpus = load_data(a.data)
    pool = groups(rows, a.alpha, a.seed)
    info = describe(rows, corpus, pool)
    width = batch_width(world, a.groups_per_device)
    steps = math.ceil(len(pool)/(width*a.accumulation))
    info.update(global_groups_per_batch=width, estimated_pairs_per_batch=info["slots"]*width/len(pool),
                updates_per_epoch=steps)
    if rank == 0:
        print(json.dumps(info), flush=True)
    if a.check_data:
        if rank == 0:
            print(json.dumps(vars(a), default=str, ensure_ascii=False), flush=True)
        return
    if a.output.exists():
        raise FileExistsError(f"Choose a new --output directory: {a.output}")
    device = training_device(local)
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if zero and not native_bf16:
        raise RuntimeError("ZeRO-3 requires a native BF16 CUDA GPU")
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=not native_bf16, init_scale=128)
    if scaler.is_enabled():
        a.amp_dtype = "float16"
        print("Using FP16 autocast with dynamic gradient scaling", flush=True)
    if (ROOT/".cache/huggingface").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT/".cache/huggingface"))
    if zero:
        import deepspeed
        if "LOCAL_RANK" not in os.environ:
            raise ValueError("Start ZeRO-3 with torchrun")
        deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    torch.manual_seed(a.seed)
    from transformers import AutoModel, AutoTokenizer, get_constant_schedule_with_warmup
    signature = dict(data_sha256=fingerprint(a.data), world=world, zero3=zero,
                     **{k:v for k,v in vars(a).items() if k not in
                        {"data","output","resume","epochs","save_state","save_every","check_data","strategy","smoke_steps"}})
    # Pre-flag optimizer checkpoints used the default (disabled) behavior.
    if not a.flip_false_negative_full:
        signature.pop("flip_false_negative_full")
    if a.revision is None:
        signature.pop("revision")
    if a.groups_per_device is None:
        signature["global_groups_per_batch"] = width
    if a.temperature == .1:
        signature.pop("temperature")  # Fixed at 0.1 in legacy checkpoints.
    if zero:
        cfg = json.loads((HERE/"zero3.json").read_text())
        # The automatic sampler supplies one variable-size shard per rank.
        cfg.update(train_micro_batch_size_per_gpu=a.groups_per_device or 1,
                   gradient_accumulation_steps=a.accumulation)
        signature["ds_config"] = cfg
        signatures = [None]*world
        dist.all_gather_object(signatures, signature)
        if any(s != signature for s in signatures):
            raise RuntimeError("Different data or training settings across ranks")
    if rank == 0:
        a.output.mkdir(parents=True, exist_ok=False)
        (a.output/"run.json").write_text(json.dumps(dict(args=vars(a), sampler=info,
            signature=signature, updates_per_epoch=steps), default=str, indent=2, ensure_ascii=False))
    sync()
    source = {"revision": a.revision} if a.revision is not None else {}
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left", **source)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    net = AutoModel.from_pretrained(a.model, dtype=torch.bfloat16 if zero else torch.float32,
                                    attn_implementation=a.attention, **source)
    if net.config.model_type != "qwen3" or net.config.hidden_size != {"0.6B":1024, "4B":2560}[a.size]:
        raise ValueError("Backbone mismatch; check --size and --model")
    net.config.use_cache = False
    net.requires_grad_(True)
    if a.checkpointing:
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    if not zero:
        net.to(device)
    if rank == 0:
        print("Full trainable parameters", sum(t.numel() for t in net.parameters() if t.requires_grad),
              "updates per epoch", steps, flush=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=a.lr, foreach=False)
    def schedule(opt):
        return get_constant_schedule_with_warmup(opt, num_warmup_steps=a.warmup)
    if zero:
        net, optimizer, _, scheduler = deepspeed.initialize(
            model=net, optimizer=optimizer, config=cfg, lr_scheduler=schedule)
    else:
        scheduler = schedule(optimizer)
    start = 0
    if a.resume:
        if zero:
            loaded, state = net.load_checkpoint(str(a.resume.parent), tag=a.resume.name)
            if not loaded:
                raise FileNotFoundError(a.resume)
        else:
            state = torch.load(a.resume/"state.pt", map_location="cpu", weights_only=True)
        previous = state["signature"]
        # Legacy Hub checkpoints did not record a revision. Keep every other
        # check strict, including the original model ID and explicit group size.
        if ("revision" not in previous and a.revision == qwen_defaults(a.size)[1]
                and previous.get("groups_per_device") is not None):
            previous = dict(previous, revision=a.revision)
            if rank == 0:
                print("Legacy checkpoint has no recorded Hub revision. Using the pinned revision.", flush=True)
        if previous != signature:
            raise ValueError("Checkpoint and training configuration differ")
        if not zero:
            net.load_state_dict(state.pop("model"))
            optimizer.load_state_dict(state.pop("optimizer"))
            scheduler.load_state_dict(state.pop("scheduler"))
            if scaler.is_enabled():
                scaler.load_state_dict(state.pop("scaler"))
        start = state["epoch"]
        if start >= a.epochs:
            raise ValueError("--epochs must exceed the resumed epoch")
    net.train()
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    update = start*steps
    for epoch in range(start, a.epochs):
        rng = random.Random(a.seed + (epoch+1)*world + rank)
        plan = list(batches(pool, epoch, a.seed, world, a.groups_per_device, bool(a.smoke_steps)))
        # Complete the last accumulation window symmetrically on all ranks.
        plan += [plan[i % len(plan)] for i in range(-len(plan) % a.accumulation)]
        metrics = torch.zeros(4, device=device)
        k = 0
        while k < len(plan):
            if k % a.accumulation == 0:
                pairs_in_update = 0
                if scaler.is_enabled():
                    window_rng = rng.getstate()
            batch = plan[k]
            pairs_in_update += sum(len(g.rows) for shard in batch for g in shard)
            texts, sampled_ids = inputs(batch[rank], corpus, rng, a.instruction, return_ids=True)
            tokens = tok(texts, add_special_tokens=True, padding="max_length" if a.smoke_steps else True,
                         truncation=True, max_length=a.max_length, return_tensors="pt")
            tokens = {k:v.to(device) for k,v in tokens.items() if k in ("input_ids","attention_mask")}
            with torch.autocast(device.type, dtype=amp_dtype, enabled=not zero):
                vec = encode(net, tokens)
            loss, values = objective(vec, batch, a.subset_weight, a.exclusion_weight,
                                     temperature=a.temperature,
                                     sampled_ids=sampled_ids if a.flip_false_negative_full else None)
            if not torch.isfinite(values).all():
                raise FloatingPointError(f"Non-finite losses {values}")
            metrics += values / a.accumulation
            boundary = (k+1) % a.accumulation == 0
            lr_used = optimizer.param_groups[0]["lr"]
            norm = None
            if zero:
                net.backward(loss)
                net.step()
                if boundary:
                    norm = net.get_global_grad_norm()
            else:
                scaler.scale(loss/a.accumulation).backward()
                if boundary:
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.get_total_norm(
                        [p.grad for p in net.parameters() if p.grad is not None])
                    old_scale = scaler.get_scale()
                    if not scaler.is_enabled() and not torch.isfinite(norm):
                        raise FloatingPointError("Non-finite gradient norm")
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale() < old_scale:
                        # Overflow skipped the update. Replay the same positive samples.
                        if scaler.get_scale() < 1e-5:
                            raise FloatingPointError("Repeated FP16 overflows")
                        print("Retrying with scale", scaler.get_scale(), flush=True)
                        rng.setstate(window_rng)
                        metrics.zero_()
                        k -= a.accumulation - 1
                        continue
                    scheduler.step()
            k += 1
            if not boundary:
                continue
            if norm is not None and not math.isfinite(float(norm)):
                raise FloatingPointError("Non-finite gradient norm")
            update += 1
            peak = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
                                dtype=torch.float64, device=device) / (1024**3)
            if zero:
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            if rank == 0:
                entry = dict(epoch=epoch+1, update=update, lr=lr_used,
                             pairs_in_update=pairs_in_update,
                             grad_norm=float(norm) if norm is not None else None,
                             seconds=round(time.monotonic()-begin, 2),
                             peak_allocated_GiB=round(peak[0].item(), 3),
                             peak_reserved_GiB=round(peak[1].item(), 3),
                             **dict(zip(["loss","supcon","subset","exclusion"], metrics.tolist())))
                with (a.output/"metrics.jsonl").open("a") as f:
                    print(json.dumps(entry), file=f)
                if update % 10 == 0 or update==1 or a.smoke_steps:
                    print(entry, flush=True)
            metrics.zero_()
            if a.smoke_steps and update >= a.smoke_steps:
                sync()
                return
        if not a.smoke_steps and ((epoch+1)%a.save_every==0 or epoch+1==a.epochs):
            tag = f"epoch-{epoch+1}"
            if a.save_state:
                state = dict(epoch=epoch+1, signature=signature)
                if zero:
                    net.save_checkpoint(str(a.output/"state"), tag=tag, client_state=state)
                else:
                    folder = a.output/"state"/tag
                    folder.mkdir(parents=True)
                    torch.save(dict(state, model=net.state_dict(), optimizer=optimizer.state_dict(),
                                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict()), folder/"state.pt")
            export(net, tok, a.output/tag, zero, rank, a)
    if a.smoke_steps and update < a.smoke_steps:
        raise ValueError("Smoke steps exceed available updates")


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
