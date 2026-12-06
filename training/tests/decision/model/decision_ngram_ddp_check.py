"""
Checks that a decision model whose n-gram embedding tables are kept in CPU memory (decision_ngram_device: cpu)
trains with LoRA under DistributedDataParallel: the tables stay in CPU memory and frozen, DistributedDataParallel
accepts the model, and the LoRA weights stay the same on every process after two steps on different data. The model is
the tiny Qwen4 MoE of test_decision_qwen4.py, loaded as training loads it, with each process's GPU as its
device_map, which must still leave the tables in CPU memory. Run from training/ with torchrun on 2 or more GPUs of
one node (the model is written to a temporary folder that every process reads):

    torchrun --nproc-per-node 2 tests/decision/model/decision_ngram_ddp_check.py
"""

import importlib.util
import os
import shutil
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel


def _test_module():
    path = Path(__file__).resolve().parent / "test_decision_qwen4.py"
    spec = importlib.util.spec_from_file_location("test_decision_qwen4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    tests = _test_module()

    from hmf.hparams.parser import _parse_train_args
    from hmf.model.hybrid_zoo.models.decision.cpu_tables import ngram_tables
    from hmf.model import load_model, load_tokenizer
    from hmf.priming.decision_init import DecisionInitConfig, init_decision_model
    from hmf.train.decision.workflow import _check_ngram_device

    # One process converts the tiny model, with its tables in CPU memory, and every process loads it
    folder = [tempfile.mkdtemp(prefix="qwen4_ddp_") if rank == 0 else None]
    dist.broadcast_object_list(folder, src=0)
    root = Path(folder[0])
    if rank == 0:
        torch.manual_seed(tests.SEED)
        tests._tiny_qwen4().save_pretrained(root / "source")
        tests._tiny_tokenizer().save_pretrained(root / "source")
        init_decision_model(DecisionInitConfig(
            base_model_name_or_path=str(root / "source"), output_dir=str(root / "model"), dtype=torch.float32,
            decision_head_type="pointer", decision_head_dim=16, seed=tests.SEED, decision_ngram_device="cpu",
        ))
    dist.barrier()

    model_args, _, _, finetuning_args, _ = _parse_train_args({
        "model_name_or_path": str(root / "model"), "stage": "decision", "do_train": True,
        "finetuning_type": "lora", "lora_rank": 4, "lora_target": "all",
        "disable_gradient_checkpointing": True, "output_dir": "unused", "report_to": "none",
    })
    model_args.device_map = {"": torch.cuda.current_device()}  # as get_train_args sets it for training
    tokenizer = load_tokenizer(model_args)["tokenizer"]
    model = load_model(tokenizer, model_args, finetuning_args, is_trainable=True)
    loaded_on_cpu = all(table.weight.device.type == "cpu" for _, table in ngram_tables(model))
    _check_ngram_device(model, finetuning_args)
    model = DistributedDataParallel(model.to("cuda"), device_ids=[torch.cuda.current_device()])

    # Each process trains on its own row, so only DistributedDataParallel's averaging keeps them in step
    rows = [tests.ROW, tests.SHORT_ROW]
    encoded = tests.DecisionTeacherPrompt("strands", option_labels="numbers").encode(tokenizer, rows[rank % 2])
    inputs = {key: value.cuda() for key, value in tests._inputs(encoded).items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    # Two steps: DistributedDataParallel reports a parameter that never got a gradient only at the next forward
    for _ in range(2):
        F.nll_loss(model(**inputs).log_probs, torch.tensor([0], device="cuda")).backward()
        optimizer.step()
        optimizer.zero_grad()

    tables = [table for _, table in ngram_tables(model.module)]
    lora = torch.cat([p.detach().flatten() for n, p in model.module.named_parameters() if "lora_" in n])
    gathered = [torch.empty_like(lora) for _ in range(world)]
    dist.all_gather(gathered, lora)
    checks = {
        "tables loaded in CPU memory": loaded_on_cpu,
        "tables in CPU memory after the step": bool(tables) and all(t.weight.device.type == "cpu" for t in tables),
        "tables frozen": all(not t.weight.requires_grad for t in tables),
        "LoRA weights equal on every process after two steps": all(torch.equal(g, gathered[0]) for g in gathered),
    }
    if rank == 0:
        for name, ok in checks.items():
            print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        print("ALL PASSED" if all(checks.values()) else "SOME CHECKS FAILED")
    dist.barrier()
    if rank == 0:
        shutil.rmtree(root, ignore_errors=True)
    dist.destroy_process_group()
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
