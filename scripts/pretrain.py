"""Pre-training of SOfA and SOfA-L:

    torchrun --standalone --nproc_per_node=8 scripts/pretrain.py --config configs/sofa.yaml --output outputs/sofa
    torchrun --standalone --nproc_per_node=8 scripts/pretrain.py --config configs/sofa_l.yaml --output outputs/sofa_l

Settings can be changed on the command line, e.g. data.root=/data/skeletons optim.precision=bf16. The batch size is
the sum over all GPUs. A run that was interrupted continues from <output>/checkpoint.pth.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sofa.data import PretrainingCorpus, ViewGenerator, collate_views
from sofa.distributed import setup
from sofa.engine.pretraining import InfiniteSampler, build_optimizer, build_schedules, set_hyperparameters, train_step
from sofa.models import SOfA


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=ROOT / "configs/sofa.yaml")
    parser.add_argument("--output", default="outputs/sofa")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=1250, help="iterations between two checkpoints")
    parser.add_argument("--export-every", type=int, default=12500, help="iterations between two exported encoders")
    parser.add_argument("overrides", nargs="*", help="settings to change, as key=value")
    return parser.parse_args()


def save(state, path):
    """Writes to a temporary file first, so that an interrupted run keeps its last checkpoint."""
    torch.save(state, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def main():
    args = parse_args()
    cfg = OmegaConf.load(ROOT / "configs/sofa.yaml")
    OmegaConf.set_struct(cfg, True)  # misspelled settings raise an error
    cfg = OmegaConf.merge(cfg, OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    device, rank, world_size = setup()
    torch.manual_seed(args.seed)
    output = Path(args.output)

    model = SOfA(cfg.encoder, cfg.head, **cfg.loss).to(device)
    model.student.encoder.activation_checkpointing = cfg.optim.activation_checkpointing
    student = DistributedDataParallel(model.student) if world_size > 1 else model.student
    optimizer = build_optimizer(model.student, cfg.optim.patch_embed_lr_scale)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.optim.precision == "fp16")
    schedules = build_schedules(cfg)

    start = 0
    if (output / "checkpoint.pth").exists():
        checkpoint = torch.load(output / "checkpoint.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start = checkpoint["iterations"]
        del checkpoint  # 6.7 GB in each process for SOfA-L
    torch.manual_seed(args.seed + start + rank)  # a different stream of views on each GPU

    views = OmegaConf.to_container(cfg.views)
    corpus = PretrainingCorpus(cfg.data.root, cfg.data.corpus, ViewGenerator(cfg.encoder.patch_frames, **views))
    loader = DataLoader(
        corpus,
        batch_size=cfg.optim.batch_size // world_size,
        sampler=InfiniteSampler(len(corpus), args.seed + start, rank, world_size),
        num_workers=cfg.data.workers_per_gpu,
        collate_fn=collate_views,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    steps = len(schedules["lr"])
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, output / "config.yaml")
        for data, index in zip(corpus.datasets, corpus.index):
            print(f"{data.name}: {len(index)} training sequences of {len(data.labels)}")
        print(f"{len(corpus)} sequences, iterations {start} to {steps}", flush=True)

    clock, logged = time.time(), start
    for iteration, batch in zip(range(start, steps), loader):
        lr = schedules["lr"][iteration]
        freeze = iteration < cfg.optim.frozen_prototype_epochs * cfg.optim.iterations_per_epoch
        set_hyperparameters(optimizer, lr, schedules["weight_decay"][iteration], freeze)
        losses = train_step(
            model,
            student,
            batch,
            optimizer,
            scaler,
            schedules["temperature"][iteration],
            schedules["momentum"][iteration],
            cfg.optim.clip_grad,
            cfg.optim.precision,
        )

        done = iteration + 1
        if done % args.log_every == 0 or done == steps:
            values = torch.stack(list(losses.values())) / world_size
            if world_size > 1:
                dist.all_reduce(values)
            if rank == 0:
                log = dict(zip(losses, values.tolist()), iteration=done, lr=lr)
                log["seconds_per_iteration"] = (time.time() - clock) / (done - logged)
                clock, logged = time.time(), done
                print(
                    "  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in log.items()),
                    flush=True,
                )
                with open(output / "log.jsonl", "a") as file:
                    file.write(json.dumps(log) + "\n")
        if rank == 0 and (done % args.save_every == 0 or done == steps):
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()}
            save({**state, "iterations": done}, output / "checkpoint.pth")
        if rank == 0 and (done % args.export_every == 0 or done == steps):
            encoder = model.teacher.encoder
            save(
                {"encoder": encoder.state_dict(), "config": encoder.config, "iterations": done},
                output / f"encoder_{done}.pth",
            )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
