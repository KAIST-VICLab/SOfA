"""Linear evaluation of a frozen encoder.

    python scripts/linear_probe.py --checkpoint weights/sofa_l.pth --dataset ut_kinect --protocol xsub
    torchrun --standalone --nproc_per_node=4 scripts/linear_probe.py --checkpoint weights/sofa_l.pth --dataset ntu60

Several protocols, e.g. --protocol fold1 fold2 fold3 fold4 fold5, are evaluated one after another and averaged.
One classifier is trained for each learning rate. The script reports the accuracy of all of them on the test split
and of the best one.
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sofa.data import ActionDataset
from sofa.distributed import setup
from sofa.engine.linear_probe import READOUTS, LinearProbes, evaluate_probes, train_probes
from sofa.engine.pretraining import InfiniteSampler
from sofa.models import load_encoder

LEARNING_RATES = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--protocol", nargs="+", default=["xsub"])
    parser.add_argument(
        "--readout", choices=READOUTS, default="cls+slots", help="class token, mean slot or both (Eq. 8)"
    )
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=128, help="sequences per GPU")
    parser.add_argument(
        "--learning-rates",
        type=float,
        nargs="+",
        default=LEARNING_RATES,
        help="for a total batch size of 256, scaled linearly",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="json file for the results")
    return parser.parse_args()


def main():
    args = parse_args()
    device, rank, world_size = setup()
    log = partial(print, flush=True) if rank == 0 else lambda *_: None
    encoder = load_encoder(args.checkpoint).to(device)

    results = {}
    for protocol in args.protocol:
        torch.manual_seed(args.seed + rank)
        train = ActionDataset(args.data_root, args.dataset, protocol, train=True)
        test = ActionDataset(args.data_root, args.dataset, protocol, train=False)
        log(f"{args.dataset} {protocol}: {len(train)} training and {len(test)} test sequences")
        options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
        train_loader = DataLoader(train, sampler=InfiniteSampler(len(train), args.seed, rank, world_size), **options)
        test_loader = DataLoader(Subset(test, range(rank, len(test), world_size)), **options)

        dim = encoder.embed_dim * (2 if args.readout == "cls+slots" else 1)
        probes = LinearProbes(dim, train.num_classes, len(args.learning_rates)).to(device)
        if world_size > 1:
            probes = DistributedDataParallel(probes)
        learning_rates = [lr * args.batch_size * world_size / 256 for lr in args.learning_rates]
        sensor = train.data.sensor
        train_probes(encoder, probes, train_loader, sensor, args.readout, learning_rates, args.iterations, device, log)

        accuracy = dict(
            zip(args.learning_rates, evaluate_probes(encoder, probes, test_loader, sensor, args.readout, device))
        )
        best = max(accuracy, key=accuracy.get)
        results[protocol] = {"best": accuracy[best], "best_learning_rate": best, "all": accuracy}
        log("  ".join(f"lr {lr:g}: {value:.1f}" for lr, value in accuracy.items()))
        log(f"{args.dataset} {protocol}: top-1 accuracy {accuracy[best]:.1f} %")

    if len(results) > 1:
        mean = {lr: sum(r["all"][lr] for r in results.values()) / len(results) for lr in args.learning_rates}
        best = max(mean, key=mean.get)
        results["mean"] = {"best": mean[best], "best_learning_rate": best, "all": mean}
        log(f"{args.dataset}: mean top-1 accuracy {mean[best]:.1f} %")
    if rank == 0 and args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2))
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
