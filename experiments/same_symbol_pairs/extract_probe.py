"""Replay one frozen CIFAR-10 Sender and fit only its existing linear readout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=("full", "crop"))
    parser.add_argument("seed", type=int, choices=range(5))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise SystemExit("physical GPU 2 must be the only visible device")
    sys.path.insert(0, str(Path.cwd()))
    import numpy as np
    import torch
    from torchvision.datasets import CIFAR10
    from torch.utils.data import DataLoader
    from game import MP1_DATA, build_game, require_one_gpu, set_seed
    from readouts import fit_linear, split, standardize
    import data

    torch.set_num_threads(2)
    require_one_gpu("cuda")
    device = torch.device("cuda:0")
    print(f"CUDA_VISIBLE_DEVICES=2 maps to {device} ({torch.cuda.get_device_name(device)})", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    set_seed(args.seed)
    run = Path("runs") / f"cb_V128_{args.policy}_b0.3_s{args.seed}"
    checkpoint_path = run / "game.pt"
    hasher = hashlib.sha256()
    with checkpoint_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    sha256 = hasher.hexdigest()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    params = checkpoint["args"]
    expected = dict(seed=args.seed, aug=args.policy, balance=0.3, epochs=100)
    if any(params.get(key) != value for key, value in expected.items()):
        raise ValueError("checkpoint arguments do not match the registered cell")
    if params.get("dataset", "cifar10") != "cifar10" or params.get("tag_bits", 0):
        raise ValueError("expected untagged CIFAR-10")
    model = build_game(checkpoint["cfg"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"])
    if model.mode != "discrete" or model.vocab != 128 or model.n_symbols != 1:
        raise ValueError("expected one hard symbol from a vocabulary of 128")

    @torch.no_grad()
    def extract(train):
        dataset = CIFAR10(MP1_DATA, train=train, download=False, transform=data.eval_transform())
        features, labels, symbols = [], [], []
        loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
        for images, y in loader:
            h = model.sender(images.to(device, non_blocking=True))
            features.append(h)
            labels.append(y)
            if not train:
                symbols.append(model.symbols(h).cpu())
        return torch.cat(features), torch.cat(labels).to(device), symbols

    train, ytrain, _ = extract(True)
    test, ytest, symbols = extract(False)
    ia, iv = (index.to(device) for index in split(len(train), args.seed))
    xa, xv, xt = standardize(train[ia], train[iv], test)
    probe, wd = fit_linear(xa, ytrain[ia], xv, ytrain[iv])
    with torch.no_grad():
        logits = probe(xt).cpu().numpy()
    reference = json.loads((run / "readouts.json").read_text())["sender"]["linear"]["acc"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, labels=ytest.cpu().numpy(), codes=torch.cat(symbols).numpy(),
                        logits=logits, wd=wd, reference_accuracy=reference, checkpoint_sha256=sha256)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
