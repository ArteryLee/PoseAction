"""Training and evaluation for one labeled subject per NTU keyframe."""

import csv
import random
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from .action import inputs
from .dataset import KEYFRAME, clip
from .metrics import annotations, evaluate, report


def batches(records, size, load):
    """Bound decoder read-ahead independently of dataset size."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = deque()

        def take():
            return [pending.popleft().result() for _ in range(min(size, len(pending)))]

        for item in records:
            pending.append(pool.submit(load, item))
            if len(pending) >= size + 4:
                yield take()
        while pending:
            yield take()


def validate(models, folder, truth, out, batch_size=2, detector=None):
    """Share decoding between configurations; all 12 scores are retained."""

    def load(item):
        (movie, t), (box, _) = item
        return movie, t, box, clip(folder, movie, t)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        writers = {
            p: csv.writer(stack.enter_context((out / f"{p}.csv").open("x", newline="")))
            for p in models
        }
        for model in models.values():
            model.model.eval()
        count = 0
        for batch in batches(truth.items(), batch_size, load):
            proposals = []
            for name, t, box, frames in batch:
                boxes = [box]
                if detector is not None:
                    frame = frames[KEYFRAME]
                    h, w = frame.shape[:2]
                    boxes = [np.array(p["box"]) / [w, h, w, h] for p in detector(frame)]
                if len(boxes):
                    proposals.append((name, t, boxes, frames))
            cache = {}
            for p, model in models.items():
                if not proposals:
                    continue
                tau = model.cfg.INPUT.TAU
                if tau not in cache:
                    cache[tau] = [
                        inputs(frames, boxes, model.cfg, model.device)
                        for _, _, boxes, frames in proposals
                    ]
                scores = model.predict(cache[tau])
                for (name, t, boxes, _), pred in zip(proposals, scores, strict=True):
                    for box, row in zip(boxes, pred, strict=True):
                        for i, s in enumerate(row, 1):
                            writers[p].writerow([name, t, *box, i, float(s)])
            count += len(batch)
            if count % 100 < batch_size or count == len(truth):
                print(f"Validation {count}/{len(truth)}", flush=True)
    for p in models:
        print(p)
        report(evaluate(truth, out / f"{p}.csv"), out / f"{p}.json")


def train(action, profile, folder, train_csv, val_csv, out, steps, period, seed):
    from alphaction.solver import make_lr_scheduler, make_optimizer

    train_set, val = annotations(train_csv), annotations(val_csv)
    if {k[0] for k in train_set} & {k[0] for k in val}:
        raise ValueError("Movies shared by train and validation")
    if min(period, steps) < 1:
        raise ValueError("Steps and evaluation period must be positive")
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cfg, model = action.cfg, action.model
    optimizer = make_optimizer(cfg, model)
    scheduler = make_lr_scheduler(cfg, optimizer)
    rng = random.Random(seed)
    records = list(train_set.items())
    size = cfg.SOLVER.VIDEOS_PER_BATCH

    def epoch_stream():
        while True:
            rng.shuffle(records)
            yield from records

    def load(item):
        (movie, t), (box, cls) = item
        return clip(folder, movie, t), box, cls

    with (out / "training.csv").open("x", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(("iteration", "loss", "accuracy", "lr"))
        stream = epoch_stream()
        for step in range(1, steps + 1):
            model.train()
            samples = []
            for _ in range(size):
                frames, box, cls = load(next(stream))
                sample = inputs(frames, [box], cfg, action.device, train=True)
                target = torch.zeros(1, 12, device=action.device)
                target[0, cls - 1] = 1
                sample[2].add_field("labels", target)
                samples.append(sample)
            extras = dict(
                movie_ids=list(range(size)),
                timestamps=[1] * size,
                person_pool=defaultdict(dict),
                cur_loss=1.0,
            )
            optimizer.zero_grad(set_to_none=True)
            losses, weights, stats, _ = model(*action.batch(samples), extras)
            loss = sum(v * weights[k] for k, v in losses.items())
            if not torch.isfinite(loss):
                raise ArithmeticError(f"Nonfinite loss at step {step}")
            loss.backward()
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            if step % 20 == 0 or step == steps or step == 1:
                row = step, loss.item(), stats["accuracy_pose_action"].item(), lr
                writer.writerow(row)
                log.flush()
                print(row, flush=True)
            if step % period == 0 or step == steps:
                name = "model_final" if step == steps else f"model_{step:07d}"
                torch.save(
                    dict(
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),
                        iteration=step,
                        profile=profile,
                    ),
                    out / f"{name}.pth",
                )
                validate({profile: action}, folder, val, out / f"val_{step:07d}")
