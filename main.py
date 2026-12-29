import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:
    selective_scan_fn = None


MODALITIES = ("T1", "T1ce", "T2", "FLAIR")
REGIONS = ("WT", "TC", "ET")
PROTOTYPES = REGIONS + ("BG",)


def brats_regions(labels):
    if labels.ndim == 4 and labels.size(1) == 3:
        return labels.float()
    if labels.ndim == 4 and labels.size(1) == 1:
        labels = labels[:, 0]
    if labels.ndim != 3:
        raise ValueError("Expected [B,H,W] labels or [B,3,H,W] WT, TC, ET masks")
    enhancing = (labels == 4) | (labels == 3)
    return torch.stack((labels > 0, (labels == 1) | enhancing, enhancing), 1).float()


def drop_modalities(x, missing=None):
    if missing is not None:
        keep = x.new_tensor([name not in missing for name in MODALITIES])
        if not set(missing).issubset(MODALITIES) or not keep.any():
            raise ValueError("Specify available MRI names and retain at least one sequence")
        return x * keep[None, :, None, None]
    ranks = torch.rand(x.size(0), 4, device=x.device).argsort(dim=1)
    count = torch.randint(1, 3, (x.size(0), 1), device=x.device)
    return x * (ranks >= count)[:, :, None, None]


def affine_scan(a, b):
    if b.size(-1) == 1:
        return b
    pairs = b.size(-1) // 2
    a0, a1 = a[..., ::2], a[..., 1::2]
    b0, b1 = b[..., ::2], b[..., 1::2]
    odd = affine_scan(a1 * a0[..., :pairs], b1 + a1 * b0[..., :pairs])
    previous = F.pad(odd, (1, 0))[..., :b0.size(-1)]
    even = b0 + a0 * previous
    joined = torch.stack((even[..., :pairs], odd), dim=-1).flatten(-2)
    if b.size(-1) % 2:
        joined = torch.cat((joined, even[..., -1:]), dim=-1)
    return joined


def selective_scan(u, delta, A, B, C, D):
    if selective_scan_fn is not None and u.is_cuda:
        y = selective_scan_fn(
            u.flatten(1, 2).contiguous(), delta.flatten(1, 2).contiguous(),
            A.flatten(0, 1).contiguous(), B.contiguous(), C.contiguous(),
            D.flatten().contiguous(), delta_softplus=True
        )
        return y.reshape_as(u)
    step = F.softplus(delta.float())
    y = D[..., None] * u.float()
    for i in range(A.size(-1)):
        decay = torch.exp(step * A[:, :, i, None])
        drive = step * u.float() * B[:, :, i:i + 1].float()
        state = affine_scan(decay, drive)
        y = y + state * C[:, :, i:i + 1].float()
    return y.to(u.dtype)


class SS2D(nn.Module):
    def __init__(self, channels, state_size=8):
        super().__init__()
        self.rank = math.ceil(channels / 16)
        self.state_size = state_size
        self.conv = nn.Conv1d(channels, channels, 3, padding=2, groups=channels)
        self.x_proj = nn.Parameter(torch.empty(4, self.rank + 2 * state_size, channels))
        self.dt_proj = nn.Parameter(torch.empty(4, channels, self.rank))
        nn.init.uniform_(self.x_proj, -channels ** -0.5, channels ** -0.5)
        nn.init.uniform_(self.dt_proj, -self.rank ** -0.5, self.rank ** -0.5)
        dt = torch.empty(4, channels).uniform_(math.log(0.001), math.log(0.1)).exp()
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(dt)))
        spectrum = torch.arange(1, state_size + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(spectrum.log().repeat(4, channels, 1))
        self.D = nn.Parameter(torch.ones(4, channels))

    def forward(self, x):
        b, c, h, w = x.shape
        axes = torch.stack((x.flatten(2), x.transpose(2, 3).flatten(2)), dim=1)
        seq = torch.cat((axes, axes.flip(-1)), dim=1)
        u = F.silu(self.conv(seq.flatten(0, 1))[..., :h * w]).reshape_as(seq)
        params = torch.einsum("bkdl,kpd->bkpl", u, self.x_proj)
        dt, B, C = params.split((self.rank, self.state_size, self.state_size), dim=2)
        delta = torch.einsum("bkrl,kdr->bkdl", dt, self.dt_proj) + self.dt_bias[..., None]
        args = (u, delta, -self.A_log.float().exp(), B, C, self.D.float())
        if self.training and torch.is_grad_enabled() and (not u.is_cuda or selective_scan_fn is None):
            y = checkpoint(selective_scan, *args, use_reentrant=False)
        else:
            y = selective_scan(*args)
        y = y[:, :2] + y[:, 2:].flip(-1)
        rows = y[:, 0].reshape(b, c, h, w)
        cols = y[:, 1].reshape(b, c, w, h).transpose(2, 3)
        return rows + cols


class VSSBlock(nn.Module):
    def __init__(self, channels, state_size):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.expand = nn.Linear(channels, 2 * channels)
        self.scan = SS2D(channels, state_size)
        self.out_norm = nn.LayerNorm(channels)
        self.proj = nn.Linear(channels, channels)

    def forward(self, x):
        v, gate = self.expand(self.norm(x.permute(0, 2, 3, 1))).chunk(2, -1)
        y = self.scan(v.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return x + self.proj(self.out_norm(y) * F.silu(gate)).permute(0, 3, 1, 2)


def conv_bn(in_channels, out_channels, kernel=3, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=dilation * (kernel // 2),
                  dilation=dilation, bias=False),
        nn.BatchNorm2d(out_channels)
    )


class CMBI(nn.Module):
    def __init__(self, channels, state_size):
        super().__init__()
        self.branches = nn.ModuleList([
            conv_bn(channels, channels, 7, 1),
            conv_bn(channels, channels, 5, 2),
            conv_bn(channels, channels, 3, 3)
        ])
        self.mix = nn.Conv2d(channels * 3, channels, 1)
        self.vmamba = VSSBlock(channels, state_size)
        self.feedback = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.Sigmoid())
        self.fuse = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, x):
        textures = torch.cat([F.relu(branch(x) + x) for branch in self.branches], dim=1)
        local = self.mix(textures)
        context = self.vmamba(local)
        refined = local * self.feedback(context)
        return x + self.fuse(torch.cat((refined, context), dim=1))


class MEM(nn.Module):
    def __init__(self, low, high):
        super().__init__()
        self.spatial = nn.Conv2d(low, 3 * low // 4, 1)
        self.semantic = nn.Conv2d(high, high // 2, 1)
        self.fuse = nn.Conv2d(3 * low // 4 + high // 2, low, 1)

    def forward(self, low, high):
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((self.spatial(low), self.semantic(high)), dim=1))


class EEM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        k = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        sobel = torch.stack((k, k.t())).unsqueeze(1).repeat(channels, 1, 1, 1)
        self.register_buffer("sobel", sobel)
        self.refine = nn.Sequential(
            conv_bn(channels, channels), nn.ReLU(),
            conv_bn(channels, channels), nn.ReLU()
        )

    def forward(self, x):
        b, c, h, w = x.shape
        smooth = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        grad = F.conv2d(F.pad(smooth, (1, 1, 1, 1), mode="replicate"), self.sobel, groups=c)
        edges = torch.linalg.vector_norm(grad.reshape(b, c, 2, h, w), dim=2)
        return x + self.refine(edges)


class AttentionRecalibration(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(4, channels // 4)
        self.foreground = nn.Conv2d(channels, 1, 1)
        self.excitation = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.ReLU(),
            nn.Conv2d(hidden, channels, 1), nn.Sigmoid()
        )
        self.spatial = nn.Conv2d(channels, 1, 3, padding=1)

    def log_attention(self, features, mask):
        scores = self.spatial(features * mask)
        return F.log_softmax(scores.flatten(2).float(), dim=-1).reshape_as(scores)

    def forward(self, features):
        mask = self.foreground(features).sigmoid()
        pooled = (features * mask).mean((2, 3), keepdim=True)
        calibrated = features * self.excitation(pooled)
        return calibrated, mask, self.log_attention(features, mask)


class CMEN(nn.Module):
    def __init__(self, width=32, state_size=8):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError("Width must be a positive multiple of four")
        self.width = width
        self.state_size = state_size
        dims = [width * 2 ** i for i in range(4)]
        self.encoder = nn.ModuleList(
            nn.Sequential(conv_bn(src, dst), CMBI(dst, state_size))
            for src, dst in zip([4] + dims[:-1], dims)
        )
        self.pool = nn.MaxPool2d(2)
        self.mem = nn.ModuleList(MEM(dims[i], dims[i + 1]) for i in (2, 1, 0))
        self.eem = nn.ModuleList(EEM(c) for c in reversed(dims[:-1]))
        self.attention = AttentionRecalibration(width)
        self.head = nn.Conv2d(width, 4, 1)

    def features(self, x):
        skips = []
        for stage in self.encoder[:-1]:
            x = stage(x)
            skips.append(x)
            x = self.pool(x)
        x = self.encoder[-1](x)
        for skip, mem, eem in zip(reversed(skips), self.mem, self.eem):
            x = eem(mem(skip, x))
        return x

    def segment(self, features, calibrated, log_attention):
        scale = (log_attention + math.log(features.size(2) * features.size(3))).sigmoid()
        logits = self.head(features + calibrated * scale.to(features.dtype))
        tissue = logits.float().softmax(1)
        return tissue[:, 1:].flip(1).cumsum(1).flip(1)

    def forward(self, x):
        features = self.features(x)
        calibrated, _, log_attention = self.attention(features)
        return self.segment(features, calibrated, log_attention)


class PrototypeLibrary(nn.Module):
    def __init__(self, channels, temperature=0.1, distance_weight=0.2):
        super().__init__()
        self.vectors = nn.Parameter(torch.empty(4, channels))
        nn.init.normal_(self.vectors, std=channels ** -0.5)
        self.temperature = temperature
        self.distance_weight = distance_weight
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def initialize(self, teacher, train_loader):
        if self.initialized.item():
            raise RuntimeError("The prototype library has already been initialized")
        teacher.eval()
        device = self.vectors.device
        sums = torch.zeros_like(self.vectors, dtype=torch.float64)
        counts = sums.new_zeros(4)
        for x, labels in train_loader:
            target = brats_regions(labels.to(device))
            features = teacher.features(x.to(device))
            calibrated, _, _ = teacher.attention(features)
            masks = torch.cat((target, 1 - target[:, :1]), dim=1)
            sums += torch.einsum("bkhw,bchw->kc", masks, calibrated.float())
            counts += masks.sum((0, 2, 3))
        if (counts == 0).any():
            absent = [name for name, count in zip(PROTOTYPES, counts) if count == 0]
            raise ValueError(f"Missing prototype regions in training split: {absent}")
        self.vectors.copy_(sums / counts[:, None])
        self.initialized.fill_(True)

    def similarities(self, features):
        queries = F.normalize(features.float(), dim=1)
        keys = F.normalize(self.vectors.float(), dim=1)
        return F.conv2d(queries, keys[:, :, None, None]) / self.temperature

    def query(self, features):
        weights = self.similarities(features).softmax(dim=1)
        return torch.einsum("bkhw,kc->bchw", weights, self.vectors.float())

    def alignment(self, features, target, foreground):
        pixels = features.permute(0, 2, 3, 1)[foreground].float()
        if not pixels.numel():
            return features.sum() * 0.0
        positives = target.permute(0, 2, 3, 1)[foreground].float()
        weights = positives / positives.sum(dim=1, keepdim=True).clamp_min(1)
        prototypes = self.vectors.float()
        scores = F.normalize(pixels, dim=1) @ F.normalize(prototypes, dim=1).T
        log_prob = F.log_softmax(scores / self.temperature, dim=1)
        distance = torch.cdist(pixels, prototypes[:3], p=3)
        return (weights * (-log_prob[:, :3] + self.distance_weight * distance)).sum(1).mean()

    def diversity(self):
        p = F.normalize(self.vectors.float(), dim=1)
        sim = p @ p.T
        return sim.sum() - sim.diagonal().sum()


class FAASP(nn.Module):
    def __init__(self, width=32, state_size=8):
        super().__init__()
        self.student = CMEN(width, state_size)
        self.library = PrototypeLibrary(width)
        self.fusion = nn.Sequential(conv_bn(2 * width, width, 1), nn.ReLU())

    def predict_features(self, features):
        calibrated, mask, log_attention = self.student.attention(features)
        prior = self.library.query(features)
        update = self.fusion(torch.cat((calibrated, prior.to(calibrated.dtype)), 1))
        return self.student.segment(features + mask * update, calibrated, log_attention)

    def forward(self, x):
        return self.predict_features(self.student.features(x))

    def distillation_loss(self, teacher, full, partial, labels, threshold=0.0):
        target = brats_regions(labels)
        with torch.no_grad():
            teacher.eval()
            teacher_features = teacher.features(full)
            _, mask, log_teacher = teacher.attention(teacher_features)
        features = self.student.features(partial)
        prediction = self.predict_features(features)
        log_student = self.student.attention.log_attention(features, mask)
        foreground = (target[:, 0] > 0) & (mask[:, 0] > threshold)
        seg = focal_tversky(prediction, target)
        attn = attention_loss(log_student, log_teacher)
        proto = self.library.alignment(features, target, foreground)
        div = self.library.diversity()
        total = seg + 0.5 * attn + 0.3 * proto + 0.1 * div
        return {"total": total, "seg": seg, "attn": attn, "proto": proto, "div": div}


def attention_loss(log_student, log_teacher):
    mse = (log_student.exp() - log_teacher.exp()).square().flatten(1).sum(1).mean()
    kl = F.kl_div(log_teacher, log_student, reduction="batchmean", log_target=True)
    return mse + kl


def focal_tversky(prob, target, alpha=0.3, beta=0.7, gamma=4 / 3, eps=1e-6):
    dims = (0, 2, 3)
    tp = (prob * target).sum(dims)
    fp = (prob * (1 - target)).sum(dims)
    fn = ((1 - prob) * target).sum(dims)
    score = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return (1 - score).clamp_min(1e-8).pow(1 / gamma).sum()


def augment(x, y):
    b = x.size(0)
    angles = torch.empty(b, device=x.device).uniform_(-math.pi / 18, math.pi / 18)
    flip = torch.where(torch.rand(b, device=x.device) < 0.5, -1., 1.)
    c, s, z = angles.cos(), angles.sin(), torch.zeros_like(angles)
    matrix = torch.stack((c * flip, -s, z, s * flip, c, z), dim=1).reshape(b, 2, 3)
    grid = F.affine_grid(matrix, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", align_corners=False)
    return x + 0.01 * torch.randn_like(x), y


@torch.no_grad()
def predict_volume(model, volume, batch_size=8, missing=(), size=224):
    if volume.ndim != 4 or volume.shape[1] != 4:
        raise ValueError("A volume must have shape [slices,4,height,width]")
    model.eval()
    device = next(model.parameters()).device
    outputs = []
    for x in volume.split(batch_size):
        x = drop_modalities(x.to(device).float(), missing)
        x = F.interpolate(x, (size, size), mode="bilinear", align_corners=False)
        prediction = model(x)
        outputs.append(F.interpolate(prediction, volume.shape[-2:], mode="bilinear",
                                     align_corners=False).cpu())
    return torch.cat(outputs, dim=0)


def volume_dice(prob, labels):
    pred = prob >= 0.5
    truth = brats_regions(labels).bool()
    dims = (0, 2, 3)
    total = pred.sum(dims) + truth.sum(dims)
    return (2 * (pred & truth).sum(dims) + 1e-6) / (total + 1e-6)


def load_tensors(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class SliceDataset(torch.utils.data.Dataset):
    def __init__(self, folder, size):
        self.files = sorted(folder.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"Expected training slice files in {folder}")
        self.size = (size, size)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        sample = load_tensors(self.files[index])
        x, y = sample["image"].float(), sample["mask"]
        if x.ndim != 3 or x.size(0) != 4:
            raise ValueError("Expected normalized training slices [4,H,W]")
        x = F.interpolate(x[None], self.size, mode="bilinear", align_corners=False)
        y = F.interpolate(brats_regions(y[None]), self.size, mode="nearest")
        return x[0], y[0]


def fit(model, dataset, validation, args, teacher=None):
    stage_two = teacher is not None
    epochs = args.student_epochs if stage_two else args.teacher_epochs
    batch_size = args.student_batch if stage_two else args.teacher_batch
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=args.workers)
    if stage_two:
        teacher.eval().requires_grad_(False)
        model.library.initialize(teacher, DataLoader(dataset, batch_size=batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5 if stage_two else 1e-4,
                                  betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-5)
    warmup = 0 if stage_two else min(5, epochs)

    def schedule(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    best, stale = -math.inf, 0
    stage = "student" if stage_two else "teacher"
    destination = args.output / f"{stage}.pt"
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for x, target in loader:
            x, target = augment(x.to(args.device), target.to(args.device))
            optimizer.zero_grad(set_to_none=True)
            if stage_two:
                losses = model.distillation_loss(teacher, x, drop_modalities(x), target, args.threshold)
                loss = losses["total"]
            else:
                loss = focal_tversky(model(x), target)
            loss.backward()
            optimizer.step()
            running += loss.detach().item()
        scheduler.step()
        scores = []
        for path in validation:
            case = load_tensors(path)
            pred = predict_volume(model, case["image"], batch_size,
                                  args.missing if stage_two else (), args.size)
            scores.append(volume_dice(pred, case["mask"]))
        score = torch.stack(scores).mean().item()
        print(f"{stage} {epoch+1}/{epochs} loss={running/len(loader):.5f} val_dice={score:.5f}")
        if score > best:
            best, stale = score, 0
            torch.save({"model": model.state_dict(), "width": args.width,
                        "state_size": args.state_size, "stage": stage,
                        "size": args.size, "epoch": epoch + 1, "dice": score}, destination)
        else:
            stale += 1
            if not stage_two and stale >= 20:
                break
    model.load_state_dict(load_tensors(destination)["model"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="CMEN and FA-ASP reference implementation")
    parser.add_argument("mode", choices=["train", "predict", "check"], nargs="?", default="check")
    parser.add_argument("--data", type=Path, help="Folder with train/*.pt slices and val/*.pt volumes, each with image and mask")
    parser.add_argument("--output", type=Path, default=Path("runs/cmen"))
    parser.add_argument("--checkpoint", type=Path, help="Student or teacher checkpoint for prediction")
    parser.add_argument("--input", type=Path, help="Volume .pt with image [D,4,H,W] ordered T1,T1ce,T2,FLAIR")
    parser.add_argument("--missing", nargs="*", choices=MODALITIES, default=[])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--state-size", type=int, default=8)
    parser.add_argument("--teacher-epochs", type=int, default=200)
    parser.add_argument("--student-epochs", type=int, default=50)
    parser.add_argument("--teacher-batch", type=int, default=16)
    parser.add_argument("--student-batch", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if args.mode == "predict":
        if not args.input or not args.checkpoint:
            parser.error("predict requires --input and --checkpoint")
        state = load_tensors(args.checkpoint)
        network = FAASP if state["stage"] == "student" else CMEN
        model = network(state["width"], state["state_size"])
        model.load_state_dict(state["model"])
        volume = load_tensors(args.input)["image"]
        prob = predict_volume(model.to(args.device), volume, args.student_batch,
                              args.missing, state["size"])
        args.output.mkdir(parents=True, exist_ok=True)
        torch.save({"probabilities": prob, "regions": REGIONS, "mask": prob >= 0.5},
                   args.output / f"{args.input.stem}_prediction.pt")
        return
    if args.mode == "check":
        teacher = CMEN(args.width, args.state_size).to(args.device).eval().requires_grad_(False)
        student = FAASP(args.width, args.state_size).to(args.device)
        x = torch.randn(2, 4, 32, 32, device=args.device)
        y = torch.randint(0, 4, (2, 32, 32), device=args.device)
        student.library.initialize(teacher, [(x, y)])
        losses = student.distillation_loss(teacher, x, drop_modalities(x), y)
        losses["total"].backward()
        student.eval()
        with torch.no_grad():
            pred = student(drop_modalities(x[:1], ("T1ce", "FLAIR")))
        assert torch.isfinite(losses["total"]) and torch.isfinite(pred).all()
        assert (pred[:, :-1] >= pred[:, 1:]).all()
        assert student.library.vectors.grad is not None
        assert all(p.grad is None for p in teacher.parameters())
        print("Synthetic check:", tuple(pred.shape), REGIONS)
        print("Student parameters:", sum(p.numel() for p in student.parameters()))
        return
    if not args.data:
        parser.error("train requires --data")
    dataset = SliceDataset(args.data / "train", args.size)
    validation = sorted((args.data / "val").glob("*.pt"))
    if not validation:
        parser.error("Expected one validation file per patient in val/")
    args.output.mkdir(parents=True, exist_ok=True)
    teacher = CMEN(args.width, args.state_size).to(args.device)
    fit(teacher, dataset, validation, args)
    student = FAASP(args.width, args.state_size).to(args.device)
    fit(student, dataset, validation, args, teacher)


if __name__ == "__main__":
    main()

