"""
U-Net ile piksel düzeyinde segmentasyon (sıfırdan PyTorch).

U-Net: görüntüyü adım adım küçültüp (encoder) "ne var?" bilgisini çıkarır,
sonra tekrar büyütürken (decoder) encoder'daki aynı ölçekli özellikleri
kısayol bağlantılarıyla ekleyerek "nerede?" bilgisini geri kazanır. İnce
izler gibi küçük yapılar bu kısayollar sayesinde kaybolmaz.

Girdi : 16-bit ham görüntü (raw/), görüntü başına gürültüye göre normalize
Hedef : sınıf maskesi (masks_class/): 0 arka plan, 1 uydu, 2 meteor, 3 uçak,
        4 kozmik ışın, 5 sıcak piksel
Kayıp : ağırlıklı çapraz entropi + Dice. Piksellerin %99'u arka plan olduğu
        için düz çapraz entropi "her yer arka plan" demeye kayar; Dice kaybı
        her sınıfın maskesiyle örtüşmeyi ayrı ölçtüğü için küçük sınıfları korur.

Kullanım (.venv içinde):
    .venv/bin/python detect/unet.py --epochs 1 --limit 400 --name smoke   # deneme
    .venv/bin/python detect/unet.py --epochs 30 --name unet                # asıl eğitim
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

N_CLASSES = 6
CLASS_NAMES = ["arka plan", "uydu", "meteor", "uçak", "kozmik", "sıcak px"]


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, in_ch=1, n_classes=N_CLASSES, base=32, depth=4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]          # 32, 64, 128, 256, 512
        self.downs = nn.ModuleList([DoubleConv(in_ch, chs[0])] +
                                   [DoubleConv(chs[i], chs[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2)
                                  for i in reversed(range(depth))])
        self.dec = nn.ModuleList([DoubleConv(chs[i] * 2, chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for i, down in enumerate(self.downs):
            x = down(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()                                          # en dip (bottleneck)
        for up, dec in zip(self.ups, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], dim=1))          # kısayol bağlantısı
        return self.head(x)


# --------------------------------------------------------------------------
# Veri
# --------------------------------------------------------------------------
def normalize(raw: np.ndarray) -> np.ndarray:
    """
    Görüntü başına: medyanı çıkar, gürültüye (robust std) böl, asinh ile sıkıştır.
    Böylece gökyüzü parlaklığı ne olursa olsun girdi 'kaç sigma' cinsinden olur;
    asinh parlak yıldızları bastırır, sönük izleri ezmez.
    """
    img = raw.astype(np.float32)
    med = np.median(img)
    sig = 1.4826 * np.median(np.abs(img - med)) + 1e-3
    return (np.arcsinh((img - med) / sig / 3.0) / 3.0).astype(np.float32)


class SkyDataset(Dataset):
    def __init__(self, data: Path, split: str, augment=False, limit=None):
        self.data, self.split, self.augment = data, split, augment
        self.stems = sorted(p.stem for p in (data / "raw" / split).glob("*.png"))[:limit]

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        s = self.stems[i]
        x = normalize(cv2.imread(str(self.data / "raw" / self.split / f"{s}.png"),
                                 cv2.IMREAD_UNCHANGED))
        y = cv2.imread(str(self.data / "masks_class" / self.split / f"{s}.png"),
                       cv2.IMREAD_UNCHANGED).astype(np.int64)
        if self.augment:                       # gökyüzünün yönü yok: çevir + 90° döndür
            k = np.random.randint(4)
            x, y = np.rot90(x, k), np.rot90(y, k)
            if np.random.rand() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
        return torch.from_numpy(x.copy())[None], torch.from_numpy(y.copy())


# --------------------------------------------------------------------------
# Kayıp ve metrik
# --------------------------------------------------------------------------
def dice_loss(logits, target, eps=1.0):
    """Arka plan hariç her sınıf için 1 - Dice, sonra ortalama."""
    prob = logits.softmax(1)
    onehot = F.one_hot(target, N_CLASSES).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (prob * onehot).sum(dims)
    union = prob.sum(dims) + onehot.sum(dims)
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice[1:].mean()


@torch.no_grad()
def evaluate_iou(model, loader, device):
    """Sınıf başına IoU (kesişim / birleşim) tüm val seti üzerinden."""
    model.eval()
    inter = torch.zeros(N_CLASSES, device=device)
    union = torch.zeros(N_CLASSES, device=device)
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(x).argmax(1)
        for c in range(N_CLASSES):
            p, t = pred == c, y == c
            inter[c] += (p & t).sum()
            union[c] += (p | t).sum()
    return (inter / union.clamp(min=1)).tolist()


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/dataset"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32, help="ilk katmandaki kanal sayısı")
    ap.add_argument("--limit", type=int, default=None, help="deneme için train görüntü sınırı")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default="unet")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda"
    out = Path("runs/unet") / args.name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train.log", "w")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    train_ds = SkyDataset(args.data, "train", augment=True, limit=args.limit)
    val_ds = SkyDataset(args.data, "val", limit=None if args.limit is None else 100)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=args.workers,
                          pin_memory=True, drop_last=True, persistent_workers=True)
    val_dl = DataLoader(val_ds, args.batch, num_workers=args.workers, pin_memory=True)

    model = UNet(base=args.base).to(device).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    # Arka plan çok baskın: çapraz entropide ağırlığını düşür
    ce_w = torch.tensor([0.1, 1, 1, 1, 1, 1], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(        # kısa ısınma + kosinüs azalma
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    scaler = torch.amp.GradScaler("cuda")

    say(f"U-Net: {n_params / 1e6:.1f}M parametre | train {len(train_ds)} | val {len(val_ds)} | "
        f"{args.epochs} epoch x {len(train_dl)} adım | batch {args.batch}")
    best, history = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        for i, (x, y) in enumerate(train_dl, 1):
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                loss = F.cross_entropy(logits, y, weight=ce_w) + dice_loss(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()
            if i % 100 == 0:
                say(f"  epoch {ep} adım {i}/{len(train_dl)}  kayıp {run_loss / i:.4f}  "
                    f"({time.time() - t0:.0f} s)")
        iou = evaluate_iou(model, val_dl, device)
        streak_iou = float(np.mean(iou[1:4]))         # uydu, meteor, uçak
        is_best = streak_iou > best
        if is_best:
            best = streak_iou
            torch.save({"model": model.state_dict(), "base": args.base, "epoch": ep,
                        "val_iou": iou}, out / "best.pt")
        history.append({"epoch": ep, "loss": run_loss / len(train_dl), "val_iou": iou})
        say(f"epoch {ep:2d}/{args.epochs} | kayıp {run_loss / len(train_dl):.4f} | val IoU " +
            " ".join(f"{n}={v:.3f}" for n, v in zip(CLASS_NAMES, iou)) +
            f" | iz ort. {streak_iou:.3f}{' *en iyi*' if is_best else ''} | {time.time() - t0:.0f} s")
    json.dump(history, open(out / "history.json", "w"), indent=1)
    say(f"Bitti. En iyi iz IoU ort. {best:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
