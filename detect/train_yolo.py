"""
Adım 2b — YOLO-OBB eğitimi.

YOLO-OBB: YOLO'nun yönlendirilmiş kutu (oriented bounding box) sürümü. Her nesne
için merkez, genişlik, yükseklik ve dönme açısı tahmin eder; uzun ve çapraz
izleri eksene hizalı kutudan çok daha sıkı sarar.

Girdi: data/dataset/dataset.yaml (8-bit images/ + labels/ YOLO-OBB formatında)

Kullanım (.venv içinde):
    .venv/bin/python detect/train_yolo.py --epochs 3 --fraction 0.1 --name smoke   # deneme
    .venv/bin/python detect/train_yolo.py --epochs 60 --name obb_n                  # asıl eğitim
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/dataset/dataset.yaml"))
    ap.add_argument("--model", default="yolo11n-obb.pt", help="ön-eğitimli OBB modeli")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)    # 6 GB GPU için güvenli
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--fraction", type=float, default=1.0, help="train setinin kullanılan oranı")
    ap.add_argument("--name", default="obb_n")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        workers=args.workers,
        project="runs/obb",
        name=args.name,
        exist_ok=True,
        seed=0,
        patience=15,          # val iyileşmezse erken dur
        # Gökyüzünün "yukarısı" yok: her yöne çevirme serbest
        fliplr=0.5,
        flipud=0.5,
        degrees=0.0,          # döndürme kenarlarda boş alan yaratır, kapalı
        # Görüntüler gri tonlamalı: renk artırımları anlamsız
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.2,
        mosaic=1.0,
        close_mosaic=10,
        plots=True,
    )


if __name__ == "__main__":
    main()
