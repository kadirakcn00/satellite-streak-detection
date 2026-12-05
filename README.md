# Uydu İzi Tespiti ve Yörünge Tahmini

Teleskop görüntülerindeki uydu izlerini tespit eden, izi gerçek uydularla eşleştirip yörüngesini tahmin eden bir sistem.

![Demo](docs/demo.gif)

```
Simüle teleskop → etiketli sentetik görüntüler → tespit modeli → TLE/SGP4 eşleştirme → uydu kimliği + yörünge
```

## Durum

| Adım | İçerik | Durum |
|---|---|---|
| 1 | Sentetik görüntü üretici + 5000 görüntülük veri seti | ✅ |
| 2 | Tespit: Hough baseline + YOLO-OBB, karşılaştırma | ✅ |
| 3 | TLE/SGP4 ile uydu kimliği ve yörünge tahmini | ⏳ |
| 4 | Gerçek arşiv görüntüleriyle test | ⏳ |
| 5 | ROS 2 + Gazebo ile teleskop montürü ve uydu takibi | ⏳ |

## Sentetik veri

Görüntüler fiziksel bir modelle üretilir: gökyüzü arka planı, PSF'li yıldızlar, Poisson + okuma gürültüsü. Uydu izlerinin yanında modeli yanıltmak için meteor, uçak, kozmik ışın ve sıcak piksel de eklenir. Etiketler otomatik üretilir.

![Sınıflar](docs/step1_3_gallery.png)

- **Veri seti:** 5000 görüntü (4000 / 500 / 500), yaklaşık 50 saniyede üretilir
- **Etiketler:** YOLO-OBB (yönlendirilmiş kutu), sınıf/instance maskeleri, JSON meta
- **Ayarlar:** tüm aralıklar [`sim/config.yaml`](sim/config.yaml) içinde

![Veri seti doğrulaması](docs/step1_4_obb_check.png)

## Tespit

| Yöntem (test seti) | Precision | Recall | F1 | Meteor/uçak → "uydu" hatası |
|---|---|---|---|---|
| Hough (klasik) | 0.85 | **0.97** | 0.90 | 59 |
| YOLO11n-OBB | **0.95** | 0.94 | **0.94** | **1** |

Hough düz çizgileri çok iyi buluyor ama ne olduklarını ayırt edemiyor; YOLO-OBB sınıf öğrendiği için yanlış alarmları üçte birine indiriyor.

![Karşılaştırma](docs/step2_compare.png)

## Kullanım

```bash
pip install -r requirements.txt
python3 sim/sky_sim.py --seed 0 --n 12 --grid          # örnek görüntüler
python3 sim/make_dataset.py --n 5000 --out data/dataset # veri seti
python3 sim/dataset_report.py --data data/dataset       # doğrulama + istatistik
python3 detect/hough_baseline.py --split test           # Hough değerlendirmesi
python3 detect/train_yolo.py --epochs 60                # YOLO-OBB eğitimi (torch + ultralytics)
python3 detect/yolo_predict.py --split test             # YOLO değerlendirmesi
python3 detect/make_demo.py                             # demo GIF
```
