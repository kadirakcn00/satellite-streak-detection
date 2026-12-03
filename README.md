# Uydu İzi Tespiti ve Yörünge Tahmini

Teleskop görüntülerindeki uydu izlerini tespit eden, izi gerçek uydularla eşleştirip yörüngesini tahmin eden bir sistem.

```
Simüle teleskop → etiketli sentetik görüntüler → tespit modeli → TLE/SGP4 eşleştirme → uydu kimliği + yörünge
```

## Durum

| Adım | İçerik | Durum |
|---|---|---|
| 1 | Sentetik görüntü üretici + 5000 görüntülük veri seti | ✅ |
| 2 | Tespit: Hough baseline ✅ + YOLO-OBB, karşılaştırma | 🚧 |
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

**Hough baseline** (test seti): precision 0.85, recall 0.97, F1 0.90, ~5 ms/görüntü. Uydu izlerini iyi buluyor ama meteor ve uçakları da uydu sanıyor; sınıf ayırt edemiyor.

![Hough boru hattı](docs/step2a_hough_pipeline.png)

## Kullanım

```bash
pip install -r requirements.txt
python3 sim/sky_sim.py --seed 0 --n 12 --grid          # örnek görüntüler
python3 sim/make_dataset.py --n 5000 --out data/dataset # veri seti
python3 sim/dataset_report.py --data data/dataset       # doğrulama + istatistik
python3 detect/hough_baseline.py --split test           # Hough değerlendirmesi
```

## Konum

Simülasyon gözlem konumu: DAG, Karakaya Tepe, Erzurum (~3170 m)
