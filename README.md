# Uydu İzi Tespiti ve Yörünge Tahmini

Teleskop görüntülerinde uydu izlerini tespit eden ve tespit edilen izi gerçek uydularla eşleştirip yörüngesini tahmin eden bir sistem.

```
Simüle teleskop → sentetik gökyüzü görüntüleri (otomatik etiketli)
               → tespit modeli → iz parametreleri
               → TLE/SGP4 ile uydu eşleştirme → kimlik + yörünge tahmini
```

## Durum

| Adım | İçerik | Durum |
|---|---|---|
| 1 | Sentetik görüntü üretici (arka plan, gürültü, yıldızlar, uydu izleri, şaşırtmacalar, otomatik etiket) | 🚧 Devam ediyor |
| 2 | Tespit: klasik baseline (Hough) + derin öğrenme modeli, karşılaştırma | ⏳ |
| 3 | TLE/SGP4 ile uydu kimliği ve yörünge tahmini | ⏳ |
| 4 | Gerçek arşiv görüntüleriyle test | ⏳ |
| 5 | ROS 2 + Gazebo: alt-az teleskop montürü ile uydu takibi | ⏳ |

## Sentetik görüntü üretici

Her görüntü fiziksel katmanların toplamıdır: gökyüzü arka planı, Gauss PSF'li yıldızlar (güç yasası parlaklık dağılımı), PSF ile bulanıklaşmış uydu izi, Poisson foton gürültüsü + okuma gürültüsü. Her nesnenin gerçek konumu bilindiği için etiketler (uç noktalar, bounding box, piksel maskesi) otomatik üretilir.

![Adım 1.1 doğrulama](docs/step1_1_check.png)

```bash
pip install -r requirements.txt
python3 sim/sky_sim.py --seed 42 --out data/sample
```

## Gözlem konumu (simülasyon)

DAG — Doğu Anadolu Gözlemevi, Karakaya Tepe, Erzurum (~3170 m)
