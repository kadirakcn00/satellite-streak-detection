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

### Rastgeleleştirme

Her görüntünün parametreleri [`sim/config.yaml`](sim/config.yaml) içindeki aralıklardan örneklenir: gökyüzü parlaklığı, eğim, okuma gürültüsü, seeing (PSF FWHM), yıldız sayısı ve iz sayısı (0–3). İz parlaklığı piksel başına tepe SNR olarak tanımlanır ve 1–20 arasında log-uniform örneklenir, böylece zor (sönük) örnekler veri setinde bol bulunur. İzler görüntü kenarından taşabilir; görünen kısım etiketlenir ve `truncated` olarak işaretlenir. Görüntülerin yaklaşık %25'inde hiç iz yoktur.

![Rastgele örnekler](docs/step1_2_grid.png)

![SNR'a göre iz görünürlüğü](docs/step1_2_snr_strip.png)

```bash
pip install -r requirements.txt
python3 sim/sky_sim.py --seed 42                       # tek görüntü + doğrulama görseli
python3 sim/sky_sim.py --seed 0 --n 12 --grid          # 12 rastgele görüntü + özet grid
python3 sim/sky_sim.py --snr-strip                     # SNR karşılaştırması
```

## Gözlem konumu (simülasyon)

DAG — Doğu Anadolu Gözlemevi, Karakaya Tepe, Erzurum (~3170 m)
