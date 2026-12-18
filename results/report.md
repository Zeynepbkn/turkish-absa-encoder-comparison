# Test sonuçları (3350 cümle)

Eğitilen modellerde 3 seed ortalaması ± örneklem SD. YTÜ hazır modeldir (tek koşu, ek veriyle eğitilmiş); sıralamaya girmez. Gold etiketler LLM kaynaklıdır.

## Ana tablo

| Model | Uçtan uca F1 | Kesinlik | Duyarlılık | ATE F1 | ASC macro-F1 | ASC doğruluk | Metin tabanlı çift F1 | Tam eşleşen cümle |
|---|---|---|---|---|---|---|---|---|
| BERTurk | 0.590 ± 0.004 | 0.583 ± 0.009 | 0.597 ± 0.004 | 0.659 ± 0.001 | 0.724 ± 0.005 | 0.883 ± 0.007 | 0.598 ± 0.005 | 0.387 ± 0.001 |
| XLM-RoBERTa | 0.587 ± 0.005 | 0.603 ± 0.009 | 0.571 ± 0.010 | 0.657 ± 0.008 | 0.680 ± 0.001 | 0.872 ± 0.003 | 0.593 ± 0.004 | 0.384 ± 0.003 |
| mmBERT | 0.573 ± 0.004 | 0.593 ± 0.009 | 0.554 ± 0.006 | 0.637 ± 0.005 | 0.690 ± 0.022 | 0.880 ± 0.002 | 0.579 ± 0.005 | 0.374 ± 0.005 |
| YTÜ (referans) | 0.591 | 0.609 | 0.574 | 0.643 | 0.744 | 0.900 | 0.596 | 0.403 |

## ASC sınıf bazında F1 (gold hedeflerle)

| Model | Olumsuz | Nötr | Olumlu |
|---|---|---|---|
| BERTurk | 0.884 ± 0.004 | 0.355 ± 0.014 | 0.933 ± 0.003 |
| XLM-RoBERTa | 0.864 ± 0.004 | 0.250 ± 0.009 | 0.925 ± 0.002 |
| mmBERT | 0.879 ± 0.006 | 0.261 ± 0.060 | 0.929 ± 0.001 |
| YTÜ (referans) | 0.901 | 0.386 | 0.943 |

## İkili kıyas: uçtan uca F1 farkı (eşleştirilmiş bootstrap, 10.000 tekrar, Bonferroni %98,3 aralık)

| Kıyas | Fark | %98,3 aralık | Karar |
|---|---|---|---|
| BERTurk − XLM-RoBERTa | +0.0029 | [-0.0067, +0.0125] | belirgin fark yok |
| BERTurk − mmBERT | +0.0170 | [+0.0075, +0.0270] | üstün: BERTurk |
| XLM-RoBERTa − mmBERT | +0.0141 | [+0.0047, +0.0233] | üstün: XLM-RoBERTa |

## Alt gruplar (betimsel; sıralamayı değiştirmez)

Uçtan uca çift F1:

| Alt grup | Cümle | BERTurk | XLM-RoBERTa | mmBERT | YTÜ (referans) |
|---|---|---|---|---|---|
| Tek hedef | 1411 | 0.551 ± 0.009 | 0.546 ± 0.006 | 0.534 ± 0.005 | 0.563 |
| Çoklu aynı | 851 | 0.650 ± 0.005 | 0.650 ± 0.009 | 0.633 ± 0.008 | 0.642 |
| Çoklu karışık | 532 | 0.588 ± 0.006 | 0.579 ± 0.004 | 0.571 ± 0.006 | 0.583 |
| Olumsuzluk | 332 | 0.500 ± 0.007 | 0.498 ± 0.016 | 0.507 ± 0.026 | 0.527 |
| Domain: ecommerce | 1230 | 0.614 ± 0.007 | 0.607 ± 0.007 | 0.589 ± 0.007 | 0.620 |
| Domain: movie | 953 | 0.547 ± 0.008 | 0.551 ± 0.006 | 0.540 ± 0.009 | 0.548 |
| Domain: supplement | 1167 | 0.606 ± 0.003 | 0.599 ± 0.004 | 0.587 ± 0.003 | 0.604 |

Olumsuzluk cümlelerinde ASC macro-F1: BERTurk 0.655 ± 0.019, XLM-RoBERTa 0.626 ± 0.016, mmBERT 0.649 ± 0.025, YTÜ (referans) 0.650

Hedefsiz cümleler (556):

| Model | Cümle başına yanlış hedef | Yanlış hedef bulunan cümle oranı |
|---|---|---|
| BERTurk | 0.411 ± 0.045 | 0.360 ± 0.036 |
| XLM-RoBERTa | 0.364 ± 0.027 | 0.317 ± 0.022 |
| mmBERT | 0.394 ± 0.035 | 0.347 ± 0.030 |
| YTÜ (referans) | 0.320 | 0.293 |

Görülmemiş / görülmüş hedef (1901 / 3093 hedef):

| Model | ATE recall görülmemiş | ATE recall görülmüş | Çift recall görülmemiş | Çift recall görülmüş | ASC macro-F1 görülmemiş | ASC macro-F1 görülmüş |
|---|---|---|---|---|---|---|
| BERTurk | 0.474 ± 0.012 | 0.786 ± 0.006 | 0.417 ± 0.009 | 0.707 ± 0.001 | 0.716 ± 0.020 | 0.728 ± 0.005 |
| XLM-RoBERTa | 0.436 ± 0.009 | 0.765 ± 0.018 | 0.386 ± 0.005 | 0.685 ± 0.013 | 0.668 ± 0.007 | 0.686 ± 0.006 |
| mmBERT | 0.396 ± 0.020 | 0.751 ± 0.015 | 0.346 ± 0.015 | 0.681 ± 0.013 | 0.670 ± 0.025 | 0.701 ± 0.021 |
| YTÜ (referans) | 0.416 | 0.754 | 0.378 | 0.695 | 0.725 | 0.754 |

## Hata analizi (hedef sayısı, seed ortalaması)

Gold hedefler: doğru / yanlış duygu / sınırı kayan / tamamen kaçan. Tahminler: sınırı kayan / tamamen fazla.

| Model | Doğru | Yanlış duygu | Sınır hatası (gold) | Kaçan | Sınır hatası (tahmin) | Fazla |
|---|---|---|---|---|---|---|
| BERTurk | 2980 | 353 | 417 | 1243 | 441 | 1343 |
| XLM-RoBERTa | 2853 | 341 | 367 | 1433 | 379 | 1159 |
| mmBERT | 2765 | 311 | 393 | 1525 | 407 | 1183 |
| YTÜ (referans) | 2869 | 254 | 368 | 1503 | 380 | 1210 |

En çok kaçırılan / fazla bulunan hedefler (BERTurk, 3 seed toplamı):

| Kaçan | Sayı | Fazla | Sayı |
|---|---|---|---|
| ürün | 117 | ürün | 151 |
| film | 101 | film | 148 |
| kaliteli | 61 | etkisini | 67 |
| ürünü | 60 | faydasını | 66 |
| filmi | 35 | filmi | 54 |
| fiyatına | 27 | ürünü | 54 |
| pahalı | 27 | etkisi | 41 |
| filmin | 27 | bu | 33 |
| filmde | 25 | beden | 33 |
| filme | 22 | faydası | 26 |
| filmden | 19 | filme | 25 |
| hızlı | 18 | yapım | 24 |
| küçük | 18 | hediye | 18 |
| uyguna | 18 | urun | 18 |
| fiyata | 16 | filmdi | 18 |

## Maliyet (NVIDIA GeForce RTX 5060 Ti; gecikme: batch 1, 200 cümle, 20 ısınma, seed 42 modelleri, float32)

| Model | Parametre (M, ATE+ASC) | Gecikme p50 (ms) | Gecikme p95 (ms) | Tahmin tepe VRAM (GiB) | Eğitim süresi ATE+ASC (dk, seed ort.) | Eğitim tepe VRAM (GiB) |
|---|---|---|---|---|---|---|
| BERTurk | 221 | 15.9 | 21.5 | 0.85 | 8.6 | 2.52 |
| XLM-RoBERTa | 556 | 16.2 | 21.7 | 2.10 | 14.6 | 4.49 |
| mmBERT | 615 | 31.7 | 40.4 | 2.36 | 17.4 | 5.59 |
| YTÜ (referans) | 299 | 30.1 | 38.2 | 1.18 | – | – |
