# Test sonuçları (3350 cümle)

Eğitilen modellerde 3 seed ortalaması ± örneklem SD. YTÜ hazır modeldir (tek koşu, ek veriyle eğitilmiş); sıralamaya girmez. Gold etiketler LLM kaynaklıdır.

## Ana tablo

| Model | Uçtan uca F1 | Kesinlik | Duyarlılık | ATE F1 | ASC macro-F1 | ASC doğruluk | Metin tabanlı çift F1 | Tam eşleşen cümle |
|---|---|---|---|---|---|---|---|---|
| BERTurk | 0.590 ± 0.004 | 0.583 ± 0.009 | 0.597 ± 0.004 | 0.659 ± 0.001 | 0.724 ± 0.005 | 0.883 ± 0.007 | 0.598 ± 0.005 | 0.387 ± 0.001 |
| XLM-RoBERTa | 0.587 ± 0.005 | 0.603 ± 0.009 | 0.571 ± 0.010 | 0.657 ± 0.008 | 0.680 ± 0.001 | 0.872 ± 0.003 | 0.593 ± 0.004 | 0.384 ± 0.003 |
| mmBERT | 0.573 ± 0.004 | 0.593 ± 0.009 | 0.554 ± 0.006 | 0.637 ± 0.005 | 0.690 ± 0.022 | 0.880 ± 0.002 | 0.579 ± 0.005 | 0.374 ± 0.005 |
| ModernBERT-TR (ek) | 0.605 ± 0.008 | 0.614 ± 0.008 | 0.595 ± 0.008 | 0.661 ± 0.009 | 0.724 ± 0.003 | 0.898 ± 0.002 | 0.612 ± 0.009 | 0.404 ± 0.005 |
| YTÜ (referans) | 0.591 | 0.609 | 0.574 | 0.643 | 0.744 | 0.900 | 0.596 | 0.403 |

## ASC sınıf bazında F1 (gold hedeflerle)

| Model | Olumsuz | Nötr | Olumlu |
|---|---|---|---|
| BERTurk | 0.884 ± 0.004 | 0.355 ± 0.014 | 0.933 ± 0.003 |
| XLM-RoBERTa | 0.864 ± 0.004 | 0.250 ± 0.009 | 0.925 ± 0.002 |
| mmBERT | 0.879 ± 0.006 | 0.261 ± 0.060 | 0.929 ± 0.001 |
| ModernBERT-TR (ek) | 0.897 ± 0.003 | 0.333 ± 0.009 | 0.941 ± 0.003 |
| YTÜ (referans) | 0.901 | 0.386 | 0.943 |

## İkili kıyas: uçtan uca F1 farkı (eşleştirilmiş bootstrap, 10.000 tekrar, Bonferroni %98,3 aralık)

| Kıyas | Fark | %98,3 aralık | Karar |
|---|---|---|---|
| BERTurk − XLM-RoBERTa | +0.0029 | [-0.0067, +0.0125] | belirgin fark yok |
| BERTurk − mmBERT | +0.0170 | [+0.0075, +0.0270] | üstün: BERTurk |
| XLM-RoBERTa − mmBERT | +0.0141 | [+0.0047, +0.0233] | üstün: XLM-RoBERTa |

## Ek deney (plan §12): ModernBERT-TR, yalnız ABSA-TR ile aynı protokol

Ana kıyas ve sonuç değişmez. Aynı bootstrap, ayrı Bonferroni ailesi (%98,3).

| Kıyas | Fark | %98,3 aralık | Karar |
|---|---|---|---|
| ModernBERT-TR (ek) − BERTurk | +0.0152 | [+0.0062, +0.0237] | üstün: ModernBERT-TR (ek) |
| ModernBERT-TR (ek) − XLM-RoBERTa | +0.0180 | [+0.0085, +0.0276] | üstün: ModernBERT-TR (ek) |
| ModernBERT-TR (ek) − mmBERT | +0.0322 | [+0.0232, +0.0413] | üstün: ModernBERT-TR (ek) |

## Alt gruplar (betimsel; sıralamayı değiştirmez)

Uçtan uca çift F1:

| Alt grup | Cümle | BERTurk | XLM-RoBERTa | mmBERT | ModernBERT-TR (ek) | YTÜ (referans) |
|---|---|---|---|---|---|---|
| Tek hedef | 1411 | 0.551 ± 0.009 | 0.546 ± 0.006 | 0.534 ± 0.005 | 0.573 ± 0.007 | 0.563 |
| Çoklu aynı | 851 | 0.650 ± 0.005 | 0.650 ± 0.009 | 0.633 ± 0.008 | 0.661 ± 0.009 | 0.642 |
| Çoklu karışık | 532 | 0.588 ± 0.006 | 0.579 ± 0.004 | 0.571 ± 0.006 | 0.599 ± 0.009 | 0.583 |
| Olumsuzluk | 332 | 0.500 ± 0.007 | 0.498 ± 0.016 | 0.507 ± 0.026 | 0.522 ± 0.016 | 0.527 |
| Domain: ecommerce | 1230 | 0.614 ± 0.007 | 0.607 ± 0.007 | 0.589 ± 0.007 | 0.620 ± 0.011 | 0.620 |
| Domain: movie | 953 | 0.547 ± 0.008 | 0.551 ± 0.006 | 0.540 ± 0.009 | 0.574 ± 0.008 | 0.548 |
| Domain: supplement | 1167 | 0.606 ± 0.003 | 0.599 ± 0.004 | 0.587 ± 0.003 | 0.618 ± 0.009 | 0.604 |

Olumsuzluk cümlelerinde ASC macro-F1: BERTurk 0.655 ± 0.019, XLM-RoBERTa 0.626 ± 0.016, mmBERT 0.649 ± 0.025, ModernBERT-TR (ek) 0.678 ± 0.021, YTÜ (referans) 0.650

Hedefsiz cümleler (556):

| Model | Cümle başına yanlış hedef | Yanlış hedef bulunan cümle oranı |
|---|---|---|
| BERTurk | 0.411 ± 0.045 | 0.360 ± 0.036 |
| XLM-RoBERTa | 0.364 ± 0.027 | 0.317 ± 0.022 |
| mmBERT | 0.394 ± 0.035 | 0.347 ± 0.030 |
| ModernBERT-TR (ek) | 0.360 ± 0.034 | 0.316 ± 0.030 |
| YTÜ (referans) | 0.320 | 0.293 |

Görülmemiş / görülmüş hedef (1901 / 3093 hedef):

| Model | ATE recall görülmemiş | ATE recall görülmüş | Çift recall görülmemiş | Çift recall görülmüş | ASC macro-F1 görülmemiş | ASC macro-F1 görülmüş |
|---|---|---|---|---|---|---|
| BERTurk | 0.474 ± 0.012 | 0.786 ± 0.006 | 0.417 ± 0.009 | 0.707 ± 0.001 | 0.716 ± 0.020 | 0.728 ± 0.005 |
| XLM-RoBERTa | 0.436 ± 0.009 | 0.765 ± 0.018 | 0.386 ± 0.005 | 0.685 ± 0.013 | 0.668 ± 0.007 | 0.686 ± 0.006 |
| mmBERT | 0.396 ± 0.020 | 0.751 ± 0.015 | 0.346 ± 0.015 | 0.681 ± 0.013 | 0.670 ± 0.025 | 0.701 ± 0.021 |
| ModernBERT-TR (ek) | 0.434 ± 0.004 | 0.784 ± 0.017 | 0.395 ± 0.002 | 0.718 ± 0.015 | 0.708 ± 0.007 | 0.732 ± 0.008 |
| YTÜ (referans) | 0.416 | 0.754 | 0.378 | 0.695 | 0.725 | 0.754 |

## Hata analizi (hedef sayısı, seed ortalaması)

Gold hedefler: doğru / yanlış duygu / sınırı kayan / tamamen kaçan. Tahminler: sınırı kayan / tamamen fazla.

| Model | Doğru | Yanlış duygu | Sınır hatası (gold) | Kaçan | Sınır hatası (tahmin) | Fazla |
|---|---|---|---|---|---|---|
| BERTurk | 2980 | 353 | 417 | 1243 | 441 | 1343 |
| XLM-RoBERTa | 2853 | 341 | 367 | 1433 | 379 | 1159 |
| mmBERT | 2765 | 311 | 393 | 1525 | 407 | 1183 |
| ModernBERT-TR (ek) | 2973 | 277 | 385 | 1360 | 405 | 1185 |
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
| BERTurk | 221 | 16.9 | 22.8 | 0.85 | 8.6 | 2.52 |
| XLM-RoBERTa | 556 | 16.5 | 23.2 | 2.10 | 14.6 | 4.49 |
| mmBERT | 615 | 32.9 | 42.0 | 2.36 | 17.4 | 5.59 |
| ModernBERT-TR (ek) | 299 | 31.8 | 39.2 | 1.18 | 11.6 | 3.27 |
| YTÜ (referans) | 299 | 32.0 | 40.7 | 1.18 | – | – |

## Mimari

Her sistem **iki ayrı fine-tune edilmiş modelden** oluşur. İkisi aynı ön eğitimli encoder'dan başlar; ağırlıkları ayrıdır ve ayrı eğitilir. Tahminde önce ATE modeli hedefleri bulur, sonra ASC modeli her hedef için bir kez çalışır.

- **ATE (hedef bulma):** girdi sözcüklere bölünmüş yorumdur. Her token için `O` / `B-ASP` / `I-ASP` tahmin edilir. Bir sözcüğün etiketi ilk alt-sözcüğünden okunur; diğer alt-sözcükler ve özel tokenlar loss'a girmez (-100).

- **ASC (duygu):** girdi cümle çiftidir: (yorum, hedef metni), yani `[CLS] yorum [SEP] hedef [SEP]` (tokenizer'ın kendi özel tokenlarıyla). Çıktı olumsuz / nötr / olumlu'dur.

- Ortak: en fazla 256 token, kesme yok; ağırlıklar float32, eğitimde BF16 autocast, tahmin float32.

### Encoder gövdesi

| Model | Mimari | Tokenizer, sözlük | Katman | Gizli boyut | Attention head | FFN boyutu | En uzun konum | Encoder parametresi |
|---|---|---|---|---|---|---|---|---|
| BERTurk | BERT: post-norm, öğrenilen mutlak konum gömmesi, tam attention | WordPiece, 32,000 | 12 | 768 | 12 | 3072 | 512 | 110 M |
| XLM-RoBERTa | XLM-RoBERTa: post-norm, öğrenilen mutlak konum gömmesi, tam attention | Unigram, 250,002 | 12 | 768 | 12 | 3072 | 514 | 277 M |
| mmBERT | ModernBERT: pre-norm, RoPE, 128 token yerel + her 3. katmanda global attention, GLU FFN | BPE, 256,000 | 22 | 768 | 12 | 1152 | 8,192 | 307 M |
| ModernBERT-TR (ek) | ModernBERT: pre-norm, RoPE, 128 token yerel + her 3. katmanda global attention, GLU FFN | WordPiece, 50,008 | 22 | 768 | 12 | 1152 | 8,192 | 149 M |
| YTÜ (referans) | ModernBERT: pre-norm, RoPE, 128 token yerel + her 3. katmanda global attention, GLU FFN | WordPiece, 50,008 | 22 | 768 | 12 | 1152 | 8,192 | 149 M |

Encoder parametresinin büyük kısmı sözlük gömmesidir: XLM-RoBERTa ve mmBERT'in 250 bin+ token'lık çok dilli sözlükleri bu yüzden parametreyi artırır.

### Görev head'leri

| Model | ATE head | ATE head parametresi | ASC head | ASC head parametresi | Pipeline toplamı (2 model) |
|---|---|---|---|---|---|
| BERTurk | her token: dropout → linear(768→3) | 2,307 | [CLS] → pooler: linear(768→768) + tanh → dropout → linear(768→3) | 592,899 | 221 M |
| XLM-RoBERTa | her token: dropout → linear(768→3) | 2,307 | <s> → dropout → linear(768→768) + tanh → dropout → linear(768→3) | 592,899 | 556 M |
| mmBERT | her token: linear(768→768) + gelu + LayerNorm → dropout → linear(768→3) | 592,899 | mean pooling → linear(768→768) + gelu + LayerNorm → dropout → linear(768→3) | 592,899 | 615 M |
| ModernBERT-TR (ek) | her token: linear(768→768) + silu + LayerNorm → dropout → linear(768→3) | 592,899 | mean pooling → linear(768→768) + silu + LayerNorm → dropout → linear(768→3) | 592,899 | 299 M |
| YTÜ (referans) | her token: linear(768→768) + silu + LayerNorm → dropout → linear(768→3) | 592,899 | mean pooling → linear(768→768) + silu + LayerNorm → dropout → linear(768→3) | 592,899 | 299 M |

## Eğitim süresi ve epoch

Kural: en fazla 10 epoch; her epoch sonunda dev ölçülür, dev skoru 2 epoch üst üste iyileşmezse eğitim durur ve dev'de en iyi epoch'un ağırlığı saklanır. Bu yüzden çalışan epoch = en iyi epoch + 2 olur (üst sınıra ulaşılmadıysa). Süreler tek GPU'da, sıralı koşulardan; her epoch'a dev değerlendirmesi dahildir. GPU: NVIDIA GeForce RTX 5060 Ti.

### Final koşular (seçilen öğrenme oranı)

Hücre: çalışan epoch (en iyi epoch) · süre.

| Model | Görev | LR | Seed 42 | Seed 123 | Seed 2026 |
|---|---|---|---|---|---|
| BERTurk | Hedef bulma | lr1e-05 | 7 (5) · 4.5 dk | 6 (4) · 3.7 dk | 5 (3) · 3.2 dk |
| BERTurk | Duygu | lr2e-05 | 7 (5) · 5.1 dk | 5 (3) · 3.5 dk | 8 (6) · 5.8 dk |
| XLM-RoBERTa | Hedef bulma | lr1e-05 | 6 (4) · 5.4 dk | 6 (4) · 5.5 dk | 9 (7) · 8.2 dk |
| XLM-RoBERTa | Duygu | lr1e-05 | 7 (5) · 7.3 dk | 9 (7) · 9.2 dk | 8 (6) · 8.3 dk |
| mmBERT | Hedef bulma | lr4e-05 | 9 (7) · 11.3 dk | 5 (3) · 6.3 dk | 4 (2) · 5.0 dk |
| mmBERT | Duygu | lr2e-05 | 7 (5) · 10.1 dk | 9 (7) · 12.6 dk | 5 (3) · 7.0 dk |
| ModernBERT-TR (ek) | Hedef bulma | lr2e-05 | 4 (2) · 4.0 dk | 7 (5) · 6.9 dk | 4 (2) · 4.0 dk |
| ModernBERT-TR (ek) | Duygu | lr4e-05 | 7 (5) · 7.8 dk | 5 (3) · 5.6 dk | 6 (4) · 6.7 dk |

### Model başına özet

| Model | Bir seed (ATE+ASC, ort.) | Epoch başına (ort.) | Çalışan epoch aralığı | Tepe eğitim VRAM | Koşu sayısı (arama dahil) | Toplam GPU süresi |
|---|---|---|---|---|---|---|
| BERTurk | 8.6 dk | 41 sn | 5–8 | 2.52 GiB | 11 | 0.74 sa |
| XLM-RoBERTa | 14.6 dk | 58 sn | 6–9 | 4.49 GiB | 10 | 1.13 sa |
| mmBERT | 17.4 dk | 80 sn | 4–9 | 5.59 GiB | 10 | 1.32 sa |
| ModernBERT-TR (ek) | 11.6 dk | 63 sn | 4–7 | 3.27 GiB | 10 | 1.03 sa |

### Öğrenme oranı araması (seed 42, dev)

Hücre: dev skoru · çalışan epoch (en iyi epoch). Seçilen oran kalın.

| Model | Görev | LR 1e-05 | LR 2e-05 | LR 4e-05 |
|---|---|---|---|---|
| BERTurk | Hedef bulma | **0.6816 · 7 (5)** | 0.6758 · 4 (2) | 0.6731 · 4 (2) |
| BERTurk | Duygu | 0.7114 · 7 (5) | **0.7244 · 7 (5)** | 0.7126 · 7 (5) |
| XLM-RoBERTa | Hedef bulma | **0.6759 · 6 (4)** | 0.6660 · 8 (6) | 0.6597 · 4 (2) |
| XLM-RoBERTa | Duygu | **0.6856 · 7 (5)** | 0.6827 · 7 (5) | 0.6608 · 6 (4) |
| mmBERT | Hedef bulma | 0.6482 · 5 (3) | 0.6498 · 5 (3) | **0.6535 · 9 (7)** |
| mmBERT | Duygu | 0.7124 · 6 (4) | **0.7190 · 7 (5)** | 0.6697 · 4 (2) |
| ModernBERT-TR (ek) | Hedef bulma | 0.6693 · 4 (2) | **0.6773 · 4 (2)** | 0.6723 · 4 (2) |
| ModernBERT-TR (ek) | Duygu | 0.7016 · 10 (9) | 0.7121 · 7 (5) | **0.7136 · 7 (5)** |

Ana deney toplamı (BERTurk, XLM-RoBERTa, mmBERT; sınıf ağırlığı kararı ve LR araması dahil): 31 koşu, 3.2 saat GPU süresi.

Ek deney (ModernBERT-TR): 10 koşu, 1.0 saat GPU süresi.
