# Eğitim süresi ve epoch

Kural: en fazla 10 epoch; her epoch sonunda dev ölçülür, dev skoru 2 epoch üst üste iyileşmezse eğitim durur ve dev'de en iyi epoch'un ağırlığı saklanır. Bu yüzden çalışan epoch = en iyi epoch + 2 olur (üst sınıra ulaşılmadıysa). Süreler tek GPU'da, sıralı koşulardan; her epoch'a dev değerlendirmesi dahildir. GPU: NVIDIA GeForce RTX 5060 Ti.

## Final koşular (seçilen öğrenme oranı)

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

## Model başına özet

| Model | Bir seed (ATE+ASC, ort.) | Epoch başına (ort.) | Çalışan epoch aralığı | Tepe eğitim VRAM | Koşu sayısı (arama dahil) | Toplam GPU süresi |
|---|---|---|---|---|---|---|
| BERTurk | 8.6 dk | 41 sn | 5–8 | 2.52 GiB | 11 | 0.74 sa |
| XLM-RoBERTa | 14.6 dk | 58 sn | 6–9 | 4.49 GiB | 10 | 1.13 sa |
| mmBERT | 17.4 dk | 80 sn | 4–9 | 5.59 GiB | 10 | 1.32 sa |
| ModernBERT-TR (ek) | 11.6 dk | 63 sn | 4–7 | 3.27 GiB | 10 | 1.03 sa |

## Öğrenme oranı araması (seed 42, dev)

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
