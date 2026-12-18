# Mimari

Her sistem **iki ayrı fine-tune edilmiş modelden** oluşur. İkisi aynı ön eğitimli encoder'dan başlar; ağırlıkları ayrıdır ve ayrı eğitilir. Tahminde önce ATE modeli hedefleri bulur, sonra ASC modeli her hedef için bir kez çalışır.

- **ATE (hedef bulma):** girdi sözcüklere bölünmüş yorumdur. Her token için `O` / `B-ASP` / `I-ASP` tahmin edilir. Bir sözcüğün etiketi ilk alt-sözcüğünden okunur; diğer alt-sözcükler ve özel tokenlar loss'a girmez (-100).

- **ASC (duygu):** girdi cümle çiftidir: (yorum, hedef metni), yani `[CLS] yorum [SEP] hedef [SEP]` (tokenizer'ın kendi özel tokenlarıyla). Çıktı olumsuz / nötr / olumlu'dur.

- Ortak: en fazla 256 token, kesme yok; ağırlıklar float32, eğitimde BF16 autocast, tahmin float32.

## Encoder gövdesi

| Model | Mimari | Tokenizer, sözlük | Katman | Gizli boyut | Attention head | FFN boyutu | En uzun konum | Encoder parametresi |
|---|---|---|---|---|---|---|---|---|
| BERTurk | BERT: post-norm, öğrenilen mutlak konum gömmesi, tam attention | WordPiece, 32,000 | 12 | 768 | 12 | 3072 | 512 | 110 M |
| XLM-RoBERTa | XLM-RoBERTa: post-norm, öğrenilen mutlak konum gömmesi, tam attention | Unigram, 250,002 | 12 | 768 | 12 | 3072 | 514 | 277 M |
| mmBERT | ModernBERT: pre-norm, RoPE, 128 token yerel + her 3. katmanda global attention, GLU FFN | BPE, 256,000 | 22 | 768 | 12 | 1152 | 8,192 | 307 M |
| ModernBERT-TR (ek) | ModernBERT: pre-norm, RoPE, 128 token yerel + her 3. katmanda global attention, GLU FFN | WordPiece, 50,008 | 22 | 768 | 12 | 1152 | 8,192 | 149 M |
| YTÜ (referans) | ModernBERT: pre-norm, RoPE, 128 token yerel + her 3. katmanda global attention, GLU FFN | WordPiece, 50,008 | 22 | 768 | 12 | 1152 | 8,192 | 149 M |

Encoder parametresinin büyük kısmı sözlük gömmesidir: XLM-RoBERTa ve mmBERT'in 250 bin+ token'lık çok dilli sözlükleri bu yüzden parametreyi artırır.

## Görev head'leri

| Model | ATE head | ATE head parametresi | ASC head | ASC head parametresi | Pipeline toplamı (2 model) |
|---|---|---|---|---|---|
| BERTurk | her token: dropout → linear(768→3) | 2,307 | [CLS] → pooler: linear(768→768) + tanh → dropout → linear(768→3) | 592,899 | 221 M |
| XLM-RoBERTa | her token: dropout → linear(768→3) | 2,307 | <s> → dropout → linear(768→768) + tanh → dropout → linear(768→3) | 592,899 | 556 M |
| mmBERT | her token: linear(768→768) + gelu + LayerNorm → dropout → linear(768→3) | 592,899 | mean pooling → linear(768→768) + gelu + LayerNorm → dropout → linear(768→3) | 592,899 | 615 M |
| ModernBERT-TR (ek) | her token: linear(768→768) + silu + LayerNorm → dropout → linear(768→3) | 592,899 | mean pooling → linear(768→768) + silu + LayerNorm → dropout → linear(768→3) | 592,899 | 299 M |
| YTÜ (referans) | her token: linear(768→768) + silu + LayerNorm → dropout → linear(768→3) | 592,899 | mean pooling → linear(768→768) + silu + LayerNorm → dropout → linear(768→3) | 592,899 | 299 M |
