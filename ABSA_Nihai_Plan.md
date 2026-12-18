# Türkçe ABSA: Nihai Uygulama ve Deney Planı

**Tarih:** 14.12.2026 · **Donduruldu:** 17.12.2026 (veri kuralları, modeller, eğitim ve değerlendirme protokolü; hiçbir eğitim yapılmadan önce)
**Temel:** `ABSA_Proje_Uygulama_Plani_v5_Insan_Benchmark.md` (V5). Bu dosya V5'in yerine geçen uygulama planıdır; literatür eşleştirmesi için V5 §10 geçerlidir.
**Donanım:** RTX 5060 Ti **16 GB** (doğrulandı), Windows 11, Python 3.12.10, PyTorch 2.11 (CUDA 13.0), Transformers 5.9.0
**Eğitilecek encoder'lar:** BERTurk, XLM-RoBERTa, mmBERT-base. **Dış referans:** YTÜ ModernBERT-TR.
**Araştırma başlığı:** Türkçe Özellik Tabanlı Duygu Analizinde BERT, RoBERTa ve ModernBERT Tabanlı Transformer Modellerinin Karşılaştırmalı Değerlendirilmesi

---

## 1. Karar

**Proje uygulanabilir.** V5'in ana tasarımı (iki aşamalı ATE + ASC, üç encoder, bir hazır referans, üç ana metrik) korunur. V5 olduğu gibi uygulanırsa sonradan deneyi değiştirmek zorunda bırakacak noktalar vardı; bunlar §3'te düzeltildi.

| Soru | Cevap |
|---|---|
| Veri hazır mı? | Evet, ama kısa bir ön işleme şart (§4). |
| GPU yeterli mi? | Evet. En ağır model (mmBERT-base) 16 batch, 256 token ile yaklaşık 6,2 GB ayırıyor. |
| İki BERT yapısı ile ABSA kurulabilir mi? | Evet (§5). |
| Metrikler uygun mu? | Evet; "en iyi model" karar kuralı eklendi (§7). |
| Arayüz mümkün mü? | Evet. V5'te eksik olan test seti inceleme ekranı eklendi (§9). |

### Sistem ne yapar, ne yapmaz

Sistem yorumdaki **her kelimeyi** olumlu/olumsuz/nötr diye etiketlemez. Metinde açıkça geçen **değerlendirme hedeflerini** bulur ve her birinin duygusunu verir.

```text
"Kargo hızlı ama ürün kalitesiz"   ->  Kargo: olumlu, ürün: olumsuz
                                       ("hızlı" ve "kalitesiz" etiketlenmez)
"Bence kesinlikle uzak durulmalı"  ->  boş liste (hedef metinde geçmiyor)
```

---

## 2. Doğrulananlar (14.12.2026)

### 2.1 Veri

- Üç JSONL dosyası resmi Hub sürümüyle birebir aynı. Sabitlenen sürüm: `ytu-ce-cosmos/absa-tr@530528cc10b8c73161516254aa1ccf44f8981691` (lisans: CC BY-SA 4.0).
- Satır ve aspect sayıları README ile uyumlu: 11.993 / 688 / 3.350 cümle.
- Tekrarlanan ID veya metin yok; train/dev/test arasında metin ve ID çakışması yok (küçük harf ve boşluk normalizasyonu ile kontrol edildi; yakın kopyalar aranmadı).
- Tüm açık `span` değerleri metinde birebir geçiyor.

### 2.2 Modeller ve GPU

Eğitim adımı rastgele girdiyle, BF16 ve AdamW ile ölçüldü. Değerler tepe *allocated* bellektir (GiB); masaüstü uygulamaları ayrıca yaklaşık 1,5 GB kullanıyor.

| Model | Parametre | 16×128 | 32×128 | 16×256 | Adım süresi (16×256) |
|---|---:|---:|---:|---:|---:|
| BERTurk | 110M | 2,24 | 3,00 | 3,00 | 90 ms |
| XLM-RoBERTa-base | 278M | 4,20 | 4,87 | 4,87 | 171 ms |
| mmBERT-base | 308M | 4,94 | 6,15 | 6,17 | 199 ms |
| YTÜ ModernBERT-TR (yalnız çıkarım) | 149M | – | – | – | tepe 0,59 |

Ölçüm token-classification head'i ile yapıldı; aynı encoder kullanıldığı için ASC için de benzer bellek beklenir.

**Süre tahmini:** 3 seed eğitimi ve öğrenme oranı araması için kabaca **4–8 GPU saati**. Bu, ölçülen adım sürelerinden hesaplanmış bir tahmindir, garanti değildir.
**Disk:** Yalnız en iyi ağırlıklar saklanırsa 18 checkpoint yaklaşık 17 GB (boş alan 116 GB).

### 2.3 Doğrulanmayanlar

Henüz gerçek eğitim yapılmadı; ulaşılacak skorlar bilinmiyor. V5'teki literatür DOI'leri kontrol edilmedi. V5'in andığı `ABSA_10_Makale_SLR_v2_Dogrulanmis.md` proje klasöründe yok.

---

## 3. V5'te yapılan değişiklikler

| # | V5'teki durum | Sorun (ölçüldü) | Nihai karar |
|---|---|---|---|
| 1 | Sözcük sınırına uymayan veya tekrarlanan span'lar karantinaya | Testte 543/3350 cümle (%16), dev'de 124/688 (%18) elenirdi. Başlıca nedenler Türkçe ekler (`firma` → `firmaya`) ve tekrarlanan hedefler. | Deterministik onarım (§4). Hiçbir split'te cümle elenmez. |
| 2 | `max_length=128` | XLM-RoBERTa girdileri 234, mmBERT 225 token'a çıkıyor. | **256**, dinamik padding. Ölçülen tüm girdiler sığıyor. |
| 3 | GPU 8/16 GB belirsiz, gradient accumulation | Kart 16 GB. | Tüm modellerde **batch 16, accumulation yok**. |
| 4 | Encoder listesinde mDeBERTa | Araştırmacı kararı: yerine XLM-RoBERTa. | Başlıkta "DeBERTa" yerine "RoBERTa". Ağırlıklar açıkça `float32` yüklenir. |
| 5 | `encode_ate` eksik sözcükte "truncation" hatası verir | BERTurk, XLM-RoBERTa ve YTÜ tokenizer'ları yalnız `U+200D` içeren "sözcükler" için token üretmiyor; kod çökerdi. | Görünmez biçim karakterleri (Unicode `Cf`) sözcük sayılmaz. |
| 6 | Kurulumda `sentencepiece`, `protobuf`, `seqeval`, `datasets`, `gradio` | Seçilen tokenizer'lar ek paket olmadan yükleniyor. | Yalnız `pytest` ve `matplotlib` eklenir. |
| 7 | Nötr için sınıf ağırlığı "isteğe bağlı" | Nötr train'de %3,5, testte %6,4. Sonradan eklemek tüm ASC eğitimlerini tekrarlatır. | Eğitimden önce tek pilotla karar verilip dondurulur (§6). |
| 8 | "En fazla 5 epoch, gerekirse 10" | Kural belirsiz. | En fazla **10 epoch**, patience 2. |
| 9 | "Hangi model en iyi" için kural yok; çok dilli iki modelin kıyası yok | Sonuca göre yorum değiştirme riski. | Karar kuralı, üç ikili kıyas, 10.000 bootstrap tekrarı (§7). |
| 10 | Gradio, yalnız serbest metin | Test setini gözle inceleme isteğini karşılamıyor. | Streamlit; test gezgini + canlı tahmin (§9). |
| 11 | `seqeval`, `datasets`, ayrı YTÜ adaptörü, çok sayıda script | Gereksiz karmaşıklık. | Tek decoder ve metrik kodu, yerel JSONL, tek model kaydı (§8). |

---

## 4. Veri ön işleme (tüm modeller için ortak, bir kez)

Ham dosyalar değiştirilmez; çıktı `data/processed/` altına yazılır.

1. **Sözcük bölme:** `\w+|[^\w\s]`; yalnız `Cf` karakterlerinden oluşan parçalar atılır. Metin küçültülmez, normalize edilmez, Türkçe karakterler düzeltilmez.
2. **Örtük aspect** (`span=null`): ATE ve ASC dışında. Cümle korunur; açık hedefi yoksa boş gold ile ATE/E2E'de kalır (testte 556 cümle).
3. **Konum seçimi:** Span'ın tam sözcük sınırlarına uyan geçişleri; yoksa sözcük başında başlayanlar; o da yoksa tüm geçişler aday olur. Uzun hedefler önce yerleştirilir ve her hedef **ilk boş adaya** konur; adayların hepsi doluysa span'ın diğer geçişleri aynı öncelikle denenir. Böylece "kulaklık pedleri … kulaklık ağır" cümlesindeki iki hedef ayrı ayrı korunur.
4. **Sözcüğe genişletme:** Sözcüğün ortasında biten hedef tüm sözcüğe genişler (`paket` → `paketi`).
5. **Belirsiz tekrarlar:** Eğitimde seçilmeyen diğer geçişler ATE'de `-100` alır (model ne ödüllendirilir ne cezalandırılır). Dev ve testte maskeleme yoktur: gold yalnız seçilen konumdur, diğer geçişi bulmak fazladan tahmin sayılır. Kural bütün modellere aynı uygulanır; etkisi metin tabanlı F1 ile gösterilir (§7.1).
6. **Çelişkili etiket:** Bir cümlede aynı hedef metni farklı polaritelerle etiketlenmişse ASC aynı girdi için zıt cevaplar görür. Bu hedefler ATE'de kalır, **ASC eğitimine girmez** (`polarity = null`); nötre çevrilmez. Yalnız train'de vardır: 36 cümle, 51 hedef. Dev ve testte yoktur; çıkarsa kod hata verir.
7. **Eleme:** Geçersiz anotasyon veya çözülemeyen örtüşme kalırsa cümle elenir ve `data/processed/audit.json` dosyasına yazılır. Mevcut veride böyle cümle yoktur.

### Beklenen çıktı (kabul testi)

| Split | Cümle (kalan / toplam) | ATE hedefi | ASC hedefi | Nötr | Sözcüğe genişletilen anotasyon | Belirsiz tekrar |
|---|---:|---:|---:|---:|---:|---:|
| train | 11.993 / 11.993 | 13.405 | 13.354 | 460 | 321 | 255 |
| dev | 688 / 688 | 1.039 | 1.039 | 62 | 74 | 43 |
| test | 3.350 / 3.350 | 4.994 | 4.994 | 318 | 347 | 175 |

Son iki sütun, onarım öncesi anotasyon sayılarıdır. Nötr sayısı ASC hedefleri içindir. Cümle, hedef ve nötr sayıları `tests/test_data.py` içinde sabittir; veri değişirse test başarısız olur.

**Etkisi (raporda yazılacak):** Gold hedefler ekli sözcük biçimini içerebilir ve tekrarlanan hedeflerde konum seçimi bir varsayımdır. Skorlar YTÜ'nün yayımladığı skorlarla doğrudan karşılaştırılamaz.

### Bilinen veri sınırlılıkları

- Train etiketleri tek LLM'den, dev/test etiketleri üç farklı LLM'in uzlaşısından geliyor ve dev/test zor örnek ağırlıklı.
- Dev küçük (688 cümle, 62 nötr hedef); checkpoint seçimi gürültülü olabilir.
- README nötr sınıfını tanımlamıyor. Train örneklerinde nötr üç anlamda geçiyor: görüş yok, ortalama, iyi ve kötü bir arada. Etiketlere dokunulmaz; raporda sınırlılık olarak yazılır.
- Testteki 4.994 açık hedefin 1.901'i (%38) train'de aynı yüzey biçimiyle yok. Bu, "görülmemiş hedef" alt grubunu anlamlı kılar.

---

## 5. Model tasarımı

```text
yorum ──► [1] ATE: encoder + token sınıflandırma (O, B-ASP, I-ASP)
              │  bulunan her hedef için
              ▼
          [2] ASC: aynı mimarinin ayrı bir kopyası + cümle sınıflandırma
              girdi: (yorum, hedef)  ──► negative / neutral / positive
```

- İki model aynı önceden eğitilmiş ağırlıktan **bağımsız** başlatılır.
- ASC eğitimde gold hedef alır; uçtan uca testte yalnız ATE'nin bulduğu hedefleri alır.
- ASC girdisi düz cümle çiftidir; hedef işaretleme (`<ASP>`) yapılmaz.
- Etiket sırası: `O=0, B-ASP=1, I-ASP=2` ve `negative=0, neutral=1, positive=2` (YTÜ checkpoint'leriyle aynı).
- Decoder: B olmadan gelen I yok sayılır. Validation, test ve arayüz aynı fonksiyonu kullanır.

| Kısa ad | Hub kimliği | Sabit sürüm (commit) | Eğitim |
|---|---|---|---|
| `berturk` | `dbmdz/bert-base-turkish-cased` | `b6e1de16c983e0f2c70664591ea3f22810072608` | Evet |
| `xlmr` | `FacebookAI/xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` | Evet |
| `mmbert` | `jhu-clsp/mmBERT-base` | `c5955035435e2bf121cde7f3c8863ef52ff35d82` | Evet |
| `ytu` (ATE) | `ytu-ce-cosmos/modernbert-tr-absa-extraction` | `91e25ef961d51991a7c92ed95c794d7afac24523` | Hayır |
| `ytu` (ASC) | `ytu-ce-cosmos/modernbert-tr-absa-polarity` | `d7ff005a43b3f2213653c32e1e7c805b231d7b9a` | Hayır |

**Yorum sınırı:** Modeller boyut, dil kapsamı, tokenizer ve ön eğitim bakımından farklı. Sonuç "hangi **checkpoint** bu görevde daha iyi" sorusunu cevaplar, "hangi mimari üstün" sorusunu tek başına cevaplamaz. YTÜ modeli ek veriyle eğitildiği için ayrı satırda, dış referans olarak raporlanır.

---

## 6. Eğitim protokolü (dondurulacak)

| Ayar | Değer |
|---|---|
| Fine-tuning | Tüm ağırlıklar |
| Batch / accumulation | 16 / yok |
| Max length (girdi) | 256 |
| Optimizer | AdamW, weight decay 0,01 |
| Schedule | linear, warmup %10 |
| Epoch | en fazla 10, early stopping patience 2 |
| Seçim metriği | ATE: dev span F1; ASC: dev macro-F1 |
| Precision | float32 ağırlık, BF16 autocast |
| Seeds | 42, 123, 2026 |

**256 token neyin sınırı:** Modele verilen girdinin uzunluğudur; metin üretilmediği için ayrı bir çıktı sınırı yoktur. ATE her girdi token'ı için bir etiket, ASC her (yorum, hedef) çifti için tek sınıf verir.

| Model | Veri setindeki en uzun girdi (token, train+dev+test) |
|---|---:|
| BERTurk | 173 |
| mmBERT-base | 225 |
| XLM-RoBERTa | 234 |

Veri setinde kesilme olmaz; eğitim ve değerlendirme kodu bunu kontrol eder ve aşılırsa hata verir. Arayüze yazılan daha uzun yorumlar cümle sınırlarından parçalanarak işlenir, sessizce kesilmez.

**Sıra (test setine bakılmadan):**

1. **Sınıf ağırlığı kararı:** BERTurk ASC, seed 42, LR 2e-5. Düz cross-entropy ile ters frekansın karekökü ağırlıklı cross-entropy karşılaştırılır. Dev macro-F1'i yüksek olan **tüm ASC eğitimlerinde** kullanılır; eşitlikte ağırlıksız. ATE ağırlıksızdır.
2. **Öğrenme oranı:** Her model ve görev için {1e-5, 2e-5, 4e-5}, seed 42, dev'de seçim. Eşitlikte 2e-5; 2e-5 eşitliğe girmiyorsa küçük olan LR.
3. **Final:** Seçilen ayarlarla 3 model × 2 görev × 3 seed = **18 checkpoint**. Arama sırasındaki seed 42 koşusu aynı ayarla yapıldıysa final koşu sayılır.
4. Seed'ler aynı numarayla eşleştirilir (ATE-42 + ASC-42).

1–3. adımları `python -m absa.experiment` sırayla yürütür; kararlar `results/selection.json` dosyasına yazılır. Başarısız koşu aynı seed ile bir kez tekrarlanır ve günlüğü `runs/_logs/` altında kalır. Her koşu klasörüne `config`, seed, model ve veri sürümü, epoch logları ve süre yazılır.

---

## 7. Değerlendirme

### 7.1 Metrikler

| Düzey | Metrik | Rol |
|---|---|---|
| **Uçtan uca** | (hedef konumu + polarite) çift micro-F1 | **Ana metrik** |
| ATE | exact span P / R / F1 | Ana |
| ASC (gold hedefle) | macro-F1, sınıf bazında P / R / F1, confusion matrix | Ana |
| Ek | Metin tabanlı çift F1 (cümle içinde hedef metni + polarite) | Tekrarlanan hedef varsayımının etkisini gösterir |
| Ek | Cümle tam eşleşme oranı, ASC accuracy | Destekleyici |
| Kaynak | Tepe VRAM, eğitim süresi, gecikme p50/p95 | Maliyet |

Accuracy tek başına kullanılmaz: olumlu sınıf baskın olduğu için yanıltır. Metin tabanlı F1'de küçük harfe çevirme Türkçe kuralıyla yapılır (`I→ı`, `İ→i`).

### 7.2 "En iyi encoder" karar kuralı

1. Sıralama, testte 3 seed'in ortalama **uçtan uca çift F1** değerine göre yapılır (`ort ± örneklem SD`).
2. Üç ikili kıyas (BERTurk–XLM-RoBERTa, BERTurk–mmBERT, XLM-RoBERTa–mmBERT) için 10.000 tekrarlı, cümle düzeyinde eşleştirilmiş bootstrap güven aralığı hesaplanır. Her tekrarda aynı cümle listesi iki modele uygulanır ve 3 seed'in F1 ortalaması alınır. Üç kıyas için Bonferroni düzeltmesi yapılır (%98,3 aralık).
3. Aralık sıfırı içermiyorsa "üstün", içeriyorsa **"belirgin fark yok"** yazılır. Fark yoksa maliyet (VRAM, gecikme) ayrıca tartışılır.
4. Bootstrap test cümlesi örnekleme belirsizliğini ölçer, eğitim rastlantısını değil. Seed'ler arası SD modeller arası farktan büyükse sonuç temkinli yorumlanır.

Test seti, tüm ayarlar dondurulduktan sonra değerlendirilir. Tüm tahminler `results/predictions/*.jsonl` olarak saklanır; aşağıdaki analizler bu dosyalardan yeniden eğitimsiz üretilir.

**Alt gruplar (önceden sabit):** Açıklayıcıdır; model sıralamasını değiştirmez ve ayrıca anlamlılık testi yapılmaz.

| Alt grup | Tanım | Testteki büyüklük | Metrik |
|---|---|---:|---|
| Tek hedef | 1 açık hedef | 1.411 cümle | çift F1 |
| Çoklu aynı | en az 2 hedef, hepsi aynı polarite | 851 cümle | çift F1 |
| Çoklu karışık | en az 2 hedef, en az 2 farklı polarite | 532 cümle | çift F1 |
| Hedefsiz | açık hedef yok | 556 cümle | cümle başına yanlış bulunan hedef |
| Olumsuzluk | veri setinin `negation` işareti ("değil", "hiç", "-ma" gibi ifadeler; olumsuz sınıfla aynı şey değil) | 332 cümle | çift F1, ASC macro-F1 |
| Domain | ecommerce / movie / supplement | – | çift F1 |
| Görülmemiş / görülmüş hedef | hedef metni (Türkçe küçük harfle) train'deki ATE hedeflerinde yok / var | 1.901 / 3.093 hedef | ATE ve çift recall, ASC macro-F1 |

Görülmemiş hedefte F1 yerine recall kullanılır, çünkü fazladan tahminler bu iki gruba ayrılamaz. README `negation` işaretinin nasıl üretildiğini açıklamadığı için bu grup yaklaşık kabul edilir.

**Gecikme ölçümü:** batch 1, seed 42 ile seçilmiş sabit 200 test cümlesi, 20 ısınma koşusu, model yükleme süresi hariç.

### 7.3 İnsan benchmark (40 yorum)

V5 §8.2'ye göre onarılmış test setinden tek hedef / çoklu aynı / çoklu karışık = **30 / 30 / 40** yorum seçildi (seed 42) ve sıraları karıştırıldı. **18.12.2026 kararı:** süre nedeniyle bu karışık sıranın **ilk 40 yorumu** etiketlenir (13 / 12 / 15; `config.yaml` → `human_size`). Hazırlık sırasında sohbette veya çıktılarda görünen 11 test cümlesi (`config.yaml` → `human_excluded_ids`) yalnız bu seçimden çıkarılır; 3.350 cümlelik ana testte kalır. Çıkarmadan sonra havuz: 1.406 / 847 / 531.

- Etiketleme, **model tahminleri ve test gezgini görülmeden** tamamlanır.
- Arayüzde kelime seçilir; böylece insan etiketleri §4'teki sözcük sınırı kuralıyla uyumlu olur.
- LLM etiketi, tabaka ve model çıktısı gösterilmez.
- Kurallar `app/kilavuz.md` dosyasındadır; önce dev'den 10 deneme yorumu etiketlenir, gerçek etiketleme başladıktan sonra kılavuz değişmez.
- Seçim 17.12.2026'da yapıldı (`data/human/manifest.json`). 40 yorum bitince etiketler `data/human/labels.jsonl` dosyasına bir kez yazılır ve ekran salt okunur olur.
- Aynı 40 ID, hem LLM hem insan referansıyla dört pipeline için değerlendirilir. 40 yorum küçük olduğu için sonuçlar betimsel verilir; anlamlılık testi ve alt grup kırılımı yapılmaz.
- Etiketleme sırasında araştırmacı, kendi etiketini kaydettikten sonra 1–16. ve 37. yorumların veri seti etiketlerini gördü; kayıtlı etiketler değiştirilmedi. Bu yorumlardan sonra verilen etiketler veri setinin üslubundan etkilenmiş olabilir. İnsan–LLM uyumu ayrıca yalnız cevabı görülmeyen 23 yorum için raporlanır.
- Tek anotatör olduğu için "gold standard" denmez. 30/30/40 dağılımı test setinin doğal dağılımı değildir.

---

## 8. Kod mimarisi

```text
absa_bert_project/
  config.yaml              # model sürümleri, eğitim ayarları, seed'ler, yollar
  requirements.txt
  data/
    raw/                   # train.jsonl, dev.jsonl, test.jsonl, README.md
    processed/             # onarılmış split'ler, audit.json
    human/                 # seçim manifesti, kör görevler, insan etiketleri
  absa/
    data.py                # okuma, sözcük bölme, onarım, ATE/ASC örnekleri
    models.py              # model kaydı; load_tokenizer(...), load_model(...)
    decode.py              # BIO -> hedef listesi
    metrics.py             # span F1, çift F1, macro-F1, bootstrap
    train.py               # python -m absa.train --model berturk --task ate --seed 42
    experiment.py          # §6 sırası: sınıf ağırlığı, LR araması, final koşular
    pipeline.py            # Pipeline.predict(metinler) -> hedef + polarite + skor
    evaluate.py            # tahmin dosyaları; --report: ana tablo, bootstrap, alt gruplar, hata analizi
    figures.py             # rapor grafikleri (results/figures/*.png)
    benchmark.py           # gecikme ve VRAM
    human.py               # seçim (100), etiketlenen ilk 40 ve insan–LLM uyumu
  app/
    demo.py                # streamlit: sonuç inceleme ve canlı tahmin
    annotate.py            # streamlit: kör etiketleme
    kilavuz.md             # etiketleme kuralları
  tests/                   # test_data, test_decode, test_metrics, test_human, test_pipeline, test_demo
  runs/{model}/{task}/lr{lr}[-sqrtw]/seed{n}/   # run.json + model/
  results/                 # predictions/, tablolar, grafikler
```

Kurallar:

- Tek `train.py`; ATE ve ASC farkı yalnız veri hazırlama, head ve metrik seçimindedir. Hugging Face `Trainer` kullanılır, sınıf ağırlığı için küçük bir loss fonksiyonu yeterlidir.
- YTÜ modeli `models.py` içinde yalnız bir kayıt satırıdır; aynı pipeline'dan geçer.
- Değerlendirme ve arayüz aynı `Pipeline` sınıfını kullanır. Tahmin float32 ile yapılır; eğitim sırasındaki dev ölçümü BF16'dır, bu yüzden küçük farklar olabilir. Raporlanan dev ve test skorları `evaluate.py` çıktısıdır.
- Yalnız en iyi model ağırlığı saklanır (`save_only_model=True`, `save_total_limit=1`).

**Ortam:** Sistem kurulumunu bozmamak ve mevcut CUDA'lı PyTorch'u yeniden indirmemek için:

```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\Activate.ps1
python -m pip install pytest matplotlib
```

Kullanılan sürümler `requirements.txt` içinde elle sabitlenmiştir; `pip freeze` ile üzerine yazılmaz.

---

## 9. Arayüz

| Sekme | İçerik |
|---|---|
| **Test gezgini** | Test cümlesi seç / rastgele getir; filtre: domain, alt grup, yalnız hatalılar. Metinde renkli hedefler; gold ve her pipeline yan yana; doğru, fazla, kaçan, yanlış duygu işaretleri. Kayıtlı tahminleri okur. |
| **Canlı deneme** | Serbest Türkçe yorum, model ve seed seçimi, gerçek checkpoint ile tahmin. |
| **Sonuçlar** | Ana metrik tablosu, confusion matrix, VRAM ve gecikme. |

Renkler: olumlu yeşil, olumsuz kırmızı, nötr gri; etiket ayrıca yazıyla gösterilir. Softmax değeri "olasılık" değil "model skoru" diye adlandırılır. Gold etiketlerin LLM kaynaklı olduğu ekranda belirtilir.

---

## 10. Uygulama sırası

| Aşama | İş | Tamamlanma koşulu |
|---|---|---|
| 0 | Sanal ortam, klasör yapısı, model sürümleri | Dört modelin ATE ve ASC sürümleri (tokenizer + ağırlık) yükleniyor |
| 1 | `data.py`, `decode.py`, `metrics.py` ve testleri | §4 tablosundaki sayılar birebir çıkıyor; testler geçiyor |
| 2 | Seçim ve etiketleme arayüzü | Manifest donduruldu; etiketleme başladı |
| 3 | BERTurk pilot (ATE + ASC) ve demo iskeleti (dev ile) | 32 örnekte overfit oluyor; uçtan uca JSON ve ekran çalışıyor |
| 4 | Sınıf ağırlığı kararı ve LR araması | `config.yaml` donduruldu |
| 5 | 18 final checkpoint | Tüm koşular ve logları tamam |
| 6 | İnsan etiketlerini tamamla, sonra test değerlendirmesi | 40 etiket donduruldu; dört pipeline tahminleri kayıtlı |
| 7 | Gecikme/VRAM, bootstrap, alt gruplar, hata analizi | Tablolar ve grafikler üretildi |
| 8 | Arayüzü test seti ve tüm modellerle tamamla | Test gezgini ve canlı deneme çalışıyor |

**Zorunlu testler:** iki farklı polariteli hedef; çelişkili etiket; iç içe hedef; çok sözcüklü hedef; ekli sözcüğe genişletme; tekrarlanan hedef; `U+200D` içeren metin; boş gold ve boş tahmin; yanlış polaritenin hem FP hem FN sayılması; subword ve padding için `-100`; truncation olmaması.

**Kapsam dışı (ana deney bitmeden eklenmez):** örtük aspect, birleşik BIO-polarite modeli, hedef işaretleme, ATE–ASC çapraz kombinasyonları, LoRA.

---

## 11. Riskler

| Risk | Önlem |
|---|---|
| Nötr F1 düşük kalır | Beklenen bir durum; sınıf bazında raporla, sonradan ayar değiştirme |
| Modeller arasında belirgin fark çıkmaz | Geçerli bir sonuç; §7.2 kuralı bunu kapsıyor |
| Eğitimde NaN loss | float32 yükleme ve BF16; aşama 3'te her encoder için tek batch ile kontrol et |
| Eğitim sırasında bellek hatası | Başka GPU uygulamalarını kapat. Küçük microbatch gerekirse effective batch 16 korunur ve belgelenir |
| Kör etiketleme bozulur | Aşama 6 tamamlanmadan test gezgini açılmaz |

---

## 12. Ek deney: ModernBERT-TR (18.12.2026, eğitimden önce donduruldu)

**Neden:** Ana deneyde YTÜ hazır modeli duyguda (ASC) bizim modellerden iyi çıktı. YTÜ modelleri `ytu-ce-cosmos/modernbert-tr-base` üzerine ABSA-TR'ye ek veriyle (çevrilmiş M-ABSA; ASC için ayrıca 11.470 giyim yorumu) eğitildi. Bu ek deney, aynı temel encoder'ı **yalnız ABSA-TR ve bu planın kurallarıyla** eğiterek iki soruyu cevaplar:

1. Türkçe ModernBERT, aynı koşullarda BERTurk, XLM-RoBERTa ve mmBERT'e göre nerede durur?
2. YTÜ'nün üstünlüğü encoder'dan mı, ek veri ve ayarlardan mı geliyor?

**Dürüstlük notu:** Bu bölüm ana test sonuçları görüldükten sonra, ama bu modelin hiçbir eğitimi başlamadan yazıldı ve git geçmişine eğitimden önce işlendi. Bu modelin hiçbir seçimi test setini kullanmaz.

**Model:** `ytu-ce-cosmos/modernbert-tr-base`, revizyon `d16b9da8f7dc0eadf8946255ee5f38042bdf59c2`, Apache-2.0, 149 M parametre. Head, `transformers`'ın standart sınıflandırma head'idir (config varsayılanı mean pooling; mmBERT ile aynı). 256 token sınırı yeterlidir: en uzun ATE girdisi 157, en uzun ASC girdisi 162 token. 32 örnekle overfit kontrolü geçti.

**Protokol (§6 ile birebir aynı, hiçbir değişiklik yok):**

- Sınıf ağırlığı: ana deneyin kararı (ağırlıksız) aynen kullanılır.
- LR araması: {1e-5, 2e-5, 4e-5}, seed 42, dev ile seçilir. Eşitlik kuralı §6'daki gibidir.
- Final: seçilen LR ile seed 123 ve 2026.
- Diğer ayarlar aynıdır: batch 16, max_length 256, AdamW, weight decay 0,01, %10 warmup, ≤10 epoch, patience 2, BF16 autocast.
- Komut: `python -m absa.experiment`. Var olan koşular atlanır, yalnız bu model eğitilir.
- Dev sonucu ne çıkarsa çıksın, test bir kez değerlendirilir ve sonuç raporlanır. Kötü sonuç gizlenmez, ayar değiştirilip tekrar denenmez.

**Değerlendirme:**

- Metrikler §7.1'deki gibidir. §7.2'deki üç ana kıyas ve ana sonuç **değişmez**.
- Ek kıyaslar, uçtan uca F1 üzerinden, eşleştirilmiş bootstrap ile yapılır (10.000 tekrar, 3 seed ortalaması, Bonferroni ile %98,3 aralık): ModernBERT-TR − BERTurk, ModernBERT-TR − XLM-RoBERTa, ModernBERT-TR − mmBERT.
- ModernBERT-TR ile YTÜ arasındaki fark betimsel verilir, çünkü YTÜ'de tek checkpoint var. Bu fark ek veri ve ayarların toplam etkisini gösterir; tek bir nedene bağlanmaz.
- Alt gruplar, maliyet ölçümü ve 40 yorumluk insan benchmark'ı aynı yöntemle bu model için de hesaplanır (betimsel).
- Sonuçlar raporda ve README'de **"ek deney"** başlığıyla verilir.
