# Türkçe ABSA — Uygulama, kodlama ve deney planı

**Araştırma başlığı:** Türkçe Özellik Tabanlı Duygu Analizinde BERT, DeBERTa ve ModernBERT Tabanlı Transformer Modellerinin Karşılaştırmalı Değerlendirilmesi  
**English:** Comparative Evaluation of BERT, DeBERTa, and ModernBERT-Based Transformer Models for Turkish Aspect-Based Sentiment Analysis  
**Revizyon V5:** 14.12.2026 — Tek araştırmacılı 100 yorumluk insan etiketli benchmark zorunlu proje çıktısıdır. 30/30/40 tabakalı rastgele seçim, yerel etiketleme arayüzü ve dört pipeline için aynı-ID çift referans değerlendirmesi eklenmiştir. V4 ana eğitim protokolü korunmuştur.

**Donanım:** RTX 5060 Ti (8/16 GB sürümü henüz kesinleşmedi)  
**Eşlik eden literatür dosyası:** `ABSA_10_Makale_SLR_v2_Dogrulanmis.md` (P01–P10 referansları)

## 1. Araştırma amacı ve kapsamı

Bir Türkçe yorumdaki metinde açıkça geçen tüm aspect terimlerini çıkarmak ve her birine yönelik pozitif, negatif veya nötr polariteyi tahmin etmek. BERTurk, mDeBERTa ve mmBERT için ikişer bağımsız encoder checkpoint’i eğitilecek. YTÜ ModernBERT-TR’nin iki hazır fine-tuned checkpoint’i yeniden eğitim yapılmadan dördüncü pipeline olarak test edilecek. İlk model ATE (token classification), ikinci model ASC (sequence classification) görevini üstlenecek. Çıkarımda birinci modelin çıktısı ikinciye aktarılacak. Bu tasarım P01'in Türkçe pipeline yaklaşımı ve P02'nin extract-then-classify mantığıyla gerekçelendirilir; P04 hedefe koşullu girdi yaklaşımını destekler.

**Kapsam dışı:** Örtük aspect çıkarımı, normalize edilmiş kategori üretimi, opinion-term extraction, triplet/quadruple extraction. Örneğin “Kargo hızlı ama ürün kalitesiz” girdisinde `Kargo: positive`, `ürün: negative` beklenir. `span=null` öğeleri bulunamayan açık hedefler olarak sayılmayacak; açık aspect'lerle aynı metrikte değerlendirilmez. `aspect` alanındaki normalize ad yerine gerçek `span` kullanılacak. Üretken LLM, CRF, özel attention, GNN, POS/dependency ilk deneylerde zorunlu değil.

## 2. Mimari ve deney matrisi

```mermaid
flowchart TD
    D[ABSA-TR: sabit train / validation / test] --> A[ATE: BIO etiketleme]
    D --> S[ASC: cümle ve hedef terim]
    D --> H[Audit test: 30/30/40 rastgele 100 ID]
    H --> HA[Kör tek araştırmacı etiketleme arayüzü]
    HA --> HE[Aynı 100 ID: insan ve LLM referansları]
    E --> HE
    A --> B1[BERTurk ATE]
    A --> D1[mDeBERTa ATE]
    A --> M1[mmBERT ATE]
    S --> B2[BERTurk ASC]
    S --> D2[mDeBERTa ASC]
    S --> M2[mmBERT ASC]
    B1 --> BP[BERTurk pipeline]
    B2 --> BP
    D1 --> DP[mDeBERTa pipeline]
    D2 --> DP
    M1 --> MP[mmBERT pipeline]
    M2 --> MP
    BP --> E[Ortak test: exact span F1, gold ASC macro-F1, pair micro-F1, süre, VRAM]
    DP --> E
    MP --> E
    Y[YTÜ hazır ATE ve ASC checkpointleri: frozen] --> YP[ModernBERT-TR referans pipeline]
    YP --> E
```

| Model | Hub kimliği | Mimari | Yaklaşık parametre | Görevler |
|---|---|---|---:|---|
| BERTurk | `dbmdz/bert-base-turkish-cased` | BERT; Türkçe | 110M | ATE + ASC |
| mDeBERTa-v3-base | `microsoft/mdeberta-v3-base` | Disentangled attention; çok dilli | 276M (embedding dahil) | ATE + ASC |
| mmBERT-base | `jhu-clsp/mmBERT-base` | ModernBERT; çok dilli | 307M | ATE + ASC |
| YTÜ ModernBERT-TR (dış referans) | `ytu-ce-cosmos/modernbert-tr-absa-extraction` + `ytu-ce-cosmos/modernbert-tr-absa-polarity` | ModernBERT; Türkçe | ~150M her biri | ATE + ASC; yalnız inference |

Üç model için iki görev = 6 checkpoint/seed. Üç önceden belirlenmiş seed (42, 123, 2026) = 18 zorunlu ana eğitim (akademik protokol). Pilot çalıştırma ve hiperparametre seçimleri buna ek. YTÜ referansı tek yayımlanmış checkpoint çiftiyle değerlendirilir: 0 ek eğitim, 2 hazır checkpoint, toplam 4 pipeline. Kontrollü eğitim karşılaştırması (ilk üç model) ile dış referans karşılaştırması ayrı raporlanır. Her checkpoint sıfırdan aynı pre-trained temel ağırlıktan başlatılır; ATE'de fine-tune edilmiş encoder'ı ASC'ye aktarma ilk deneyin parçası değildir. Model adlarını değil commit SHA'larını sabitle. Model farkı yalnız attention kaynaklı olarak yorumlanamaz; ön eğitim, parametre sayısı, tokenizer ve dil dağılımı farklı.

### Araştırma soruları

- RQ1: Aynı eğitim verisiyle eğitilen üç encoder arasında ATE exact-span micro-F1 farkı nedir? Dördüncü dış referansın skoru nedir?
- RQ2: Gold aspect verilen ASC'de üç sınıflı macro-F1 ve özellikle nötr F1 nasıl değişir?
- RQ3: E2E çift F1 hangi modelde daha yüksek; ATE hatası ASC sistem sonucunu nasıl etkiler?
- RQ4: Çoklu/karşıt polariteli, olumsuzlama içeren ve görülmemiş hedefli metinlerde başarım nasıl değişir?
- RQ5: Başarım–kaynak maliyeti dengesi nedir (GPU belleği, eğitim ve çıkarım süresi)?
- RQ6: Üç eğitim tekrarı arasında model başarımı ne kadar değişiyor?
- RQ7: Aynı test yorumlarında LLM etiketleri ile tek araştırmacının kör insan anotasyonları ne ölçüde uyuşuyor ve model sonuçları etiket kaynağına göre nasıl değişiyor?

## 3. Veri seti ve etik kurallar

Kaynak: https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr ; teknik açıklama: https://cosmos-ytu.github.io/modernbert-tr/ .

| Split | Cümle | Aspect | Örtük | Açık |
|---|---:|---:|---:|---:|
| train | 11993 | 17423 | 3995 | 13428 |
| validation | 688 | 1218 | 179 | 1039 |
| test | 3350 | 5798 | 804 | 4994 |
| Toplam | 16031 | 24439 | 4978 | 19461 |

Bunlar dataset card sayıları; temizleme sonrası fiili kayıt sayıları değildir. Train tek bir LLM ile, validation/test üç LLM uzlaşısıyla etiketlenmiş; test zor örnek ağırlıklı. İnsan gold standard olarak adlandırma. Orijinal kullanıcı metnini değişmeden sakla. Türkçe karakterleri sessizce düzeltme. Metin, domain, flags, pool_id, span, polarity, source alanlarını koru. Dosyaları yeniden dağıtmadan önce dataset card ve kaynak yorumların lisans koşullarını incele.

### Sabit veri protokolü

1. Resmi split'leri koru. Aynı cümlenin farklı aspect'lerini split etme. Split öncesinde ASC satırlarına genişletme yapma.
2. Tüm satırlarda `pool_id`, text, polarity, span geçerliliğini ve tekrarları kontrol et. Aynı text için train/test çakışması tespit edilirse validation/test'i değiştirmeden train tarafındaki çakışan kayıtları karantinaya al; kaç kayıt elendiğini raporla. Yakın kopyaları manuel incele; aşırı normalizasyonla farklı cümleleri birleştirme.
3. Her açık `span` için orijinal metinde exact string eşleşmesi ve karakter konumu bul. Birden fazla olası konum, bulunamayan span, çakışan aralık veya aynı span için çelişen polarite varsa keyfi seçim yapma; audit dosyasına yaz. Düzeltme varsa ayrı manifest ve insan kararı. Aynı span+polarite tekrarını tek öğe olarak değerlendir.
4. ATE için ortak, Unicode uyumlu sözcük/noktalama segmentasyonu oluştur. Span sözcük sınırına uymuyorsa bunu belgele; ilk referans protokolünde tüm modeller için aynı şekilde karantinaya al veya insan doğrulamasıyla çöz. Tokenizer'a göre gold değişmemeli.
5. Ana doğrulanabilir metrik için ortak, açık ve konumu belirlenebilir span'lara sahip split manifesti oluştur. Belirsiz anotasyon yüzünden elenen test kayıtlarının sayısını/domain/polarite dağılımını ayrıca bildir; bu bir temiz alt küme skorudur, YTÜ tam test skoru gibi sunulmaz. Mümkünse tüm orijinal test üzerinde ayrıca metin-temelli çift F1 raporla (tekrar eden aynı hedefleri tekilleştirme kuralı açıkça yazılmalı). Hiç açık hedef bulunmayan temiz kayıtları ATE ve E2E testinde boş gold seti ile tut; ASC örneği üretme.
6. Audit sonrası her model için aynı ID listesi. Veri setini model tokenizer'ına özel yeniden etiketle; `word_ids()` ile ilk alt token'a BIO etiket ver, diğerlerine ve özel/padding token'lara -100 ver. Validation/test truncation oranı ölç; tüm gold hedeflerin kapsandığından emin ol. Uzun cümlelerde ortak uygun uzunluk veya kaydırmalı pencere; silently truncated gold'u silme.
7. İnsan doğrulama: 100 benzersiz, ortak audit sonrası test yorumu üzerinde zorunlu kör yeniden anotasyon (bkz. §8.2). İkinci anotatör gerekmez. 30/30/40 kotaları YTÜ açık gold span/polarite etiketleriyle belirlenir; alt küme bağımsız yeni corpus değildir. İnsan etiketleri eğitim veya model seçimi için kullanılmaz.

## 4. Klasör ve çalışma ortamı

```text
absa-tr-project/
  README.md
  requirements-lock.txt
  configs/base.yaml
  configs/models.yaml
  data/raw/                 # sabit dataset revision
  data/processed/           # ortak span manifest, ASC satırları
  data/audit/               # sorunlar, split/coverage raporları
  data/human_eval/          # dondurulmuş ID listesi, kör görevler, kılavuz ve tek insan etiketleri
  configs/evaluation.yaml  # seed, alt grup tanımları, eşleştirme kuralları
  src/audit.py
  src/prepare.py
  src/model_factory.py
  src/train_ate.py
  src/train_asc.py
  src/pipeline.py
  src/metrics.py
  src/evaluate.py
  src/reference_ytu.py      # hazır ATE/ASC yükleme ve inference adaptörü
  src/benchmark.py
  src/select_human_subset.py # tabakalı rastgele seçim ve manifest
  src/annotation_app.py     # yerel span seçimi ve polarity etiketleme
  src/annotation_audit.py   # tek insan–LLM karşılaştırması
  src/evaluate_human.py    # aynı 100 ID, iki referans sürümü
  src/aggregate_results.py  # seed ortalama/SD, paired bootstrap
  src/subgroup_eval.py      # sabit alt grup ID listeleri ve metrikler
  src/app.py
  tests/test_spans.py
  tests/test_metrics.py
  tests/test_pipeline.py
  runs/{model}/{task}/{seed}/
  results/predictions/
  results/metrics.csv
  results/seed_summary.csv
  results/human_eval/       # aynı ID’lerde LLM ve insan etiketli skorlar
  results/subgroups.csv
  results/annotation_agreement.json
  results/bootstrap_ci.csv
  results/reference_ytu/    # hazır checkpoint SHA, tahminler ve benchmark
  results/figures/
  literature/ABSA_10_Makale_SLR.md
```

RTX 5060 Ti Blackwell için CUDA uyumlu güncel PyTorch tekerini resmi kurulum sayfasından seç: https://pytorch.org/get-started/locally/ . Python 3.11 ile başla. PyTorch'u kurduktan sonra:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux: source .venv/bin/activate
# Önce resmi PyTorch komutuyla CUDA destekli torch kur
python -m pip install transformers datasets accelerate sentencepiece protobuf scikit-learn seqeval pandas numpy matplotlib seaborn gradio pytest safetensors
python -m pip freeze > requirements-lock.txt
```

```python
import torch
assert torch.cuda.is_available(), 'CUDA aygıtı görülmedi'
print(torch.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_properties(0).total_memory / 2**30)
print('BF16:', torch.cuda.is_bf16_supported())
```

`transformers` sürümünün ModernBERT token ve sequence sınıflandırma head'lerini, mmBERT tokenizer'ını ve mDeBERTa fast tokenizer'ını desteklediğini smoke test ile doğrula. DeBERTa checkpoint `.bin` formatında ise güncel güvenli PyTorch yükleme gereksinimlerini karşıla; güvenlik denetimlerini devre dışı bırakma. mmBERT FlashAttention zorunlu tutulmasın; başlangıçta desteklenen SDPA/eager yolu kullan. Kartta BF16 mümkün değilse FP16 veya FP32; üç model için aynı precision'ı seç. Ortamın çalıştığı sürümleri kilitle.

## 5. Kodlama iskeleti — veri hazırlama

Aşağıdaki parçalar tasarım ve başlangıç kodudur; burada GPU üzerinde eğitilmiş/test edilmiş eksiksiz repository değildir. Üçüncü taraf kaynak kodunu birebir kopyalamak yerine aynı bilimsel görevleri yeniden uygulayan sade bir temel oluşturuyoruz. Tam uygulama sırasında birim testleri zorunlu.

### 5.1 Dataset ve span çözümleme

```python
from datasets import load_dataset
from huggingface_hub import HfApi
import re

repo = 'ytu-ce-cosmos/absa-tr'
rev = HfApi().dataset_info(repo).sha
raw = load_dataset(repo, revision=rev)
print(rev, raw)
POL = {'negative': 0, 'neutral': 1, 'positive': 2}
BIO = {'O': 0, 'B-ASP': 1, 'I-ASP': 2}

# Unicode metni bozmadan sözcük ve noktalama segmentasyonu.
def word_segments(text):
    return [(m.group(), m.start(), m.end())
            for m in re.finditer(r'\w+|[^\w\s]', text, flags=re.UNICODE)]

def exact_occurrences(text, span):
    return [(m.start(), m.start()+len(span)) for m in
            re.finditer(r'(?='+re.escape(span)+r')', text)]

def prepare_record(row):
    text = row['text']
    words = word_segments(text)
    found, problems = [], []
    for a in row['aspects']:
        span, pol = a['span'], a['polarity']
        if pol not in POL:
            problems.append(('invalid_polarity', a)); continue
        if span is None:
            continue  # implicit, out of scope
        if not isinstance(span, str) or not span.strip():
            problems.append(('empty_span', a)); continue
        matches = exact_occurrences(text, span)
        if len(matches) != 1:
            problems.append(('missing_or_ambiguous_span', a)); continue
        start, end = matches[0]
        idx = [i for i, (_, s, e) in enumerate(words) if start <= s and e <= end]
        if not idx or words[idx[0]][1] != start or words[idx[-1]][2] != end:
            problems.append(('word_boundary_mismatch', a)); continue
        found.append((start, end, pol, idx[0], idx[-1]))
    found = sorted(set(found))
    if any(found[i][1] > found[i+1][0] for i in range(len(found)-1)):
        problems.append(('overlap_or_conflicting_polarity', found))
    if problems:
        return None, problems  # shared audit/manifest, not a silent drop
    labels = [0] * len(words)
    for start, end, pol, i, j in found:
        labels[i] = BIO['B-ASP']
        labels[i+1:j+1] = [BIO['I-ASP']] * (j-i)
    return {'pool_id': row['pool_id'], 'text': text,
            'domain': row['domain'], 'flags': row['flags'],
            'words': [w for w,s,e in words],
            'word_offsets': [(s,e) for w,s,e in words],
            'bio': labels,
            'gold': [(s,e,p) for s,e,p,i,j in found]}, []

# Aynı işlem tüm split'lerde, encoder'dan bağımsız yapılır.
# Önce sorun listesini kaydet; değerlendirme subset'ini ve nedenleri raporla.
```

Bu örnek tekrarlanan span'ları otomatik tahmin etmiyor; açıkça karantinaya alıyor. Gelişmiş sürümde anotasyon konumu insan doğrulamasıyla çözülebilir. Veri yükleyici farklı bir config veya JSON biçimi kullanırsa `load_dataset` sonucunun şemasını önce kontrol et. Boş/bozuk text ve duplicate kontrollerini bu fonksiyondan önce yap.

### 5.2 ATE: üç BIO etiketi ve alt token hizalama (P01, P02 ve YTÜ teknik kartı)

```python
from transformers import AutoTokenizer, AutoModelForTokenClassification

MODELS = {
    'berturk': 'dbmdz/bert-base-turkish-cased',
    'mdeberta': 'microsoft/mdeberta-v3-base',
    'mmbert': 'jhu-clsp/mmBERT-base',
}

def make_ate(name, revision):
    model_id = MODELS[name]
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True)
    assert tok.is_fast, 'word_ids hizalaması için fast tokenizer gerekli'
    model = AutoModelForTokenClassification.from_pretrained(
        model_id, revision=revision, num_labels=3, label2id=BIO,
        id2label={v:k for k,v in BIO.items()})
    return tok, model

def encode_ate(record, tok, max_len=128):
    enc = tok(record['words'], is_split_into_words=True,
              truncation=True, max_length=max_len)
    ids = enc.word_ids()
    visible = {w for w in ids if w is not None}
    if len(visible) != len(record['words']):
        raise ValueError('Truncation: max_len artır veya pencereleme uygula')
    labels, prev = [], None
    for wid in ids:
        labels.append(record['bio'][wid] if wid is not None and wid != prev else -100)
        prev = wid
    enc['labels'] = labels
    return dict(enc)
```

Her modelde fast tokenizer ve `is_split_into_words=True` girişini örnekle test et. Model tokenizer'ı önceden bölünmüş girdi kabul etmiyorsa offset-temelli hizalama implementasyonu gerekir; aynı karakter-span gold tanımını koru. `DataCollatorForTokenClassification` padding'i dinamik yapar, -100 loss'tan çıkar. Token accuracy ana metrik değil; O sınıfı sayıca fazla.

### 5.3 ASC: cümle + aspect, üç sınıflı softmax (P01, P04, P10)

```python
from transformers import AutoModelForSequenceClassification

def asc_examples(record):
    for s, e, p in record['gold']:
        yield {'pool_id': record['pool_id'], 'text': record['text'],
               'aspect': record['text'][s:e], 'start': s, 'end': e,
               'labels': POL[p]}

def make_asc(name, revision):
    model_id = MODELS[name]
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, num_labels=3, label2id=POL,
        id2label={v:k for k,v in POL.items()})
    return tok, model

def encode_asc(ex, tok, max_len=128):
    enc = tok(ex['text'], text_pair=ex['aspect'], max_length=max_len,
              truncation='only_first')
    enc['labels'] = ex['labels']
    return dict(enc)
```

ASC girdisinin gold aspect kullanması eğitim ve **oracle/gold ASC test** içindir. E2E değerlendirme sırasında gold aspect'i ikinci modele verme; sadece ilk modelin tahmin ettiği aspect'leri ver. Aynı yüzey biçimli farklı hedefler varsa ilk protokolde çözülmüş karakter konumu için `<ASP>...</ASP>` işaretleme ablation'ı yapılabilir; bütün modellere aynı işaretleme ve tokenizer özel-token politikası uygulanmalı. Truncation nedeniyle hedefin bağlamdan düşmediğini kontrol et.

## 6. Eğitim ve hiperparametre protokolü

Referanslar: P02/P03/P04'te 2e-5 seviyesinde LR, P01 iki aşamalı sınıflandırma; YTÜ teknik kartı ATE için 4e-5, ASC için 3e-5 ve batch 32 kullanmış. Bu değerler bizim veri ve donanım için öneri, garanti değil. Önce ortak sabit baseline; sonra aynı validation bütçesi ile iyileştirme.

| Parametre | Başlangıç |
|---|---|
| Full fine-tuning | Tüm encoder ve sınıflandırma head ağırlıkları |
| Loss | ATE token CE (-100 hariç), ASC 3 sınıf CE |
| LR | 2e-5 ortak; validation grid 1e-5, 2e-5, 4e-5 (aynı bütçe) |
| Epoch | En fazla 5; gerekirse aynı kural ile 10 |
| Early stopping | patience=2, görev ana validation metriği |
| Max length | 128 pilot; 256/512 gerekirse kapsama ölçümüyle, ortak karar |
| Optimizer | AdamW, weight decay .01, warmup 10%, linear decay |
| Effective batch | 16 (gradient accumulation ile) |
| Precision | BF16 desteklenirse, tüm modellerde aynı |
| Seeds | 42 pilot; final 42/123/2026 |

| GPU | BERTurk başlangıç microbatch | mDeBERTa/mmBERT başlangıç microbatch | Grad accumulation |
|---|---:|---:|---|
| 8 GB | 4–8 | 1–2 | 16 / microbatch |
| 16 GB | 8–16 | 4–8 | 16 / microbatch |

GPU yetersizliğinde dynamic padding, gradient checkpointing, küçük microbatch kullan. Büyük modelde LoRA veya 8-bit optimizer zorunlu olursa bunu ayrı deney olarak raporla; diğerlerinin full FT skoruyla kontrolsüz karşılaştırma yapma. 6 eğitimi seed başına sırayla çalıştır; YTÜ modellerine Trainer/optimizer uygulama; model silip CUDA belleğini boşalt. Ölçülmüş runtime olmadan süre garantisi verme.

### Ortak Trainer şablonu

```python
from transformers import (Trainer, TrainingArguments, EarlyStoppingCallback,
                          DataCollatorForTokenClassification, DataCollatorWithPadding,
                          set_seed)
import torch

# train_ds / val_ds: Dataset.map sonrası sadece model girdileri ve labels.
# compute_metrics: ATE için strict entity F1; ASC için macro-F1 (aşağıda).
def train_task(model_factory, task, name, rev, train_ds, val_ds,
               compute_metrics, seed, microbatch, out_dir):
    set_seed(seed)  # head initialization öncesi
    tok, model = model_factory(name, rev)
    collator = (DataCollatorForTokenClassification(tok) if task == 'ate'
                else DataCollatorWithPadding(tok))
    metric = 'f1' if task == 'ate' else 'macro_f1'
    args = TrainingArguments(
        output_dir=out_dir, learning_rate=2e-5,
        per_device_train_batch_size=microbatch,
        per_device_eval_batch_size=microbatch,
        gradient_accumulation_steps=16//microbatch,
        num_train_epochs=5, warmup_ratio=0.1, weight_decay=0.01,
        lr_scheduler_type='linear', optim='adamw_torch',
        bf16=torch.cuda.is_bf16_supported(),
        eval_strategy='epoch', save_strategy='epoch',
        load_best_model_at_end=True, metric_for_best_model=metric,
        greater_is_better=True, save_total_limit=2,
        seed=seed, data_seed=seed, report_to='none')
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=val_ds, data_collator=collator,
                      processing_class=tok, compute_metrics=compute_metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    trainer.train()
    trainer.save_model(out_dir + '/best')
    tok.save_pretrained(out_dir + '/best')
    return trainer
```

Not: Veri önce aynı revision tokenizer ile işlenmelidir; factory bu tokenizer'ı tekrar yükleyebilir. `eval_strategy`/`processing_class` Transformers sürümüne göre değişebilir; kurulum smoke test'i ile doğrula. Hiperparametre seçiminde test setine bakılmaz. Final seçimleri ve seed'ler sabitlenmeden test sonuçlarını açma.

## 7. Değerlendirme kodu ve bilimsel tanımlar

### 7.1 ATE — strict entity F1 (validation checkpoint seçimi)

```python
import numpy as np
from seqeval.metrics import f1_score as seq_f1
from seqeval.scheme import IOB2
from sklearn.metrics import accuracy_score, f1_score, classification_report

IDBIO = {v:k for k,v in BIO.items()}
def ate_metrics(eval_pred):
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=-1)
    true_tags = [[IDBIO[int(y)] for y in row if y != -100] for row in labels]
    pred_tags = [[IDBIO[int(p)] for p,y in zip(pr,gr) if y != -100]
                 for pr,gr in zip(pred,labels)]
    return {'f1': seq_f1(true_tags, pred_tags, mode='strict', scheme=IOB2, zero_division=0)}

def asc_metrics(eval_pred):
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=-1)
    return {'accuracy': accuracy_score(labels, pred),
            'macro_f1': f1_score(labels,pred,labels=[0,1,2],average='macro',zero_division=0)}
```

Bütün encoderların aynı kelime segmentasyonuna sahip olduğunu doğrula. ATE inference sırasında geçersiz I-ASP geçişleri için sabit kural: `I` ile başlayan span'ı B olarak onar; bu kuralı validation dahil her yerde aynı uygula **veya** strict decode ile geçersiz I'ı at; ikisini karıştırma. Yukarıdaki strict validation şablonuyla uyumlu ana plan geçersiz I başlangıcını atlamaktır. Word-level decode sonrası orijinal karakter sınırlarını kullan; subword metnini birleştirme yoluyla Türkçe kelimeyi bozma.

### 7.2 E2E aspect–sentiment pair micro-F1 (ana metrik, P02/P03/P09)

Her cümle için `(start, end, polarity)` kümesi. Tahmin hem exact başlangıç/bitiş hem polarite açısından eşleşirse TP. Yanlış polarite hem FP hem FN, kaçırılan aspect FN, fazladan aspect FP. Cümle kimliği eşleşmesi zorunlu. Tüm örnekler için micro toplama.

```python
def exact_set_scores(gold_by_id, pred_by_id):
    assert set(gold_by_id) == set(pred_by_id), 'Eksik/fazla örnek ID'
    tp = fp = fn = 0
    for k, vals in gold_by_id.items():
        g, p = set(vals), set(pred_by_id[k])
        tp += len(g & p); fp += len(p-g); fn += len(g-p)
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0
    return dict(precision=precision,recall=recall,f1=f1,tp=tp,fp=fp,fn=fn)

# Bir doğru, bir yanlış polarity, bir eksik aspect: TP=1 FP=1 FN=2 F1=.4
assert abs(exact_set_scores(
    {'a': [(0,5,'positive'),(10,15,'negative'),(20,25,'neutral')]},
    {'a': [(0,5,'positive'),(10,15,'positive')]})['f1'] - .4) < 1e-9
```

ATE exact karakter-span metriği aynı fonksiyonda polarity öğesini kaldırarak hesaplanır. Ek olarak cümle başına tam set eşleşmesi (exact-match accuracy), çoklu aspect alt kümesi, her sınıf için çift F1, gold ASC confusion matrix ve sınıf bazlı P/R/F1. Gold ASC macro-F1 ile E2E çift F1'i birbiriyle çarpma veya aynı skor gibi sunma.

### 7.3 Uçtan uca çıkarım mantığı

```python
# Pseudocode: gerçek inference fonksiyonları src/pipeline.py'da yazılacak.
# 1. tokenize(text) -> first-subword BIO tahminleri
# 2. BIO decode + word_offsets -> [(start,end), ...]
# 3. batch ASC girdileri: [(text, text[start:end]), ...]
# 4. argmax -> polarite (negative/neutral/positive)
# 5. return [{span, start, end, polarity, confidence}, ...]
```

Örnek çıkış:

```json
[
  {"span":"kamerası","polarity":"positive"},
  {"span":"bataryası","polarity":"negative"}
]
```

UI'da softmax skoru gerçek doğruluk olasılığı gibi sunulmasın; kalibrasyon yapılmadıysa “model skoru” de. Model hiçbir aspect bulamazsa boş liste döndür; gold aspect'i sonradan doldurma. Tüm test cümleleri ve boş sonuçlar pred JSONL'ye kaydedilsin.

### 7.4 YTÜ ModernBERT-TR — zorunlu dış referans

Birincil kaynaklar (14.12.2026 tarihinde kontrol edildi): [ATE model kartı](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-absa-extraction), [ASC model kartı](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-absa-polarity), [teknik rapor](https://cosmos-ytu.github.io/modernbert-tr/). Her iki checkpoint Apache-2.0 lisanslıdır.

| Özellik | ATE | ASC |
|---|---|---|
| Eğitim verisi | ~8,7k çevrilmiş M-ABSA + 11.993 ABSA-TR metni | Çevrilmiş M-ABSA + 11.470 Türkçe giyim yorumu + 17.186 kullanılabilir öğretmen etiketli çift |
| LR / batch / epoch | 4e-5 / 32 / 15 | 3e-5 / 32 / 15 |
| Raporlanan F1 (%) | 64,09 ± 0,30 (exact entity span) | 72,74 ± 2,10 (macro); yayımlanan checkpoint 72,87 |
| Bizim deneyde | Hazır ağırlık, değişiklik yok | Hazır ağırlık, değişiklik yok |

Bu değerler kaynakta bildirilen sonuçlardır; ortak test manifestinden alınan yeni ölçümler değildir. YTÜ ek eğitim verileri kullandığından referansı kontrollü eğitim kıyasına dahil etme. Eğitim süresi ve eğitim VRAM'i N/A; inference VRAM ve gecikme ölçülür. Hazır model için seed ortalaması/standart sapması uydurma. Aynı test ID'leri üzerinden bootstrap yapılabilir.

```python
# src/reference_ytu.py — model yükleme adaptörü; GPU üzerinde henüz test edilmedi.
from transformers import (AutoTokenizer, AutoModelForTokenClassification,
                          AutoModelForSequenceClassification)
import torch

YT_REF = {
    'ate': 'ytu-ce-cosmos/modernbert-tr-absa-extraction',
    'asc': 'ytu-ce-cosmos/modernbert-tr-absa-polarity',
}

def load_ytu_reference(task, revision, device='cuda', dtype=torch.float32):
    assert task in YT_REF
    assert revision and revision != 'main', 'Sabit commit SHA kullan'
    repo = YT_REF[task]
    cls = (AutoModelForTokenClassification if task == 'ate'
           else AutoModelForSequenceClassification)
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, use_fast=True)
    model = cls.from_pretrained(repo, revision=revision).to(device=device, dtype=dtype)
    model.eval()
    model.requires_grad_(False)
    expected = {'O', 'B-ASP', 'I-ASP'} if task == 'ate' else {'negative', 'neutral', 'positive'}
    labelmap = {int(k): str(v) for k, v in model.config.id2label.items()}
    if task == 'asc':
        labelmap = {k: v.lower() for k, v in labelmap.items()}
    if set(labelmap.values()) != expected:
        raise ValueError(f'Checkpoint label map must be verified: {labelmap}')
    return tok, model, labelmap
```

Kendi eğittiğin modeldeki sayısal sınıf sırasını YTÜ'ye zorla yükleme; her checkpoint'in `config.id2label` haritasını kullan. Yukarıdaki doğrulama geçmezse gerçek model kartı/config üzerinden açık eşleme tanımla ve unit test ekle. Hazır ATE için ortak kelime segmentasyonu, first-subword BIO, strict decoder ve karakter sınırları kullan; YTÜ'nün kendi tokenizer'ını kullan. ASC'ye aynı orijinal metin ve ilgili açık span `text_pair` olarak ver. Gold ASC ve predicted-span ASC çağrılarını birbirinden ayır. Ortak testte örtük hedefler dışarıda; yalnız örtük hedefli cümleler boş gold olarak tutulur. Truncation ve veri kapsamını diğer pipeline'larla aynı kurala bağla; testte modele özel kayıt eleme yok.

Test adımları: (1) revision ve model dosyalarını sabitle, label map ve kısa forward smoke test yap; (2) her test cümlesi için ATE tahminlerini üret; (3) gold açık span'lar üzerinde ASC, ayrıca ATE tahminleri üzerinde ASC çalıştır; (4) ATE ve E2E exact_set_scores ile, gold ASC macro-F1 ile ölç; (5) tüm ID'ler ve boş tahminler dahil JSONL kaydet; (6) ortak dtype, batch, warmup ve ölçüm koşullarında latency ve peak VRAM hesapla. İki encoder birlikte GPU'da tutuluyorsa tüm sistemlerde aynı yaklaşımı kullan. Ölçümde model yükleme süresi hariç, tokenization ve iki aşama dahil uçtan uca süreyi ayrıca kaydet. YTÜ için kaynakta raporlanan metrikleri ayrı sütunda göster, kendi ölçümünü yalnız ortak protokol sonucu olarak işaretle.

İsteğe bağlı ileri deney: `ytu-ce-cosmos/modernbert-tr-base` ağırlığından iki modeli yalnız ABSA-TR ile yeniden eğiterek dördüncü kontrollü encoder eklenebilir. Bu revizyonun zorunlu kapsamı değildir; yapılırsa seed başına 2 ek eğitim gerekir.

## 8. Ablation, hata analizi, istatistik ve kaynak tüketimi

**Temel geliştirme:** 6 kendi eğittiğimiz görev modeli + 2 hazır YTÜ checkpoint / 4 pipeline. **Akademik ana protokol:** 18 eğitim, çoklu aspect/karşıt polarite analizi, üç ana metrik ve kaynak tüketimi zorunlu. Tek araştırmacılı 100 yorumluk insan benchmark değerlendirmesi zorunlu. **İsteğe bağlı ileri deneyler:** P03'e dayalı tek encoder birleşik BIO-polarite baseline, P08'deki aspect-only baseline, sınıf ağırlıklı CE (özellikle nötr), P10'da hedef maskeleme/işaretleme, 3x3 ATE–ASC checkpoint kombinasyonları (9 pipeline, ek eğitim gerektirmez; validation'da seç, testte önceden belirlenmiş analiz). Basit baseline oturduktan sonra ek yöntemlere geç.

Hata tablosu: kaçan span, yanlış sınır, yanlış sentiment, ek/hayali span, karşıt polarite karışıklığı. Alt kümeler: single/multi aspect, farklı polarite içeren yorumlar, contrast, negation, unseen aspect (train'de normalize edilmiş span bulunmayan), domain, uzunluk. LLM anotasyon hatalarını gerçek model hatasından ayırmak için manuel inceleme. Alt kümelerin n değerlerini ve güven aralıklarını raporla; aşırı küçük alt kümelerde kesin sonuç çıkarma.

Her seed için validation/test skorları, ortalama ± standart sapma; eşleştirilmiş bootstrap güven aralığı için cümle ID'sini (ASC satırı değil) yeniden örnekle, bütün pipeline modellerinde aynı örnekleri kullan. Birden çok kıyas varsa Holm düzeltmesi düşünülebilir. Üç seed ile sadece seed'ler üzerinde güçlü anlamlılık iddiası yapma.

Kaynak: aynı GPU, driver, precision, batch ve ortak metin seti. GPU tepe allocated ve reserved memory ayrı kaydet; eğitim öncesi `torch.cuda.reset_peak_memory_stats()`, sonra `max_memory_allocated()`; latency için warmup, `torch.cuda.synchronize()` öncesi/sonrası ve `time.perf_counter()`. Batch=1 ve sabit batch throughput ayrı; ATE ve ASC birlikte gerçek pipeline süresi (aspect sayısı dahil). Model yükleme süresini ayrı tut. Ortak donanımda 100–500 test örneğinin median/p95 latency'sini ölç. Eğitim süresi farklı microbatch/gradient accumulation etkisini içerir; bu yüzden protokolü raporla. CPU offload varsa belirt.

### Sonuç tablosu (gerçek deneylerle doldurulacak)

| Model | ATE P/R/F1 | ASC Acc/Macro-F1 | Nötr F1 | E2E Pair P/R/F1 | Train dakika ATE/ASC | Latency p50/p95 ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|
| BERTurk | — | — | — | — | — | — | — |
| mDeBERTa-v3 | — | — | — | — | — | — | — |
| mmBERT | — | — | — | — | — | — | — |
| ModernBERT-TR (YTÜ dış referans) | — | — | — | — | N/A (hazır) | — | — |

Yayınlardaki skorları doldurma: YTÜ ek veriyle ATE F1 %64,09 ±0,30 ve ASC macro-F1 %72,74 ±2,10 raporlamış. Bizim yalnız ABSA-TR, açık span subset'i ve olası farklı protokol nedeniyle doğrudan aynı skorun elde edilmesi beklenmez. YTÜ checkpoint’lerini aynı ortak test manifestinde *zorunlu harici referans* olarak tekrar değerlendir; eğitim verisinin farklılığını belirt. YTÜ için yayımlanmış skor ile yeniden ölçülen skor farklı sütunlarda gösterilir. Bu proje, yayınları birebir reproduce etmek değil literatür destekli Türkçe karşılaştırmalı yeniden uygulama.

### 8.1 Üç random seed: zorunlu tekrarlanabilirlik protokolü

Dodge ve ark. (2020, E01), önceden eğitilmiş dil modellerinin fine-tuning sonuçlarının başlangıç ağırlıkları ve veri sırasına bağlı değişebildiğini göstermiştir. YTÜ kendi ABSA görevlerinde beş seed ortalaması raporlamıştır. Bu projede donanım ve ders kapsamı nedeniyle üç seed önceden sabitlenir; beş seed zorunlu değildir.

| Model | ATE seed’leri | ASC seed’leri | Eğitim sayısı | Uçtan uca değerlendirme |
|---|---|---|---:|---|
| BERTurk | 42, 123, 2026 | 42, 123, 2026 | 6 | 3 aynı-seed pipeline |
| mDeBERTa-v3 | 42, 123, 2026 | 42, 123, 2026 | 6 | 3 aynı-seed pipeline |
| mmBERT | 42, 123, 2026 | 42, 123, 2026 | 6 | 3 aynı-seed pipeline |
| YTÜ ModernBERT-TR | Hazır checkpoint | Hazır checkpoint | 0 | 1 sabit pipeline |
| **Toplam** | | | **18** | **10 pipeline koşusu (9 eğitim tekrarı + 1 dış referans)** |

- Her koşu aynı sabit pre-trained revision’dan başlar; `set_seed(seed)` head oluşturulmadan önce çağrılır. Train/validation/test bölünmesi değişmez. Python, NumPy, Torch, CUDA ve veri yükleyici seed’leri kaydedilir; deterministik algoritmalar mümkünse kullanılır, uyumsuz işlem varsa belgelenir. Tam bit düzeyinde deterministik sonuç garanti edilmez.
- Pilot ve hiperparametre seçimi yalnız validation ile, eşit arama bütçesiyle yürütülür. Final ayarları ve seed’ler testten önce kilitlenir. Başarısız koşu seçici biçimde atılmaz; teknik hata kaydı ve aynı seed ile yeniden koşma kuralı uygulanır.
- ATE ve ASC en iyi validation checkpoint’leri ayrı seçilir. Seed 42 ATE + seed 42 ASC şeklinde eşleştirilir; diğer iki seed için de aynı kural. Test skoruna göre seed seçilmez. 18 ana eğitime pilot/tuning koşuları dahil değildir.
- Her seed için üç ana F1, destekleyici P/R/Accuracy ve her sınıfın F1 değerleri raporlanır. Üç seed için aritmetik ortalama ve **örneklem standart sapması (ddof=1)** kullanılır; değerler 0–1 veya 0–100 ölçeğinde tutarlı olmalıdır. YTÜ hazır checkpoint’inin kendi ölçümü tek skordur; seed SD yazılmaz. YTÜ'nün yayımladığı beş seed istatistikleri ayrı kaynak satırında tutulur.
- Ana tabloda `mean ± SD`; ek tabloda seed bazında ham skorlar ve checkpoint kimlikleri. Üç seed SD’si eğitim değişkenliğini gösterir, güven aralığı değildir. Örnek sayısı az olduğundan yalnız bu üç skor üzerinden güçlü anlamlılık iddiası kurulmaz.

```python
# src/aggregate_results.py — ham skorlar 0–1 ölçeğinde
import numpy as np

def summarize_seeds(scores):
    expected = {42, 123, 2026}
    if set(scores) != expected:
        raise ValueError(f"Missing/unexpected seeds: {set(scores) ^ expected}")
    x = np.array([scores[s] for s in sorted(expected)], dtype=float)
    if not np.isfinite(x).all() or not ((0 <= x) & (x <= 1)).all():
        raise ValueError("F1 values must be finite and in [0, 1]")
    return {"n": len(x), "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)), "display_pct": f"{100*x.mean():.2f} ± {100*x.std(ddof=1):.2f}"}

assert summarize_seeds({42: .80, 123: .82, 2026: .84})["display_pct"] == "82.00 ± 2.00"
```

**İstatistiksel ek:** Ana E2E F1 farkı için 2.000 eşleştirilmiş cümle düzeyi bootstrap tekrarından %95 yüzdelik güven aralığı hesaplanabilir. Her tekrarda aynı cümle indekslerini tüm sistemlere uygula, tekrarlanan ID'leri ayrı örnek olarak say (dict ile tekilleştirme). Her sistem için seed başına F1'i yeniden hesaplayıp üç seed ortalamasını al; dış referans için tek F1. Bu aralık sabit eğitilmiş checkpoint'ler koşulunda test örnekleme belirsizliğini gösterir, eğitim seed belirsizliğini bütünüyle kapsamaz. Karşılaştırma için önceden BERTurk–mDeBERTa ve BERTurk–mmBERT farklarını belirle; YTÜ dış referans karşılaştırmasını açıklayıcı tut. Alt grup sonuçlarında örneklem azsa belirsizliği özellikle vurgula.

### 8.2 Zorunlu insan etiketli benchmark: 100 yorum, tek araştırmacı

ABSA-TR test etiketleri LLM uzlaşısına dayanır. Ek insan değerlendirmesi için mevcut testten seçilen 100 yorum tek araştırmacı tarafından kör etiketlenecek. Bu alt küme bağımsız dış veri seti veya çok anotatörlü gold standard değildir. 100 yorum, proje kapsamı için belirlenen bütçedir; güç analizi sonucu değildir. İkinci anotatör zorunlu değildir. Eğitim sayısı değişmez.

#### 8.2.1 Tabakalı rastgele örnekleme

| Tabaka (YTÜ'nün mevcut açık hedef etiketleri) | Kural | Kota |
|---|---|---:|
| single | 1 benzersiz açık span | 30 |
| multi_same | ≥2 benzersiz açık span ve 1 benzersiz polarite | 30 |
| multi_mixed | ≥2 benzersiz açık span ve ≥2 benzersiz polarite | 40 |
| Toplam | Tekrarsız benzersiz yorum | 100 |

Örnekleme birimi yorumdur, aspect değildir. Aday havuzu §3/§5.1 ortak audit sonrasındaki resmi test kayıtlarıdır. Örtük-only yorumlar seçilmez; açık ve örtük hedefleri birlikte içeren yorumlar açık hedefleri üzerinden sınıflandırılır. Yinelenen metinler ve çözümlenmemiş span sorunları aday havuzuna alınmaz; dışlama nedenleri ve tabaka büyüklükleri kaydedilir. Rastgele örnekleme seed'i 42, eğitim seed'lerinden bağımsız bir konfigürasyon alanıdır. Her tabakadan geri koymadan rastgele seçim yapılır; model skorlarına bakılmaz. Domain için ek kota uygulanmaz; ecommerce/movie/supplement gerçekleşen dağılımı raporlanır. Bir tabakada yeterli örnek yoksa sessizce başka tabakadan doldurma veya train/validation'dan alma; eksikliği bildirip protokolü yeniden belirle. Seçilen ID, dataset commit, aday havuzu hash'i, seed, seçim sırası ve tabaka manifesti model tahminleri incelenmeden dondurulur.

Bu dağılım orantısız tabakalı örneklemedir. 100 yorumun ağırlıksız skorları tasarlanan benchmark'a aittir, tüm resmi testin doğal dağılımı için tarafsız tahmin olarak sunulmaz. İnsan etiketleri sonucunda tabaka değişebilir veya açık hedef kalmayabilir; ID'ler sabit tutulur. İlk kotalar ve gerçekleşen insan tabakaları ayrı raporlanır. MAMS (E03) karma polarite odağını gerekçelendirir; 30/30/40 kotaları bu projeye ait karardır, MAMS'tan alınmış değildir.

```python
# src/select_human_subset.py — §5.1 ile aynı ortak test manifesti kullanılır.
import json
import random
from collections import Counter
from pathlib import Path

QUOTAS = {"single": 30, "multi_same": 30, "multi_mixed": 40}
SAMPLING_SEED = 42

def stratum(row):
    gold = {tuple(g) for g in row["gold"]}
    spans = {(s, e) for s, e, p in gold}
    if len(spans) == 1:
        return "single"
    if len(spans) >= 2:
        return "multi_same" if len({p for s, e, p in gold}) == 1 else "multi_mixed"
    return None

def sample_human_subset(test_records):
    rows = sorted(test_records, key=lambda r: r["pool_id"])
    assert len({r["pool_id"] for r in rows}) == len(rows), "Duplicate ID"
    assert len({r["text"] for r in rows}) == len(rows), "Duplicate text: audit first"
    rng = random.Random(SAMPLING_SEED)
    selected = []
    for group, n in QUOTAS.items():
        pool = [r for r in rows if stratum(r) == group]
        if len(pool) < n:
            raise ValueError(f"{group}: {len(pool)} available, {n} required")
        selected.extend(rng.sample(pool, n))
    rng.shuffle(selected)  # annotator does not see strata or grouped order
    assert len({r["pool_id"] for r in selected}) == 100
    assert Counter(stratum(r) for r in selected) == QUOTAS
    return selected

# test_records is the audited test manifest, not train or validation.
# selected = sample_human_subset(test_records)
# Private manifest: ID, original stratum, domain, gold, text, dataset revision.
# Blind input contains only pool_id and text; no flags, strata, or LLM labels.
# tasks = [{"pool_id": r["pool_id"], "text": r["text"]} for r in selected]
# Path("data/human_eval/tasks_blind.json").write_text(
#     json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
```

#### 8.2.2 Küçük yerel etiketleme arayüzü

Projenin tahmin arayüzünden ayrı, sadece insan etiketleri için bir uygulama (`src/annotation_app.py`, ör. Python + yerel HTML/JS). Kapsamlı bir etiketleme paketi zorunlu değil. Label Studio'nun NER span seçme iş akışı (E05) alternatif veya tasarım referansı olabilir.

- Üstte `Yorum 001/100`, ilerleme sayacı, önceki/sonraki yorum ve kayıt durumu.
- Orijinal metin boşluk/noktalama/Türkçe karakterleriyle aynen gösterilir. Fare ile bitişik karakter aralığı veya bitişik kelimeler seçilir; Pozitif/Negatif/Nötr düğmesi seçili hedefe polarite atar. Seçim vurgulanır. JavaScript seçim ofsetleri UTF-16 kod birimi olabilir: backend Python Unicode code point indeksine dönüştür, emoji içeren örnekle test et. Kelime tıklama yaklaşımında backend'in önceden hesapladığı Python karakter aralıklarını kullan.
- Seçilen span ve polarity listesi; tek etiketi sil/düzenle, yorumun taslaklarını sıfırla. Aynı aralıkta çelişkili etiket veya örtüşme olursa uyarı; belirsizlik notu. Açık aspect yoksa ayrı `Açık hedef yok` onayı. Boş taslak tamamlanmış sayılmaz.
- Her yorumda kaydet ve sonraki; atomik yerel dosya yazımı, kaldığın yerden devam. Nihai JSONL/JSON dışa aktarımı. Tüm 100 benzersiz ID tamamlanmadan final benchmark oluşturulmaz.
- Arayüz LLM etiketlerini, tabakayı, flags ve model tahminlerini yüklemez. Yalnız `tasks_blind.json` okunur. Çalışan modelden bağımsızdır. Pilot 10–20 validation örneğiyle kılavuzu netleştir; pilot test ID'lerini kullanma.

Örnek kayıt (temsili):

```json
{"pool_id":"demo-001","text":"Kamera iyi ama batarya kötü.","status":"completed","aspects":[{"span":"Kamera","start":0,"end":6,"polarity":"positive"},{"span":"batarya","start":15,"end":22,"polarity":"negative"}]}
```

Kural: `text[start:end] == span`, end exclusive. Duygu kelimesini değil değerlendirilen açık hedefi seç; orijinal yazımı koru. Çok kelimeli hedefleri eksiksiz seç. Örtük hedefleri değerlendirme dışında tut. Nötr ile hiç değerlendirme içermeyen ifadeyi karıştırma. Belirsiz örnek için not al, kılavuzla tutarlı biçimde karara bağla; örneği model başarısına göre çıkarma. JSON dışa aktarımında orijinal text/ID değişmez, polarite sözlüğü geçerlidir, aynı span tek etiket taşır, tamamlanmış 100 kayıt kontrol edilir. Nihai `human_single.jsonl` ve kılavuz hash ile dondurulur. İsteğe bağlı 20–30 örneğin tekrar kör etiketlenmesi intra-annotator tutarlılık analizidir; iki bağımsız insan olmadığı için inter-annotator agreement iddiası yoktur.

#### 8.2.3 Dört modelin zorunlu değerlendirilmesi

| Değerlendirme seti | Referans | Amaç |
|---|---|---|
| Ana resmi test (audit manifesti; orijinal 3350'den fiili sayı raporlanır) | YTÜ LLM etiketleri | Ana karşılaştırma |
| Aynı 100 seçili ID | YTÜ LLM etiketleri | İnsan referansı ile aynı örnekler üzerinden karşılaştırma |
| Aynı 100 seçili ID | Tek araştırmacının kör etiketleri | İnsan etiketlerine göre ek performans |

Dört pipeline'ın ATE ve E2E tahminlerini her ID için bir defa üretip sakla; her referans sürümüne karşı aynı tahminleri değerlendir. Gold ASC için her referansın kendi gerçek hedef aralıklarını modele ayrı girdi olarak ver. İnsan ve LLM gold hedefleri farklı olabileceğinden ASC örnek sayıları da farklı olabilir; ayrıca ortak exact span'lar üzerinde eşleştirilmiş polarite analizi raporla. Üç ana metrik (ATE exact-span micro-F1, ASC gold macro-F1, E2E pair micro-F1) her sette aynı ölçüm koduyla hesaplanır. Precision/recall, sınıf F1 ve destek, confusion matrix de kaydedilir. Modeli tekrar eğitme, eşiği ayarlama veya en iyi seed'i bu benchmark üzerinden seçme. İlk üç pipeline için üç seed'in her biri değerlendirilir, mean ± örneklem SD verilir; YTÜ hazır checkpoint çifti için tek skor. Eğitim maliyetinde yeni eğitim yoktur. İnsan–LLM uyumunu ayrıca exact-span F1, pair F1 ve ortak span'larda polarite uyumuyla ölç; bunları inter-annotator güvenilirlik olarak yorumlama.

| Model | Ana test ATE / ASC / Pair F1 | Aynı 100 LLM ATE / ASC / Pair F1 | Aynı 100 insan ATE / ASC / Pair F1 | İnsan–LLM Pair F1 farkı (yüzde puan) |
|---|---|---|---|---|
| BERTurk | — | — | — | — |
| mDeBERTa-v3 | — | — | — | — |
| mmBERT | — | — | — | — |
| YTÜ ModernBERT-TR | — | — | — | — |

Her referansta single/multi_same/multi_mixed alt grup E2E ve destek sayıları raporlanır. Etiket kaynağı etkisi karşılaştırmasında başlangıçtaki YTÜ tabakaları sabit tutularak aynı ID'ler kullanılır; insan tabakalarına göre ayrı keşifsel sonuçlar verilir. İstenirse tabaka içinde cümle düzeyinde eşleştirilmiş bootstrap ile %95 aralık (küçük örneklem ve tek anotatör sınırlılığıyla) hesaplanır. Farklar insan referansına uyum değişimini gösterir; gerçek dünya performansının kesin tahmini değildir.

### 8.3 Çoklu aspect ve karşıt polarite: zorunlu alt grup değerlendirmesi

Jiang ve ark. (2019, E03) MAMS ile tek aspect veya aynı polariteli çoklu aspect yorumlarının ABSA'yı sıradan cümle sınıflandırmasına yaklaştırabileceğini gösteren bir benchmark önermiştir. Bizim çoklu aspect hedefimiz için doğrudan ilgili bir ek referanstır; 10 ana makalenin sayısını değiştirmez.

Alt grupları tahminlerden değil, ilgili değerlendirme kümesinin dondurulmuş **açık gold span** ve polarite anotasyonlarından oluştur. Dataset `multi_aspect` bayrağı örtük öğeleri içerebildiği için ana ölçümde doğrudan bayrağa güvenme. Aynı ID birden fazla analiz grubuna girebilir; birbirini dışlayan temel gruplar ayrıca tanımlanır.

| Alt grup | Kesin tanım |
|---|---|
| No explicit | 0 açık hedef |
| Single | 1 benzersiz açık span |
| Multi same | ≥2 benzersiz açık span, tümünde aynı polarite |
| Multi mixed | ≥2 benzersiz açık span, en az iki farklı polarite |
| Multi POS+NEG | Multi mixed içinde hem positive hem negative bulunanlar |
| Multiword aspect | En az bir açık hedef birden fazla sözcük içeriyor |
| Neutral-containing | En az bir açık nötr hedef |
| Contrast/negation | Resmî flag'e göre, insan kümesinde gerekirse ayrıca manuel not |
| Domain | ecommerce, movie, supplement |

```python
# src/subgroup_eval.py — gold = [(start,end,polarity), ...], açık hedefler

def aspect_groups(gold):
    spans = {(a,b) for a,b,p in gold}
    pol = {p for a,b,p in gold}
    n = len(spans)
    groups = set()
    if n == 0: groups.add('no_explicit')
    elif n == 1: groups.add('single')
    else:
        groups.add('multi')
        groups.add('multi_same' if len(pol) == 1 else 'multi_mixed')
        if {'positive','negative'} <= pol: groups.add('multi_pos_neg')
    if 'neutral' in pol: groups.add('neutral_containing')
    return groups

assert 'multi_pos_neg' in aspect_groups([(0,5,'positive'),(15,19,'negative')])
```

Her grup için cümle sayısı, açık aspect sayısı, polarity destek sayıları, ATE exact-span micro-F1, gold ASC macro-F1, E2E pair micro-F1, sınıf bazında F1 ve tam cümle çift-set eşleşme oranı hesaplanır. `no_explicit` grubunda F1 ve ASC N/A; yanlış alarm oranı ve boş-set doğruluğu verilir. ASC alt grup macro-F1'i üç sabit sınıf üzerinden tanımlanır; bir sınıfın gerçek desteği yoksa sınıfın F1'i N/A olarak belirtilir, üç sınıfın tamamının desteği yoksa ana alt grup macro-F1'i N/A, varsa yalnız destekli sınıfların ortalaması ayrı etiketle raporlanabilir. Alt grup pair micro-F1'i tüm tahminleri hesaba katar. 30'dan az yorumlu hücreler keşifsel olarak işaretlenir (bu eşik güç garantisi değildir). Model başına ayrı grup skorları ve mümkünse bootstrap aralığı verilir. İnsan ve LLM etiketleri farklı grup üyeliklerine yol açabilir; aynı-ID etiket kaynağı karşılaştırmasında grupları sabit bir kaynağa göre tanımlayıp açıkça belirt.

| Grup | n yorum / n aspect | BERTurk E2E F1 | mDeBERTa E2E F1 | mmBERT E2E F1 | YTÜ E2E F1 |
|---|---|---|---|---|---|
| Single | — | — | — | — | — |
| Multi same | — | — | — | — | — |
| Multi mixed | — | — | — | — | — |
| Multi POS+NEG | — | — | — | — | — |
| Neutral-containing | — | — | — | — | — |

Çoklu aspect analizinde `multi_mixed E2E F1 − single E2E F1` farkını yüzde puan olarak raporla; tek başına nedensellik göstermez (gruplarda domain, uzunluk, etiket dağılımı farklı olabilir). Her model için sabit rastgele seçilmiş örnekler üzerinde kaçırılan hedef, yanlış span sınırı, yanlış polarite ve karşıt hedefe yanlış duygu aktarımı kategorilerinde hata analizi yap. Başarılı örnekler de göster; örnekleri sadece bir modelin avantajına göre seçme.

### 8.4 Akademik teslim çıktıları ve ek yöntem referansları

- Ham tahminler, seed bazında metrikler, mean ± SD tablosu, sınıf başına destek ve confusion matrix.
- Zorunlu insan benchmark: aday havuzu ve 30/30/40 seçim manifesti, kör görev dosyası, etiketleme arayüzü, kılavuz, tek araştırmacının 100 tamamlanmış etiketi, belirsizlik günlüğü, LLM–insan uyumu ve üç referans seti için skor tabloları.
- Çoklu aspect/karşıt polarite alt grup grafikleri, seed değişkenliği için hata çubukları, paired bootstrap aralıkları, VRAM ve latency tabloları.
- Deney protokolü, split manifest hash'i, model/dataset revision, bağımlılık sürümleri, eğitim konfigürasyonu ve çalıştırma logları. 10 makalelik ana SLR listesi aynen kalır; aşağıdakiler ek metodolojik kaynaklardır.

**E01** — Dodge et al. (2020). *Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping*. Açık ön baskı: https://arxiv.org/abs/2002.06305 . DOI: https://doi.org/10.48550/arXiv.2002.06305 . Seed etkisi ve deney tekrarı gerekçesi.

**E02** — Artstein & Poesio (2008). *Inter-Coder Agreement for Computational Linguistics*. Computational Linguistics. DOI: https://doi.org/10.1162/coli.07-034-R2 . Açık erişim: https://aclanthology.org/J08-4004/ . Anotatör uyumu ve uygun ölçüm seçimi.

**E03** — Jiang et al. (2019). *A Challenge Dataset and Effective Models for Aspect-Based Sentiment Analysis*. EMNLP-IJCNLP. DOI: https://doi.org/10.18653/v1/D19-1654 . Açık erişim: https://aclanthology.org/D19-1654/ . Çoklu aspect ve farklı polarite alt grupları için MAMS yaklaşımı.

**E04** — Tabakalı rastgele örneklemede orantısız tahsis: [Eurostat Sampling Guidelines](https://ec.europa.eu/eurostat/documents/3859598/5901961/KS-RA-08-003-EN.PDF/833f7740-0589-47e1-99a5-c14878a2c1a8). 30/30/40 bu çalışmanın benchmark tasarımıdır.

**E05** — Label Studio, [Text Named Entity Recognition template](https://labelstud.io/templates/named_entity.html). Karakter-span seçim arayüzü için teknik referans.

**YTÜ teknik doğrulaması:** https://cosmos-ytu.github.io/modernbert-tr/ (ABSA için beş seed, iki görev); https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr (LLM etiketleme ve test tanımı). YTÜ'nün yayımladığı checkpoint sonuçları kendi seed ortalamalarıyla karıştırılmamalıdır.

## 9. Uygulama sırası ve kabul kriterleri

| Aşama | Yapılacak işlem | Tamamlanma kriteri | Literatür |
|---|---|---|---|
| 0 | Ortam, GPU, üç model yükleme | Her model 2 head için forward/backward 1 batch | model kartları |
| 1 | Dataset snapshot ve audit | Ortak split manifesti, overlap/repeated span raporu | P08, YTÜ |
| 1b | Benchmark seçimi ve kör etiketleme arayüzü | 30/30/40 tekrarsız ID, sabit manifest, 100 tamamlanmış insan etiketi; tahminlerden önce dondur | E03–E05 |
| 2 | ATE preprocessing/test | BIO hizalama, Türkçe karakter ve çok kelimeli span unit test | P01/P05, YTÜ |
| 3 | ASC preprocessing/test | Aynı yorumda farklı aspect için farklı label | P01/P04 |
| 4 | BERTurk pilot (2 model) | Küçük batch overfit kontrolü, val F1 ve kaydedilmiş model | P01/P03 |
| 5 | İlk pipeline | Gold yerine tahmin edilen aspect ile end-to-end JSON, test metrik birim testi | P02/P09 |
| 6 | mDeBERTa ve mmBERT | Aynı görev, ortak veri; 4 ek model | P08/P10, model kartları |
| 7 | Final seed ve test | 18 bağımsız eğitim; seed bazında CSV ve ham JSONL tahminler; üç seed ortalama ± örneklem SD | P03/P08/P09, E01 |
| 7b | YTÜ hazır referans testi | 2 sabit checkpoint, aynı test manifesti, üç ana metrik + inference süre/VRAM | YTÜ model kartları |
| 7c | İnsan benchmark değerlendirmesi (zorunlu) | Aynı 100 ID üzerinde dört pipeline, iki etiket sürümü, üç ana metrik; 3 seed + sabit YTÜ | E02–E05, YTÜ dataset card |
| 8 | Analiz ve raporlama | Alt grup üç F1, aynı ID üzerinde LLM/insan skorları, confusion matrix, bootstrap CI, VRAM/süre | P05/P06/P08/P10, E01–E03 |
| 9 | Gradio UI | Serbest Türkçe yorum, dört pipeline seçimi, gerçek checkpoint tahmini | proje uygulaması |

Önerilen unit testler: (i) aynı yorumda pozitif/negatif iki hedef; (ii) iki kelimeli aspect; (iii) Türkçe karakterli ekli kelime; (iv) tekrarlanan span karantinası; (v) örtük-only cümle boş gold; (vi) yanlış polarity FP+FN; (vii) boş tahmin; (viii) pad ve subword -100; (ix) truncation; (x) split ID/text leakage. Pilot overfit kontrolü yalnız 16–32 train örneğinde, validation/test'e dokunmadan.

## 10. Bilimsel referansların kodla eşleştirilmesi

| Tasarım kararı | Kaynak |
|---|---|
| İki ayrı encoder, token + sequence head | P01 DOI 10.24203/2drscx54 |
| Extract-then-classify, exact çift değerlendirmesi | P02 DOI 10.18653/v1/P19-1051 |
| Basit linear baseline, seed tekrarları | P03 DOI 10.18653/v1/D19-5505 |
| Aspect koşullu sentence-pair giriş | P04 DOI 10.18653/v1/N19-1035 |
| Çok kelimeli span ve bağlam hata analizi | P05 DOI 10.18653/v1/2020.acl-main.293 |
| Hata yayılımı ve joint alternatif | P06 DOI 10.1007/s40747-024-01449-5 |
| Fine-tuning ablation ve isteğe bağlı LIME | P07 DOI 10.1016/j.engappai.2025.110632 |
| Türkçe encoder kıyas, split ve kaynak maliyeti | P08 DOI 10.3390/electronics15214949 |
| E2E micro-F1, multilingual benchmark | P09 DOI 10.18653/v1/2025.emnlp-main.128 |
| mDeBERTa, unseen-target testi | P10 DOI 10.3389/frai.2026.1844418 |

YTÜ hazır modelleri için first-subword ve sentence-pair protokolü: [teknik rapor](https://cosmos-ytu.github.io/modernbert-tr/).

Teknik kaynaklar: [YTÜ dataset](https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr), [YTÜ ATE](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-absa-extraction), [YTÜ ASC](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-absa-polarity), [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased), [mDeBERTa](https://huggingface.co/microsoft/mdeberta-v3-base), [mmBERT](https://huggingface.co/jhu-clsp/mmBERT-base), [HF token classification](https://huggingface.co/docs/transformers/tasks/token_classification), [HF sequence classification](https://huggingface.co/docs/transformers/tasks/sequence_classification).

**Son not:** Bu dosya yöntem tasarımı, kod iskeleti ve uygulanabilir deney planı içerir. V5 örnekleme kodu sentetik kayıtlarla test edilebilir; gerçek 100 ID henüz seçilmedi, etiketleme arayüzü henüz geliştirilmedi ve insan etiketleri oluşturulmadı. Dataset'in tüm satırları indirilip audit edilmedi, kodun harici bağımlılıklarla uçtan uca çalışması ve GPU tüketimi doğrulanmadı; sonuçlar üretilmedi. İlk gerçek adım kısa bir donanım/model smoke test ve ortak veri audit'i olmalıdır.
