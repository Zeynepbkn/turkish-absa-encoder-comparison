"""Arayüzün "Eğitim mimarisi" sekmesi: iki modelli yapıyı ve eğitim protokolünü gerçek bir
eğitim cümlesi ve kayıtlı test tahminleri üzerinden gösterir. Model ağırlığı yüklemez;
yalnız tokenizer, config, run.json ve tahmin dosyalarını okur.
"""
import html
import json

import streamlit as st

from absa import ROOT
from absa.data import load_split, read_jsonl, surface
from absa.evaluate import NAMES, PREDICTIONS, checkpoint_dir, parameter_counts
from absa.models import load_tokenizer

TRAIN_EXAMPLE = "d02555"   # iki duygu, iki sözcüklü hedef; dört tokenizer'da da sözcük bölünür
TEST_EXAMPLE = "b1636"     # gezgindeki örnekle aynı
ATE_COLOR, ASC_COLOR, DATA_COLOR = "#257de0", "#f47230", "#6b7280"
LABEL_TR = {"positive": "olumlu", "negative": "olumsuz", "neutral": "nötr"}


@st.cache_data
def example(split, pool_id):
    return next(r for r in load_split(split) if r["pool_id"] == pool_id)


@st.cache_resource
def tokenizer_for(model):
    from absa import load_config
    return load_tokenizer(model, "ate", load_config())


@st.cache_data
def run_record(model, task, tag, seed):
    path = ROOT / "runs" / model / task / tag / f"seed{seed}" / "run.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def sizes(model, tags_json):
    from absa import load_config
    tags, config = json.loads(tags_json), load_config()
    return {task: parameter_counts(checkpoint_dir(model, task, tags, config))
            for task in ("ate", "asc")}


def node(name, label, color, fill=True):
    style = f'style="rounded,filled" fillcolor="{color}22"' if fill else 'style="rounded"'
    return f'{name} [label="{label}" shape=box {style} color="{color}" penwidth=1.6];'


def chip(text, color, light=".14"):
    return (f'<span style="display:inline-block;background:{color}{light.replace(".", "")[:2]};'
            f'border:1.5px solid {color};border-radius:8px;padding:4px 10px;margin:3px;'
            f'font-family:monospace;font-size:.95rem">{html.escape(text)}</span>')


def step(number, title, text):
    st.markdown(f'<div style="margin-top:18px"><span style="background:#191919;color:white;'
                f'border-radius:999px;padding:2px 10px;font-weight:700">{number}</span> '
                f'<span style="font-size:1.25rem;font-weight:700">{title}</span></div>'
                f'<div style="color:#666;margin:4px 0 8px">{text}</div>', unsafe_allow_html=True)


def bio_labels(record):
    labels = ["O"] * len(record["words"])
    for start, end, _ in record["gold"]:
        labels[start] = "B-ASP"
        for i in range(start + 1, end):
            labels[i] = "I-ASP"
    return labels


def overview_chart(model, tags, config):
    name = NAMES[model].replace(" (ek)", "")
    lr = {t: tags[f"{model}/{t}"].removeprefix("lr") for t in ("ate", "asc")}
    return f"""digraph {{
  rankdir=LR; nodesep=0.5; ranksep=0.7; fontname="Helvetica"; newrank=true;
  node [fontname="Helvetica" fontsize=13]; edge [color="#888888" arrowsize=0.8];
  {node("data", "ABSA-TR train\\n11.993 cümle\\n(LLM etiketli)", DATA_COLOR)}
  {node("prep", "Veri hazırlama\\nsözcüklere böl,\\nhedef konumlarını bul", DATA_COLOR)}
  {node("ate_data", "ATE örnekleri\\nsözcük → O / B-ASP / I-ASP\\n13.405 hedef", ATE_COLOR)}
  {node("pre", f"Ön eğitimli\\n{name}\\n(iki ayrı kopya)", "#191919", fill=False)}
  {node("asc_data", "ASC örnekleri\\n(yorum, hedef) → duygu\\n13.354 çift", ASC_COLOR)}
  {node("m1", f"MODEL 1 · ATE\\n{name} + token head\\nLR {lr['ate']}", ATE_COLOR)}
  {node("m2", f"MODEL 2 · ASC\\n{name} + çift head\\nLR {lr['asc']}", ASC_COLOR)}
  {node("pipe", "Pipeline\\nönce Model 1,\\nsonra her hedef\\niçin Model 2", "#191919", fill=False)}
  {node("dev", "Dev seti (688)\\nher epoch ölçüm,\\nerken durdurma, LR seçimi", DATA_COLOR)}
  {{rank=same; ate_data; pre; asc_data;}}
  {{rank=same; m1; m2; dev;}}
  data -> prep; prep -> ate_data; prep -> asc_data;
  ate_data -> m1; pre -> m1; pre -> m2; asc_data -> m2;
  m1 -> dev [style=dashed dir=back]; m2 -> dev [style=dashed dir=back constraint=false];
  m1 -> pipe; m2 -> pipe;
}}"""


def protocol_chart(model, selection, config):
    search = selection["search_dev"]
    seeds = config["training"]["seeds"]

    def scores(task):
        chosen = selection["tags"][f"{model}/{task}"].removeprefix("lr")
        return "\\n".join(f"{'► ' if float(lr) == float(chosen) else ''}{float(lr):g}: {v:.3f}"
                          for lr, v in search[f"{model}/{task}"].items())
    weights = selection["class_weight_dev"]
    return f"""digraph {{
  rankdir=LR; nodesep=0.3; ranksep=0.5; fontname="Helvetica";
  node [fontname="Helvetica" fontsize=11]; edge [color="#888888" arrowsize=0.7];
  {node("w", f"1 · Sınıf ağırlığı\\n(bir kez, BERTurk ASC)\\nağırlıksız {weights['none']:.3f}\\nsqrt {weights['sqrt']:.3f}\\n► ağırlıksız", DATA_COLOR)}
  {node("a", f"2a · LR araması ATE\\nseed {seeds[0]}, dev span-F1\\n{scores('ate')}", ATE_COLOR)}
  {node("b", f"2b · LR araması ASC\\nseed {seeds[0]}, dev macro-F1\\n{scores('asc')}", ASC_COLOR)}
  {node("f", f"3 · Final eğitimler\\nseçilen LR ile\\nseed {seeds[1]} ve {seeds[2]}\\n(seed {seeds[0]} aramadan)", "#191919", fill=False)}
  {node("t", "4 · Test seti (3.350)\\nayarlar dondurulduktan\\nsonra bir kez", "#cf222e")}
  w -> a; w -> b; a -> f; b -> f; f -> t;
}}"""


def wrap(text, width=34):
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "\\n".join(lines + [line])


def inference_chart(record, predicted, model):
    name = NAMES[model].replace(" (ek)", "")
    text = record["text"].replace('"', "'")
    targets = sorted(predicted, key=lambda p: p[0])
    colors = {"positive": "#1f883d", "negative": "#cf222e", "neutral": "#6b7280"}
    lines = [f"""digraph {{
  rankdir=LR; nodesep=0.3; ranksep=0.6; fontname="Helvetica";
  node [fontname="Helvetica" fontsize=13]; edge [color="#888888" arrowsize=0.8];
  {node("in", "Yorum\\n" + wrap(text), DATA_COLOR)}
  {node("m1", f"MODEL 1 · ATE\\n{name}", ATE_COLOR)}
  in -> m1;"""]
    if not targets:
        lines.append(f'  {node("none", "hedef bulunamadı", DATA_COLOR)} m1 -> none;')
    for i, (start, end, polarity, score) in enumerate(targets):
        target = surface(record, start, end).replace('"', "'")
        lines.append(f'  {node(f"c{i}", f"MODEL 2 · ASC\\n(yorum, “{target}”)", ASC_COLOR)}')
        lines.append(f'  {node(f"o{i}", f"{target}\\n{LABEL_TR[polarity].upper()} · skor {score:.2f}", colors[polarity])}')
        lines.append(f'  m1 -> c{i} [label=" hedef {i + 1}" fontsize=11]; c{i} -> o{i};')
    lines.append("}")
    return "\n".join(lines)


def render(selection, config, colored):
    tags = selection["tags"]
    trained = [m for m in NAMES if m != "ytu" and f"{m}/ate" in tags and f"{m}/asc" in tags]
    st.markdown("Her sistem **iki ayrı modelden** oluşur. İkisi de aynı ön eğitimli encoder'dan "
                "başlar, ama **ayrı ayrı** ve farklı görevler için eğitilir: Model 1 hedefleri bulur "
                "(ATE), Model 2 her hedefin duygusunu verir (ASC). Aşağıdaki şemalar seçtiğiniz "
                "encoder'ın gerçek ayarlarını ve eğitim setinden gerçek bir cümleyi kullanır.")
    model = st.radio("Encoder", trained, format_func=NAMES.get, horizontal=True, key="arch_model")
    seed = config["training"]["seeds"][0]

    step(1, "Genel akış", "Veri iki farklı eğitim örneğine dönüşür; aynı encoder'ın iki kopyası "
         "ayrı ayrı eğitilir. Kesikli oklar: dev seti yalnız ölçüm ve seçim için kullanılır.")
    st.graphviz_chart(overview_chart(model, tags, config), width="stretch")

    record = example("train", TRAIN_EXAMPLE)
    step(2, "Eğitim setinden bir örnek",
         f"Eğitim cümlesi <code>{TRAIN_EXAMPLE}</code> ve veri setindeki etiketleri:")
    with st.container(border=True):
        st.markdown(colored(record["text"], record["offsets"], record["gold"], "1.35rem"),
                    unsafe_allow_html=True)

    step(3, "Model 1'in (ATE) gördüğü örnek: her sözcüğe bir etiket",
         "B-ASP hedefin ilk sözcüğü, I-ASP devamı, O hedef değil. Çok sözcüklü hedef "
         "(\"Çekim gücü\") B + I olarak işaretlenir.")
    labels = bio_labels(record)
    colors = {"O": "#9ca3af", "B-ASP": ATE_COLOR, "I-ASP": "#7fb2ee"}
    st.markdown("".join(
        f'<div style="display:inline-block;text-align:center;margin:4px">{chip(w, colors[l])}'
        f'<div style="font-weight:700;color:{colors[l]};font-size:.9rem">{l}</div></div>'
        for w, l in zip(record["words"], labels)), unsafe_allow_html=True)

    tokenizer = tokenizer_for(model)
    encoding = tokenizer(record["words"], is_split_into_words=True)
    tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"])
    previous, cells = None, []
    for token, word in zip(tokens, encoding.word_ids()):
        if word is None:
            label, color = "-100 (özel)", "#d1d5db"
        elif word != previous:
            label, color = labels[word], colors[labels[word]]
        else:
            label, color = "-100 (devam)", "#d1d5db"
        previous = word
        cells.append(f'<div style="display:inline-block;text-align:center;margin:3px">'
                     f'{chip(token, color)}<div style="font-size:.8rem;color:#666">{label}</div></div>')
    st.markdown(f"**{NAMES[model].replace(' (ek)', '')} tokenizer'ı bu cümleyi {len(tokens)} "
                "token'a böler.** Etiket her sözcüğün yalnız ilk parçasına verilir; diğer parçalar ve "
                "özel tokenlar loss'a girmez (-100).", unsafe_allow_html=True)
    st.markdown("".join(cells), unsafe_allow_html=True)
    counts = {m: len(tokenizer_for(m)(record["words"], is_split_into_words=True)["input_ids"])
              for m in [m for m in NAMES if m != "ytu" and f"{m}/ate" in tags]}
    st.caption("Aynı cümle, özel tokenlar dahil: " + " · ".join(
        f"{NAMES[m].replace(' (ek)', '')} {n} token" for m, n in counts.items())
        + f" ({len(record['words'])} sözcük). Türkçe sözlüklü encoder'lar sözcükleri daha az böler.")

    step(4, "Model 2'nin (ASC) gördüğü örnekler: her hedef için ayrı bir çift",
         "Girdi yorum ile hedef metninin birleşimidir; model bu çift için tek bir duygu seçer. "
         "Bir cümlede kaç hedef varsa o kadar ASC örneği çıkar.")
    tokenizer_asc = load_tokenizer(model, "asc", config)
    for start, end, polarity in record["gold"]:
        target = surface(record, start, end)
        joined = tokenizer_asc.decode(tokenizer_asc(record["text"], target)["input_ids"])
        color = {"positive": "#1f883d", "negative": "#cf222e", "neutral": "#6b7280"}[polarity]
        st.markdown(f'<div style="margin:6px 0">{chip(joined, ASC_COLOR)} → '
                    f'<span style="background:{color};color:white;border-radius:999px;padding:3px 12px;'
                    f'font-weight:700">{LABEL_TR[polarity].upper()}</span></div>',
                    unsafe_allow_html=True)

    step(5, "Eğitim protokolü", "Bütün encoder'lar için aynı sıra. ► seçilen seçenek; sayılar dev "
         "skorlarıdır. Test seti bu adımların hiçbirinde kullanılmaz.")
    st.graphviz_chart(protocol_chart(model, selection, config), width="stretch")
    rows = []
    for task, label in (("ate", "Model 1 · ATE"), ("asc", "Model 2 · ASC")):
        runs = [run_record(model, task, tags[f"{model}/{task}"], s) for s in config["training"]["seeds"]]
        runs = [r for r in runs if r]
        encoder, head = sizes(model, json.dumps(tags))[task]
        rows.append({"Model": label, "Öğrenme oranı": tags[f"{model}/{task}"].removeprefix("lr"),
                     "Parametre": f"{encoder / 1e6:.0f} M encoder + {head:,} head",
                     "Çalışan epoch (3 seed)": ", ".join(f"{r['epochs_run']:.0f}" for r in runs),
                     "En iyi epoch": ", ".join(f"{r['best_epoch']:.0f}" for r in runs),
                     "Süre (dk)": ", ".join(f"{r['seconds'] / 60:.1f}" for r in runs)})
    st.dataframe(rows, hide_index=True, width="stretch")
    training = config["training"]
    st.caption(f"Ortak ayarlar: batch {training['batch_size']}, en çok {training['max_length']} token, "
               f"AdamW (weight decay {training['weight_decay']}), %{training['warmup_ratio'] * 100:.0f} "
               f"warmup + doğrusal azalma, en çok {training['max_epochs']} epoch, dev iyileşmezse "
               f"{training['early_stopping_patience']} epoch sonra durur, BF16 autocast.")

    step(6, "Tahmin anında: iki model sırayla çalışır",
         f"Test cümlesi <code>{TEST_EXAMPLE}</code> için {NAMES[model].replace(' (ek)', '')} "
         f"(seed {seed}) kayıtlı tahmini. Model 1 hedefleri bulur, Model 2 her hedef için ayrı çalışır.")
    test_record = example("test", TEST_EXAMPLE)
    name = f"test_{model}_{tags[f'{model}/ate']}_{tags[f'{model}/asc']}_seed{seed}.jsonl"
    path = PREDICTIONS / name
    if path.exists():
        predicted = next(r["pred"] for r in read_jsonl(path) if r["pool_id"] == TEST_EXAMPLE)
        st.graphviz_chart(inference_chart(test_record, predicted, model), width="stretch")
        st.markdown("Veri setinin cevabı: " + colored(test_record["text"], test_record["offsets"],
                                                       test_record["gold"], "1.1rem"),
                    unsafe_allow_html=True)
    else:
        st.info("Bu model için test tahmini yok.")
