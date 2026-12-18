"""Test gezgini, canlı deneme ve sonuçlar (plan §9). Çalıştırma: python -m streamlit run app/demo.py

Gezgin ve Sonuçlar yalnız kayıtlı dosyaları okur (`python -m absa.evaluate`, `--report`,
`python -m absa.benchmark`, `python -m absa.human --score`); model yalnız canlı denemede yüklenir.
"""
import html
import json
import random
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import architecture  # noqa: E402
from absa import ROOT, load_config  # noqa: E402
from absa.data import load_split, read_jsonl, surface  # noqa: E402
from absa.evaluate import NAMES, PREDICTIONS, SYSTEMS, prediction_files  # noqa: E402
from absa.human import HUMAN_DIR, stratum  # noqa: E402
from absa.metrics import turkish_lower  # noqa: E402
from absa.pipeline import Pipeline  # noqa: E402

RESULTS = ROOT / "results"
LABELS = {"positive": "olumlu", "negative": "olumsuz", "neutral": "nötr"}
COLORS = {"positive": "46,160,67", "negative": "218,54,51", "neutral": "128,128,128"}
# Durum: (renk, özetteki ad); renk yanında simge ve yazı her zaman var
STATUS = {"✓ doğru": ("31,136,61", "doğru"), "✗ yanlış duygu": ("191,110,0", "yanlış duygu"),
          "✗ kaçan": ("207,34,46", "kaçan"), "✗ fazla": ("207,34,46", "fazla")}
SUBGROUPS = {
    "hepsi": lambda r, seen: True,
    "tek hedef": lambda r, seen: stratum(r) == "single",
    "çoklu hedef, aynı duygu": lambda r, seen: stratum(r) == "multi_same",
    "çoklu hedef, karışık duygu": lambda r, seen: stratum(r) == "multi_mixed",
    "hedefsiz": lambda r, seen: not r["gold"],
    "olumsuzluk": lambda r, seen: "negation" in r["flags"],
    "eğitimde görülmemiş hedef içeren": lambda r, seen: any(
        turkish_lower(surface(r, s, e)) not in seen for s, e, _ in r["gold"]),
    "insan etiketli 40 yorum": lambda r, seen: r["pool_id"] in load_human(),
}


def badge(text, polarity, mark=""):
    return (f'<span style="background:rgba({COLORS[polarity]},.3);border-radius:4px;padding:1px 5px;'
            f'margin-right:4px">{mark}{html.escape(text)} <small>({LABELS[polarity]})</small></span>')


def colored(text, offsets, spans, size="1.1rem"):
    """Metin; hedefler renkli ve duygusu yazılı."""
    parts, position = [], 0
    for start, end, polarity, *_ in sorted(spans):
        left, right = offsets[start][0], offsets[end - 1][1]
        parts += [html.escape(text[position:left]), badge(text[left:right], polarity)]
        position = right
    parts.append(html.escape(text[position:]))
    return f'<div style="font-size:{size};line-height:2.1">{"".join(parts)}</div>'


def compare(record, predicted):
    """Her hedef için: doğru, yanlış duygu, kaçan, fazla."""
    gold = {(s, e): p for s, e, p in record["gold"]}
    pred = {(s, e): p for s, e, p, *_ in predicted}
    rows = []
    for key in sorted(gold.keys() | pred.keys()):
        if key in gold and key in pred:
            status = "✓ doğru" if gold[key] == pred[key] else "✗ yanlış duygu"
        else:
            status = "✗ kaçan" if key in gold else "✗ fazla"
        rows.append({"hedef": surface(record, *key), "veri seti": LABELS.get(gold.get(key), "–"),
                     "tahmin": LABELS.get(pred.get(key), "–"), "durum": status})
    return rows


def is_wrong(record, predicted):
    return {tuple(g) for g in record["gold"]} != {tuple(p[:3]) for p in predicted}


@st.cache_data
def load_records():
    return load_split("test")


@st.cache_data
def load_train_targets():
    return {turkish_lower(surface(r, s, e)) for r in load_split("train") for s, e, _ in r["gold"]}


@st.cache_data
def load_human():
    path = HUMAN_DIR / "labels.jsonl"
    return {r["pool_id"]: r["gold"] for r in read_jsonl(path)} if path.exists() else {}


@st.cache_data
def load_predictions(name):
    return {row["pool_id"]: row["pred"] for row in read_jsonl(PREDICTIONS / f"{name}.jsonl")}


@st.cache_data
def load_json(name):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_resource
def load_pipeline(model, seed, ate_tag, asc_tag):
    return Pipeline(model, seed, {"ate": ate_tag, "asc": asc_tag} if seed else None)


def available_files():
    """{sistem: {seed: dosya adı}}; yalnız diskte olan test tahminleri."""
    selection = load_json("selection.json")
    if not selection:
        return {}
    config = load_config()
    seeds = config["training"]["seeds"]
    files = {}
    for system, names in prediction_files(config, selection["tags"]).items():
        by_seed = dict(zip(seeds if system != "ytu" else [None], names))
        files[system] = {s: n for s, n in by_seed.items() if (PREDICTIONS / f"{n}.jsonl").exists()}
    return {s: f for s, f in files.items() if f}


def random_sentence(size):
    st.session_state.index = random.randint(1, size)


def verdict(ok, size="1rem"):
    """Büyük, renkli sonuç etiketi; renk yanında simge ve yazı da var."""
    color, text = ("31,136,61", "✓ DOĞRU") if ok else ("207,34,46", "✗ HATALI")
    return (f'<span style="background:rgb({color});color:white;font-weight:700;font-size:{size};'
            f'padding:3px 12px;border-radius:999px;white-space:nowrap">{text}</span>')


def summary(rows):
    """'2 doğru · 1 kaçan' gibi kısa özet."""
    counts = {}
    for row in rows:
        counts[row["durum"]] = counts.get(row["durum"], 0) + 1
    return " · ".join(f"{n} {STATUS[k][1]}" for k, n in counts.items()) or "hedef yok, doğru"


def compare_table(rows):
    if not rows:
        return ""
    head = "".join(f'<th style="text-align:left;padding:6px 10px;color:#666;font-weight:500">{h}</th>'
                   for h in ("Hedef", "Veri seti", "Model", "Durum"))
    body = ""
    for row in rows:
        color, _ = STATUS[row["durum"]]
        body += (f'<tr style="border-top:1px solid rgba(128,128,128,.25)">'
                 f'<td style="padding:6px 10px"><b>{html.escape(row["hedef"])}</b></td>'
                 f'<td style="padding:6px 10px">{row["veri seti"]}</td>'
                 f'<td style="padding:6px 10px">{row["tahmin"]}</td>'
                 f'<td style="padding:6px 10px"><span style="background:rgba({color},.18);'
                 f'color:rgb({color});font-weight:700;padding:2px 8px;border-radius:6px">'
                 f'{row["durum"]}</span></td></tr>')
    return (f'<table style="width:100%;border-collapse:collapse;font-size:.95rem;margin-top:8px">'
            f'<tr>{head}</tr>{body}</table>')


def explorer_tab():
    files = available_files()
    if not files:
        st.info("Test tahmini yok. Önce: python -m absa.evaluate --model ... --split test")
        return
    records = load_records()
    st.markdown(f"Bu sekmede **test setinin {len(records):,} cümlesi** var. Modeller bu cümleleri "
                "eğitimde hiç görmedi; ayar seçiminde de kullanılmadı.".replace(",", "."))
    seeds = load_config()["training"]["seeds"]
    a, b = st.columns([3, 1])
    shown = a.multiselect("Gösterilecek modeller", list(files), default=list(files),
                          format_func=NAMES.get)
    seed = b.selectbox("Seed", seeds, key="explorer_seed",
                       help="Eğitilen modeller 3 farklı seed ile eğitildi; YTÜ tek modeldir.")
    runs = {s: load_predictions(files[s].get(seed) or next(iter(files[s].values())))
            for s in files}

    a, b, c = st.columns([1, 2, 2])
    domain = a.selectbox("Domain", ["hepsi", "ecommerce", "movie", "supplement"])
    subgroup = b.selectbox("Alt grup", list(SUBGROUPS))
    query = c.text_input("Metinde ara", placeholder="ör. kargo")
    a, b = st.columns([2, 2])
    errors_only = a.toggle(
        "Yalnızca modelin hata yaptığı cümleler",
        help="Açıkken yalnız seçilen modelin cevabının veri setinden farklı olduğu cümleler "
             "listelenir: en az bir hedefi kaçırmış, fazladan hedef bulmuş veya duyguyu "
             "yanlış vermiş.")
    error_model = b.selectbox("Hatalarına bakılacak model", shown or list(files),
                              format_func=NAMES.get, disabled=not errors_only)
    seen = load_train_targets()
    needle = turkish_lower(query.strip())
    pool = [r for r in records
            if domain in ("hepsi", r["domain"]) and SUBGROUPS[subgroup](r, seen)
            and (not errors_only or is_wrong(r, runs[error_model][r["pool_id"]]))
            and needle in turkish_lower(r["text"])]
    if not pool:
        st.info("Bu filtreye uyan cümle yok.")
        return
    wanted = st.query_params.get("id")
    if wanted and "index" not in st.session_state:
        st.session_state.index = next((i + 1 for i, r in enumerate(pool)
                                       if r["pool_id"] == wanted), 1)
    if st.session_state.get("index", 1) > len(pool):
        st.session_state.index = 1
    a, b = st.columns([3, 1], vertical_alignment="bottom")
    index = a.number_input(f"Test seti cümlesi (filtreye uyan {len(pool):,} cümleden)".replace(",", "."),
                           1, len(pool), key="index")
    b.button("🎲 Rastgele cümle", on_click=random_sentence, args=(len(pool),), width="stretch")
    record = pool[index - 1]

    with st.container(border=True):
        st.markdown(f'<div style="color:#888;font-size:.85rem">TEST SETİ · {record["pool_id"]} · '
                    f'{record["domain"]} · işaretler: {", ".join(record["flags"]) or "yok"}</div>'
                    '<div style="font-weight:700;font-size:1.05rem;margin-top:6px">'
                    'Veri setinin cevabı <span style="font-weight:400;color:#888">(LLM kaynaklı)</span></div>',
                    unsafe_allow_html=True)
        st.markdown(colored(record["text"], record["offsets"], record["gold"], "1.35rem")
                    if record["gold"] else "_Açık hedef yok._", unsafe_allow_html=True)
        human = load_human().get(record["pool_id"])
        if human is not None:
            st.markdown('<div style="font-weight:700;font-size:1.05rem">İnsan etiketi '
                        '<span style="font-weight:400;color:#888">(40 yorumluk benchmark)</span></div>',
                        unsafe_allow_html=True)
            st.markdown(colored(record["text"], record["offsets"], human, "1.2rem") if human
                        else "_Açık hedef yok._", unsafe_allow_html=True)

    results = {s: (runs[s][record["pool_id"]], compare(record, runs[s][record["pool_id"]]))
               for s in shown}
    if not results:
        return
    for column, (system, (predicted, rows)) in zip(st.columns(len(results)), results.items()):
        ok = not is_wrong(record, predicted)
        column.markdown(
            f'<div style="text-align:center;padding:10px;border-radius:12px;'
            f'background:rgba({"31,136,61" if ok else "207,34,46"},.08)">'
            f'<div style="font-weight:700;font-size:1.1rem;margin-bottom:6px">{NAMES[system]}</div>'
            f'{verdict(ok, "1.05rem")}<div style="font-size:.85rem;color:#888;margin-top:6px">'
            f'{summary(rows)}</div></div>', unsafe_allow_html=True)

    st.markdown("")
    columns = st.columns(2)
    for i, (system, (predicted, rows)) in enumerate(results.items()):
        with columns[i % 2], st.container(border=True):
            label = NAMES[system] + ("" if system == "ytu" else f" · seed {seed}")
            st.markdown(f'<div style="display:flex;justify-content:space-between;align-items:center">'
                        f'<span style="font-weight:700;font-size:1.35rem">{label}</span>'
                        f'{verdict(not is_wrong(record, predicted), "1.15rem")}</div>',
                        unsafe_allow_html=True)
            st.markdown(colored(record["text"], record["offsets"], predicted, "1.2rem")
                        if predicted else "_Hedef bulmadı._", unsafe_allow_html=True)
            st.markdown(compare_table(rows), unsafe_allow_html=True)


def live_tab():
    selection = load_json("selection.json")
    config = load_config()
    trained = [m for m in SYSTEMS if m != "ytu" and selection and f"{m}/ate" in selection["tags"]]
    a, b = st.columns(2)
    model = a.selectbox("Model", trained + ["ytu"], format_func=NAMES.get)
    seed = ate_tag = asc_tag = None
    if model != "ytu":
        seed = b.selectbox("Seed", config["training"]["seeds"], key="live_seed")
        ate_tag, asc_tag = selection["tags"][f"{model}/ate"], selection["tags"][f"{model}/asc"]
        st.caption(f"Hedef bulma: {ate_tag}, duygu: {asc_tag} (dev ile seçilen öğrenme oranları)")
    text = st.text_area("Türkçe bir yorum yazın", "Kargo hızlı geldi ama ürünün kumaşı çok ince.")
    if st.button("Tahmin et", type="primary") and text.strip():
        try:
            with st.spinner("Model yükleniyor ve tahmin ediliyor…"):
                result = load_pipeline(model, seed, ate_tag, asc_tag).predict([text])[0]
        except ValueError as error:
            st.error(f"{error}. Yorumu kısaltın.")
        else:
            show_prediction(text, result)


def show_prediction(text, result):
    """Renkli cümle, hedef başına kart (duygu + model skoru) ve ham JSON."""
    if not result:
        st.info("Yorumda açık bir hedef bulunamadı.")
        return
    parts, position = [], 0
    for item in sorted(result, key=lambda t: t["start"]):
        parts += [html.escape(text[position:item["start"]]), badge(item["target"], item["polarity"])]
        position = item["end"]
    parts.append(html.escape(text[position:]))
    with st.container(border=True):
        st.markdown(f'<div style="font-size:1.35rem;line-height:2.1">{"".join(parts)}</div>',
                    unsafe_allow_html=True)
    icons = {"positive": "😊", "negative": "😞", "neutral": "😐"}
    for column, item in zip(st.columns(min(len(result), 4)) * len(result), result):
        color = COLORS[item["polarity"]]
        column.markdown(
            f'<div style="border-radius:12px;padding:12px 14px;margin-bottom:10px;'
            f'background:rgba({color},.12);border-left:6px solid rgb({color})">'
            f'<div style="font-size:1.2rem;font-weight:700">{html.escape(item["target"])}</div>'
            f'<div style="font-size:1.05rem;margin:4px 0">{icons[item["polarity"]]} '
            f'<b>{LABELS[item["polarity"]].upper()}</b></div>'
            f'<div style="font-size:.8rem;color:#888">model skoru {item["score"]:.2f}</div>'
            f'<div style="background:rgba(128,128,128,.2);border-radius:4px;height:6px">'
            f'<div style="width:{item["score"] * 100:.0f}%;height:6px;border-radius:4px;'
            f'background:rgb({color})"></div></div></div>', unsafe_allow_html=True)
    with st.expander("JSON çıktısı"):
        st.code(json.dumps(result, ensure_ascii=False, indent=2), language="json")


def fmt(value):
    return f"{value['mean']:.3f}" + (f" ± {value['sd']:.3f}" if value["sd"] is not None else "")


def bootstrap_rows(comparisons):
    rows = []
    for name, v in comparisons.items():
        a, b = name.split("-")
        verdict = (f"üstün: {NAMES[a if v['difference'] > 0 else b]}" if v["significant"]
                   else "belirgin fark yok")
        rows.append({"Kıyas": f"{NAMES[a]} − {NAMES[b]}", "Fark": f"{v['difference']:+.4f}",
                     "Aralık": f"[{v['low']:+.4f}, {v['high']:+.4f}]", "Karar": verdict})
    return rows


def results_tab():
    report = load_json("report.json")
    if not report:
        st.info("Rapor yok. Önce: python -m absa.evaluate --report")
        return
    st.caption(f"Test seti: {report['test_sentences']} cümle. Eğitilen modellerde 3 seed "
               "ortalaması ± SD. YTÜ hazır modeldir (ek veriyle eğitilmiş), sıralamaya girmez.")
    main = report["main"]
    shown = [m for m in SYSTEMS if m in main]
    best = max((m for m in shown if m != "ytu"), key=lambda m: main[m]["e2e_f1"]["mean"])
    tie = report["bootstrap"]["berturk-xlmr"]
    cards = [("En yüksek uçtan uca F1", f"{main[best]['e2e_f1']['mean']:.3f}", NAMES[best]),
             ("Ana deney: BERTurk − XLM-RoBERTa", f"{tie['difference']:+.3f}",
              ("belirgin fark yok" if not tie["significant"] else "anlamlı fark")
              + "; BERTurk 2,5 kat küçük")]
    extra = report.get("bootstrap_extra", {}).get("modernbert-berturk")
    if extra:
        cards.append(("Ek deney: ModernBERT-TR − BERTurk", f"{extra['difference']:+.3f}",
                      "anlamlı fark" if extra["significant"] else "belirgin fark yok"))
    cards.append(("Test seti", f"{report['test_sentences']:,}".replace(",", "."),
                  "cümle, her model bir kez değerlendirildi"))
    for column, (title, value, note) in zip(st.columns(len(cards)), cards):
        column.markdown(
            f'<div style="border-radius:12px;padding:14px;background:rgba(37,125,224,.08);height:100%">'
            f'<div style="font-size:.85rem;color:#888">{title}</div>'
            f'<div style="font-size:1.7rem;font-weight:700;margin:2px 0">{value}</div>'
            f'<div style="font-size:.85rem;color:#888">{note}</div></div>', unsafe_allow_html=True)
    columns = {"e2e_f1": "Uçtan uca F1 (ana)", "ate_f1": "Hedef bulma F1",
               "asc_macro_f1": "Duygu macro-F1", "asc_neutral_f1": "Nötr F1",
               "text_pair_f1": "Metin tabanlı çift F1", "exact_match": "Tam doğru cümle"}
    st.subheader("Ana tablo")
    st.dataframe(pd.DataFrame([{"Model": NAMES[m], **{t: fmt(main[m][k]) for k, t in columns.items()}}
                               for m in shown]), hide_index=True, width="stretch")
    st.image(str(RESULTS / "figures" / "main_scores.png"))

    st.subheader("Hangi model daha iyi? (eşleştirilmiş bootstrap, %98,3 aralık)")
    rows = bootstrap_rows(report["bootstrap"])
    st.dataframe(rows, hide_index=True, width="stretch")
    if report.get("bootstrap_extra"):
        st.markdown("**Ek deney (plan §12):** ModernBERT-TR aynı protokolle, yalnız ABSA-TR ile "
                    "eğitildi. Ana sonuç değişmez; kıyaslar ayrı Bonferroni ailesidir.")
        st.dataframe(bootstrap_rows(report["bootstrap_extra"]), hide_index=True, width="stretch")
    st.image(str(RESULTS / "figures" / "bootstrap.png"))

    cost = report.get("benchmark")
    if cost:
        st.subheader("Maliyet")
        st.caption(f"{cost['device']}; gecikme batch 1, {cost['sentences']} test cümlesi, "
                   "seed 42 modelleri, float32.")
        rows = []
        for m in [m for m in shown if m in cost["systems"]]:
            row, train = cost["systems"][m], cost["systems"][m].get("training")
            rows.append({"Model": NAMES[m],
                         "Parametre (M)": round(sum(row["parameters_m"].values())),
                         "Gecikme p50 (ms)": round(row["p50_ms"], 1),
                         "Gecikme p95 (ms)": round(row["p95_ms"], 1),
                         "Tahmin VRAM (GiB)": round(row["inference_peak_vram_gib"], 2),
                         "Eğitim süresi (dk)": round(train["ate"]["minutes"]
                                                     + train["asc"]["minutes"], 1) if train else None,
                         "Eğitim VRAM (GiB)": round(max(t["peak_vram_gib"] for t in train.values()),
                                                    2) if train else None})
        st.dataframe(rows, hide_index=True, width="stretch")

    st.subheader("Duygu karışıklık matrisi")
    st.image(str(RESULTS / "figures" / "confusion.png"))
    st.subheader("Alt gruplar (betimsel)")
    st.image(str(RESULTS / "figures" / "subgroups.png"))

    human = load_json("human_benchmark.json")
    if human:
        st.subheader("İnsan benchmark'ı (40 yorum, betimsel)")
        st.caption("Uçtan uca F1. Tek anotatör; 40 yorum küçük olduğu için sıralama anlamlı değildir. "
                   "“Görülmemiş 23”: etiketlenirken veri seti cevabı görülmeyen yorumlar.")
        agreement = human["human_vs_dataset"]
        rows = [{"Etiketleyen": "İnsan", "Veri setine göre": round(agreement["all"]["e2e_f1"], 3),
                 "İnsana göre": None, "İnsana göre (görülmemiş 23)": None}]
        for m, refs in human["systems"].items():
            rows.append({"Etiketleyen": NAMES[m],
                         "Veri setine göre": round(refs["dataset"]["e2e_f1"]["mean"], 3),
                         "İnsana göre": round(refs["human"]["e2e_f1"]["mean"], 3),
                         "İnsana göre (görülmemiş 23)": round(refs["human_unseen"]["e2e_f1"]["mean"], 3)})
        st.dataframe(rows, hide_index=True, width="stretch")

    with st.expander("Bütün tablolar (results/report.md)"):
        st.markdown((RESULTS / "report.md").read_text(encoding="utf-8"))


st.set_page_config(page_title="Türkçe ABSA", layout="wide")
st.title("Türkçe ABSA")
st.caption("Veri seti etiketleri yapay zekâ modelleriyle üretilmiştir; kesin doğru kabul edilmemelidir. "
           "Skor, modelin kendi güven değeridir, olasılık değildir.")
explorer, live, results, design = st.tabs(
    ["🔍 Test gezgini", "✍️ Canlı deneme", "📊 Sonuçlar", "🏗️ Eğitim mimarisi"])
with explorer:
    explorer_tab()
with live:
    live_tab()
with results:
    results_tab()
with design:
    selection = load_json("selection.json")
    if selection:
        architecture.render(selection, load_config(), colored)
    else:
        st.info("Önce eğitim: python -m absa.experiment")
