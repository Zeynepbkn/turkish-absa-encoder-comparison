"""Kör etiketleme ekranı (plan §7.3). Çalıştırma: python -m streamlit run app/annotate.py

Yalnız görev dosyalarını okur; veri setinin etiketlerini ve model tahminlerini yüklemez.
"""
import html
import re
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from absa import human
from absa.data import read_jsonl, surface

LABELS = {"positive": "Olumlu", "negative": "Olumsuz", "neutral": "Nötr"}
COLORS = {"positive": "46,160,67", "negative": "218,54,51", "neutral": "128,128,128"}
MODES = {"Deneme (10 yorum)": "practice_", f"Gerçek etiketleme ({human.size()} yorum)": ""}


def highlighted(task, targets):
    """Orijinal metin; işaretli hedefler renkli ve yazılı gösterilir."""
    text, parts, position = task["text"], [], 0
    for start, end, polarity in targets:
        left, right = task["offsets"][start][0], task["offsets"][end - 1][1]
        parts.append(html.escape(text[position:left]))
        parts.append(f'<span style="background:rgba({COLORS[polarity]},.3);border-radius:4px;'
                     f'padding:2px 4px">{html.escape(text[left:right])} '
                     f'<small>({LABELS[polarity]})</small></span>')
        position = right
    parts.append(html.escape(text[position:]))
    return f'<div style="font-size:1.35rem;line-height:2.1;white-space:pre-wrap">{"".join(parts)}</div>'


def word_label(task, index):
    """Düğme yazısı. Streamlit seçenekleri yazısıyla tanıdığı için tekrarlanan
    kelimeler, kaçıncı geçiş olduklarını belirten görünmez karakterlerle ayrılır."""
    word = surface(task, index, index + 1)
    earlier = sum(surface(task, i, i + 1) == word for i in range(index))
    return re.sub(r"([^\w\s])|_", lambda m: "\\" + m.group(), word) + "\u200b" * earlier


st.set_page_config(page_title="Yorum etiketleme", layout="centered")
st.title("Yorum etiketleme")
if not (human.HUMAN_DIR / "tasks.jsonl").exists():
    st.error("Önce seçim yapılmalı: python -m absa.human")
    st.stop()

prefix = MODES[st.radio("Bölüm", list(MODES), horizontal=True)]
tasks = read_jsonl(human.HUMAN_DIR / f"{prefix}tasks.jsonl")
if not prefix:
    tasks = tasks[:human.size()]
annotations_path = human.HUMAN_DIR / f"{prefix}annotations.json"
labels_path = human.HUMAN_DIR / "labels.jsonl"
annotations = human.load_annotations(annotations_path)
done = [annotations.get(t["pool_id"], {}).get("done", False) for t in tasks]
frozen = not prefix and labels_path.exists()

with st.expander("Etiketleme kılavuzu", expanded=bool(prefix)):
    st.markdown((Path(__file__).parent / "kilavuz.md").read_text(encoding="utf-8"))

position_key = f"{prefix}position"
if position_key not in st.session_state:      # kaldığı yerden devam
    st.session_state[position_key] = done.index(False) if False in done else 0
position = st.session_state[position_key]
task = tasks[position]
entry = {"targets": [], "note": "", "done": False, **annotations.get(task["pool_id"], {})}


# Düğme işlemleri; Streamlit bunları sayfa yeniden çizilmeden önce çalıştırır.
def save(**changes):
    """Her değişiklik hemen diske yazılır; düzenlenen yorum yeniden onay ister."""
    annotations[task["pool_id"]] = {**entry, "done": False, **changes}
    human.save_annotations(annotations_path, annotations)


def add(start, end, polarity):
    try:
        save(targets=human.add_target(entry["targets"], start, end, polarity))
    except ValueError as error:
        st.error(str(error))
    else:
        st.session_state["version"] += 1      # kelime seçimini temizler


def delete(index):
    save(targets=entry["targets"][:index] + entry["targets"][index + 1:])


def save_note(key):
    save(note=st.session_state[key], done=entry["done"])


def move(step):
    st.session_state[position_key] = min(max(position + step, 0), len(tasks) - 1)


def finish():
    save(done=True)
    move(1)


st.progress(sum(done) / len(tasks), text=f"{sum(done)} / {len(tasks)} yorum tamamlandı")
st.subheader(f"Yorum {position + 1} / {len(tasks)}{' ✓' if entry['done'] else ''}")
st.markdown(highlighted(task, entry["targets"]), unsafe_allow_html=True)

selected = []
if frozen:
    st.info("Etiketler donduruldu; yalnız görüntüleyebilirsiniz.")
else:
    words = [i for i in range(len(task["offsets"])) if re.search(r"\w", surface(task, i, i + 1))]
    version = st.session_state.setdefault("version", 0)
    selected = st.pills(
        "Hedefin kelimelerine tıklayın (çok kelimeliyse ilk ve son kelime yeter)", words,
        selection_mode="multi", format_func=lambda i: word_label(task, i),
        key=f"words_{task['pool_id']}_{version}")
    start, end = (min(selected), max(selected) + 1) if selected else (0, 0)
    if selected:
        st.text(f"Seçilen hedef: {surface(task, start, end)}")
    for column, (polarity, label) in zip(st.columns(3), LABELS.items()):
        column.button(label, key=polarity, disabled=not selected, width="stretch",
                      on_click=add, args=(start, end, polarity))

    for i, (start, end, polarity) in enumerate(entry["targets"]):
        left, right = st.columns([4, 1], vertical_alignment="center")
        left.text(f"{surface(task, start, end)}: {LABELS[polarity]}")
        right.button("Sil", key=f"delete_{i}", width="stretch", on_click=delete, args=(i,))

    note_key = f"note_{task['pool_id']}"
    st.text_input("Not (isteğe bağlı)", entry["note"], key=note_key,
                  on_change=save_note, args=(note_key,))

back, skip, confirm = st.columns([1, 1, 2])
back.button("Önceki", disabled=position == 0, width="stretch", on_click=move, args=(-1,))
skip.button("Sonraki", disabled=position == len(tasks) - 1, width="stretch",
            on_click=move, args=(1,))
if not frozen:
    confirm.button("Kaydet ve ilerle" if entry["targets"] else "Açık hedef yok, ilerle",
                   type="primary", disabled=bool(selected), width="stretch", on_click=finish)
    if selected:
        st.caption("Devam etmek için seçili kelimeye duygu verin veya seçimi kaldırın.")

if all(done) and prefix:
    st.success("Deneme bitti. Hazırsanız yukarıdan gerçek etiketlemeye geçin.")
elif all(done) and not frozen:
    st.success("Bütün yorumlar tamamlandı. İsterseniz geri dönüp kontrol edin.")
    sure = st.checkbox("Kontrol ettim; dondurduktan sonra değiştiremeyeceğimi biliyorum")
    st.button("Etiketleri dondur", disabled=not sure,
              on_click=human.freeze, args=(tasks, annotations, labels_path))
