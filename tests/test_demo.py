"""Arayüz duman testleri: kayıtlı test tahminleri ve rapor dosyaları gerekir."""
import pytest
from streamlit.testing.v1 import AppTest

from absa import ROOT

APP = str(ROOT / "app" / "demo.py")
pytestmark = pytest.mark.skipif(not (ROOT / "results" / "report.json").exists(),
                                reason="Önce python -m absa.evaluate --report")


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    return at


def test_tabs_and_results(app):
    assert [t.label for t in app.tabs] == ["🔍 Test gezgini", "✍️ Canlı deneme", "📊 Sonuçlar", "🏗️ Eğitim mimarisi"]
    texts = " ".join(m.value for m in app.markdown)
    assert "Veri setinin cevabı" in texts and "BERTurk" in texts and "YTÜ" in texts
    tables = [d.value for d in app.dataframe]
    assert any("Uçtan uca F1 (ana)" in t.columns for t in tables)
    assert any("Karar" in t.columns for t in tables)


def test_filters_random_and_seed(app):
    by_label = {s.label: s for s in app.selectbox}
    by_label["Alt grup"].set_value("insan etiketli 40 yorum").run()
    assert not app.exception
    assert "İnsan etiketi" in " ".join(m.value for m in app.markdown)
    app.toggle[0].set_value(True).run()
    app.button[0].click().run()  # rastgele getir
    app.selectbox(key="explorer_seed").set_value(2026).run()
    assert not app.exception
    assert "seed 2026" in " ".join(m.value for m in app.markdown)
    app.text_input[0].set_value("bulunmayacak-bir-ifade-xyz").run()
    assert any("uyan cümle yok" in i.value for i in app.info)


def test_live_prediction_with_trained_model(app):
    predict = next(b for b in app.button if b.label == "Tahmin et")
    predict.click().run(timeout=180)
    assert not app.exception
    assert any('"polarity"' in c.value for c in app.code)



def test_architecture_tab_for_every_encoder(app):
    texts = " ".join(m.value for m in app.markdown)
    assert "B-ASP" in texts and "-100 (devam)" in texts
    for model in ("berturk", "xlmr", "mmbert", "modernbert"):
        app.radio(key="arch_model").set_value(model).run()
        assert not app.exception
        charts = [c.proto.spec for c in app.get("graphviz_chart")]
        assert len(charts) == 3
        assert "MODEL 1" in charts[0] and "Sınıf ağırlığı" in charts[1] and "MODEL 2" in charts[2]
