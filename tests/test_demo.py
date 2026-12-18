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
    assert [t.label for t in app.tabs] == ["🔍 Test gezgini", "✍️ Canlı deneme", "📊 Sonuçlar"]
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
