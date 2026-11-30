"""An estimate belongs to the current uninterrupted property/model selection."""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[1]
class EstimateStateTests(unittest.TestCase):
    def start(self):
        return AppTest.from_file(str(ROOT/'website_files/app.py'),default_timeout=60).run()
    def show(self,app):
        next(b for b in app.button if b.label=='Show estimate').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric),1)
    def test_model_away_and_back_requires_new_request(self):
        app=self.start();self.show(app);price=app.metric[0].value
        app.run()  # Ordinary rerun of the same selection retains the estimate.
        self.assertEqual(app.metric[0].value,price)
        next(s for s in app.selectbox if s.label=='Prediction model').set_value('LightGBM').run()
        self.assertEqual(len(app.metric),0)
        next(s for s in app.selectbox if s.label=='Prediction model').set_value('XGBoost (selected)').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric),0)
        self.assertNotIn('estimate',app.session_state)
        self.show(app)
        self.assertEqual(app.metric[0].value,price)
    def test_property_away_and_back_requires_new_request(self):
        app=self.start();original=next(b.key for b in app.button if b.label=='Selected ✓')
        self.show(app);price=app.metric[0].value
        next(b for b in app.button if b.label=='Choose property').click().run()
        self.assertEqual(len(app.metric),0)
        next(b for b in app.button if b.key==original).click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric),0)
        self.assertNotIn('estimate',app.session_state)
        self.show(app)
        self.assertEqual(app.metric[0].value,price)
