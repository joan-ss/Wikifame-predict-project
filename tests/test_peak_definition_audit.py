"""Guard diagnostic label semantics and calendar boundaries."""

import unittest

import numpy as np
import pandas as pd

from scripts.audit_peak_definition import classify, future_max


class DefinitionAuditTest(unittest.TestCase):
    def test_strict_threshold_and_unknown_history(self):
        views = pd.DataFrame({'a':[100.]*35+[200.,201.,100.,250.]},index=pd.date_range('2024-01-01',periods=39))
        result = classify(views)
        self.assertTrue(result['high'].iloc[:30].isna().all().all())
        self.assertEqual(result['high'].iloc[35,0],0)
        self.assertEqual(result['starts'].iloc[36,0],1)
        self.assertEqual(result['starts'].iloc[38,0],1)
        merged = classify(views,gap=2)
        self.assertEqual(merged['starts'].iloc[38,0],0)

    def test_future_window_excludes_today_and_day_eight(self):
        for at,expected in [(0,0),(1,1),(7,1),(8,0)]:
            data = pd.DataFrame({'a':np.zeros(20)})
            data.iloc[at,0]=1
            self.assertEqual(future_max(data).iloc[0,0],expected)
        late = pd.DataFrame({'a':np.zeros(30)})
        late.iloc[14,0]=1
        self.assertEqual(future_max(late,8,14).iloc[0,0],1)
        self.assertTrue(future_max(late,8,14).iloc[-14:].isna().all().all())

    def test_no_future_or_peer_dependence(self):
        dates = pd.date_range('2024-01-01',periods=60)
        views = pd.DataFrame({'a':100+np.arange(60),'b':np.full(60,200)},index=dates)
        before = classify(views)
        altered = views.copy()
        altered.loc[dates[45]:,'a']=99999
        altered['b']=0
        after = classify(altered)
        for name in before:
            pd.testing.assert_series_equal(before[name]['a'].iloc[:45],after[name]['a'].iloc[:45])


if __name__ == '__main__':
    unittest.main()
