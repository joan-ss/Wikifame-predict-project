import unittest
import numpy as np
import pandas as pd
from scripts.experiment_error_features import error_features

class ErrorFeaturesTest(unittest.TestCase):
    def test_calendar_alignment_and_causality(self):
        dates=pd.date_range('2023-01-01','2025-03-20')
        history=pd.DataFrame({'date':dates,'page_id':'a','lag_1':100.})
        history.loc[history.date.eq('2024-03-14'),'lag_1']=600.
        history.loc[history.date.between('2025-03-10','2025-03-12'),'lag_1']=400.
        result=error_features(history)
        key=(pd.Timestamp('2025-03-10'),'a')
        self.assertEqual(result.loc[key,'calendar_year_max_ratio'],3.)
        self.assertEqual(result.loc[key,'calendar_year_high_days'],1.)
        self.assertEqual(result.loc[(pd.Timestamp('2025-03-12'),'a'),'active_peak_age'],3.)
        changed=history.copy()
        changed.loc[changed.date>'2025-03-10','lag_1']=999999.
        after=error_features(changed)
        pd.testing.assert_frame_equal(result.loc[:key],after.loc[:key])

if __name__=='__main__': unittest.main()
