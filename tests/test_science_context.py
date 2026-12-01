import unittest
import pandas as pd
from scripts.experiment_science_context import context_features

class ScienceContextTest(unittest.TestCase):
    def test_calendar_boundaries_and_announcement_availability(self):
        history=pd.DataFrame({'date':pd.date_range('2024-12-24','2025-01-05'),'page_id':'a'})
        anniversaries=pd.DataFrame([dict(page_id='a',historical_date='1900-01-01')])
        events=pd.DataFrame([dict(page_id='a',domain='ciencia_tecnologia',status='verificado',
                                 scheduled_date='2025-01-03',announcement_date='2024-12-28')])
        result=context_features(history,anniversaries,events)
        def at(day,field): return result.loc[(pd.Timestamp(day),'a'),field]
        self.assertEqual(at('2024-12-24','anniversary_next_7d'),0)
        self.assertEqual(at('2024-12-25','anniversary_next_7d'),1)
        self.assertEqual(at('2025-01-01','anniversary_next_7d'),0)
        self.assertEqual(at('2025-01-01','days_to_anniversary'),365)
        self.assertEqual(at('2024-12-28','science_event_days'),31)
        self.assertEqual(at('2024-12-29','science_event_days'),5)
        self.assertEqual(at('2024-12-29','science_event_count_7d'),1)
        self.assertEqual(at('2025-01-03','science_event_count_7d'),0)
        more=events.copy(); more['announcement_date']='2025-01-01'
        later=context_features(history,anniversaries,more)
        self.assertEqual(later.loc[(pd.Timestamp('2024-12-29'),'a'),'science_event_count_7d'],0)

if __name__=='__main__': unittest.main()
