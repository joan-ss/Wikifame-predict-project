"""Prove local fitting/routing isolation independently of classifier internals."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scripts.compare_global_local import fit_strategy

class GlobalLocalTest(unittest.TestCase):
    def test_domain_rows_never_cross_local_training_or_prediction(self):
        fitted=[]
        class FakeModel:
            def fit(self,frame,y):
                self.domains=set(frame.domain)
                fitted.append(set(frame.page_id))
            def predict_proba(self,frame):
                assert set(frame.domain)<=self.domains
                score=np.full(len(frame),.2 if self.domains=={'a'} else .8)
                return np.column_stack([1-score,score])
        train=pd.DataFrame({'domain':['a','a','b','b'],'page_id':['1','2','3','4'],'peak_next_7d':[0,1,1,0]})
        val=pd.DataFrame({'domain':['b','a','b','a'],'page_id':['3','1','4','2']})
        with patch('scripts.compare_global_local.build_pipeline',side_effect=lambda *a,**kw:FakeModel()):
            models,scores,counts=fit_strategy(train,val,{},[],True)
        self.assertEqual(fitted,[{'1','2'},{'3','4'}])
        np.testing.assert_array_equal(scores,[.8,.2,.8,.2])
        self.assertEqual(counts['a']['rows'],2)
        with self.assertRaises(ValueError):
            fit_strategy(train,pd.DataFrame({'domain':['unknown']}),{},[],True)

if __name__=='__main__': unittest.main()
