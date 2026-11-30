import json
import unittest

import numpy as np
import pandas as pd

from scripts.ablate_peak_risk import ROOT, reduced_pipeline, temporal_permutations


class AblationTest(unittest.TestCase):
    def test_removed_features_are_excluded_from_transformers(self):
        config=json.loads((ROOT/'models/peak_risk/selection.json').read_text())['selected']
        removed=['lag_1','domain','scheduled_event_next_7d','views_to_peak_threshold']
        model=reduced_pipeline(config,removed)
        used=[f for _,_,fields in model.named_steps['preprocessing'].transformers for f in fields]
        self.assertEqual(len(used),28)
        self.assertFalse(set(used)&set(removed))
        self.assertIn('peak_start_rate_365d',used)
        with self.assertRaises(ValueError):
            reduced_pipeline(config,['not_a_feature'])

    def test_block_permutations_preserve_rows_and_block_order(self):
        frame=pd.DataFrame({'page_id':['a']*17+['b']*17})
        first=list(temporal_permutations(frame,2))
        again=list(temporal_permutations(frame,2))
        for permutation,other in zip(first,again):
            np.testing.assert_array_equal(permutation,other)
            np.testing.assert_array_equal(np.sort(permutation),np.arange(34))
            for base in (0,17):
                for offset in (0,7,14):
                    block=permutation[base+offset:base+min(offset+7,17)]
                    np.testing.assert_array_equal(np.diff(block),np.ones(len(block)-1))


if __name__=='__main__':
    unittest.main()
