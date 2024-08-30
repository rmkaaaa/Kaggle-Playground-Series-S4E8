import unittest
import pandas as pd
from check_output import validate

class Checks(unittest.TestCase):
    def test_schema_and_values(self):
        s = pd.DataFrame([[1, 'p'], [2, 'p']],columns=['id', 'label'])
        validate(s.rename(columns={'label':'class'}),s.rename(columns={'label':'class'}))
        for bad in (s.iloc[::-1],s.iloc[:1],s.assign(id=1),s.drop(columns='id'),
                    s.assign(label=1.2),s.assign(label=float('nan'))):
            with self.assertRaises(ValueError):
                validate(bad.rename(columns={'label':'class'}),s.rename(columns={'label':'class'}))
