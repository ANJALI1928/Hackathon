import ast
import unittest
from pathlib import Path
source = ast.parse((Path(__file__).resolve().parents[1]/'Inference/self_query_retriever.py').read_text())
ns = {}
exec(compile(ast.Module(body=[n for n in source.body if isinstance(n,ast.ClassDef)], type_ignores=[]),'retriever','exec'), ns)
class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.r = ns['SelfQueryRetriever'](None,[{'idx':1,'Project Year':2020},{'idx':2,'Project Year':2022},{'idx':3,'Project Year':2024},{'idx':4}])
    def cond(self, op, value):
        return {'comparator':op,'attribute':'Project Year','value':value}
    def test_comparison_direction(self):
        self.assertEqual(self.r.evaluate_filter(self.cond('gt',2021)),{2,3})
        self.assertEqual(self.r.evaluate_filter(self.cond('lte',2022)),{1,2})
    def test_boolean_union(self):
        self.assertEqual(self.r.evaluate_filter({'operator':'or','arguments':[self.cond('eq',2020),self.cond('eq',2024)]}),{1,3})
    def test_boolean_intersection(self):
        self.assertEqual(self.r.evaluate_filter({'operator':'and','arguments':[self.cond('gt',2020),self.cond('lt',2024)]}),{2})
    def test_membership(self):
        self.assertEqual(self.r.evaluate_filter(self.cond('in',[2020,2024])),{1,3})
    def test_cache_shape(self):
        self.r.store_value('Case Name','x',['a','b'])
        self.assertEqual(self.r.get_values('Case Name','x'),['a','b'])
