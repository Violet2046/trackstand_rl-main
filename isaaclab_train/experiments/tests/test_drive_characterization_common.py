import ast
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from drive_characterization_common import make_plan

class PlanTests(unittest.TestCase):
    def test_default_plan(self):
        plan=make_plan()
        self.assertEqual(len(plan),605)
        self.assertEqual([t.trial for t in plan],list(range(1,606)))
        self.assertEqual([t.target_rad_s for t in plan[:600]],[s*i/10 for i in range(1,301) for s in (1,-1)])
        self.assertEqual(sum(t.duration_s+t.rest_s for t in plan),4260.)
        for t in plan[600:]:
            self.assertAlmostEqual(t.target(.25/t.frequency_hz),4.)
            self.assertAlmostEqual(t.target(.75/t.frequency_hz),-4.)
    def test_actual_hardware_plan_parity_without_hardware_import(self):
        source=HERE.parents[1]/'deploy'/'experiments'/'drive_v2_characterization.py'
        tree=ast.parse(source.read_text())
        nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('Trial','make_plan')]
        namespace={'dataclass':dataclass,'math':math}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),namespace)
        hardware=namespace['make_plan'](SimpleNamespace(amplitude=4.,frequencies=[.5,1.,2.,5.,10.],sine_duration=10.))
        self.assertEqual([asdict(t) for t in make_plan()],[asdict(t) for t in hardware])
    def test_invalid_sine(self):
        for kw in ({'amplitude':math.nan},{'amplitude':62},{'frequencies':[0]},{'sine_duration':-1}):
            with self.assertRaises(ValueError):make_plan(**kw)
if __name__=='__main__':unittest.main()
