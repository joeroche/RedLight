import importlib.util,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from dagger_arena_targets import collect
from streetcraft.arena_controller import observable_arena_targets
from streetcraft.target_control import encode_targets
class ConstantActor:
 def __init__(self):self.calls=0
 def predict(self,obs,deterministic=True):self.calls+=1;return np.zeros(2,np.float32),None
class FailOnPrediction:
 def predict(self,*args,**kwargs):raise AssertionError('Journalrestore must not reroll the learner')
class ArenaDaggerTests(unittest.TestCase):
 def test_actual_learner_visits_keep_observable_labels_and_journal_identity(self):
  with tempfile.TemporaryDirectory()as tmp:
   p=Path(tmp)/'episode.npz';actor=ConstantActor();x,y,m=collect(actor,2002,2,p,'testactor')
   self.assertGreater(actor.calls,0);self.assertGreater(len(x),0);self.assertEqual(m['executed'],'learner raw normalized Gymrequests only; no expert intervention');self.assertFalse(m['goal']);self.assertEqual(x.shape[1],776)
   for obs,label in zip(x[::max(1,len(x)//5)],y[::max(1,len(x)//5)]):np.testing.assert_array_equal(label,encode_targets(*observable_arena_targets(obs)))
   xx,yy,mm=collect(FailOnPrediction(),2002,2,p,'testactor');np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(y,yy);self.assertEqual(m,mm)
   with self.assertRaises(AssertionError):collect(FailOnPrediction(),2002,2,p,'changedactor')
