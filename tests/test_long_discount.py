import math,unittest
from streetcraft.sweep import BASE,inference
class DiscountTests(unittest.TestCase):
 def test_discount_objectives_cannot_share_a_guarded_prior(self):
  cfg=BASE|dict(gamma=math.exp(-.05/60.))
  self.assertNotEqual(inference(BASE),inference(cfg))
  self.assertEqual(inference(BASE),inference(BASE|dict(gamma=BASE['gamma'])))
if __name__=='__main__':unittest.main()
