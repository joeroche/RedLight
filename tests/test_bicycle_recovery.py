import unittest,numpy as np
from streetcraft.bicycle_recovery import BicycleRecoveryEnv
from streetcraft.exp_graph import physics_hash
class BicycleTests(unittest.TestCase):
    def test_reset_presence_contacts_and_rig_contract(self):
        e=BicycleRecoveryEnv()
        try:
            obs,_=e.reset(seed=6000,options={'difficulty':.85});self.assertEqual(obs.shape,(776,));self.assertEqual({n for n,v in e.actors.present.items()if v},{'tailgater','cyc_0'});self.assertGreater(e.model.geom_contype[e.hull_id],0);self.assertFalse(e.actors.dead);self.assertEqual(e.conflict_actor,'cyc_0');self.assertAlmostEqual(e.actors._free['cyc_0'].mass,88.)
            for name in ['driver_pov','dad_pov','birdseye','chase']:self.assertGreaterEqual(e.model.camera(name).id,0)
            hulls={e.hull_id,e.actors._hulls['tailgater'],e.actors._hulls['cyc_0']}
            self.assertFalse(any(contact.dist<=0 and hulls.intersection([int(contact.geom1),int(contact.geom2)])for contact in e.data.contact))
            before=e.data.xpos[e.model.body('cyc_0').id].copy()
            for i in range(3):e.step(np.array([0.,.1],np.float32))
            self.assertGreater(e.data.xpos[e.model.body('cyc_0').id,0],before[0]);self.assertFalse(e.actors.dead)
            self.assertEqual(physics_hash(),'5b189ba45ed1dc8abfbc0018287ce8eaac704c8289a7e2687b8c89c1b607a22b')
        finally:e.close()
