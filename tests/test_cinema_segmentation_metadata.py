"""Replay scene-slot reuse must remain safe for actual segmentation rendering."""
import unittest
import mujoco as mj
import numpy as np
from streetcraft.cinema_v2p1 import extra


class DecorationSegmentationTests(unittest.TestCase):
    def test_reused_decoration_cannot_index_native_segmentation_table(self):
        model=mj.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>')
        data=mj.MjData(model)
        mj.mj_forward(model,data)
        with mj.Renderer(model,height=64,width=64) as renderer:
            renderer.update_scene(data)
            slot=renderer.scene.geoms[renderer.scene.ngeom]
            # A stale slot reproduces the observed native segmentation table failure.
            slot.segid=827901317
            slot.objid=827901317
            slot.objtype=mj.mjtObj.mjOBJ_GEOM
            decoration=extra(renderer.scene,mj.mjtGeom.mjGEOM_SPHERE,
                             (.1,0,0),(.3,0,0),(1,0,0,1))
            rgb_fixed=renderer.render().copy()
            decoration.segid=827901317
            decoration.objid=827901317
            decoration.objtype=mj.mjtObj.mjOBJ_GEOM
            rgb_stale=renderer.render().copy()
            np.testing.assert_array_equal(rgb_fixed,rgb_stale)
            renderer.scene.ngeom-=1
            decoration=extra(renderer.scene,mj.mjtGeom.mjGEOM_SPHERE,
                             (.1,0,0),(.3,0,0),(1,0,0,1))
            renderer.enable_segmentation_rendering()
            image=renderer.render()
            self.assertEqual(image.shape,(64,64,2))
            self.assertTrue(np.isfinite(image).all())
            self.assertTrue(np.any(image[:,:,0]==0))
            self.assertEqual(decoration.objtype,mj.mjtObj.mjOBJ_UNKNOWN)


if __name__=='__main__':
    unittest.main()
