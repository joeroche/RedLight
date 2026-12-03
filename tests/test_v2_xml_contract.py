"""Step 1b activation gate: an available v2 builder must satisfy every check.

No fallback to legacy XML, and no skip for import/compile/contract failures.
"""
import itertools
import unittest
import warnings
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from streetcraft import scene_builder, v2_contract as c

build_v2_scene_xml = getattr(scene_builder, "build_v2_scene_xml", None)


@unittest.skipIf(build_v2_scene_xml is None, "Step 1b: build_v2_scene_xml is not available yet")
class V2XMLContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        messages = []
        previous = mujoco.get_mju_user_warning()
        try:
            mujoco.set_mju_user_warning(messages.append)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                cls.xml = build_v2_scene_xml()
                cls.model = mujoco.MjModel.from_xml_string(cls.xml)
                cls.data = mujoco.MjData(cls.model)
                mujoco.mj_forward(cls.model, cls.data)
            messages.extend(str(w.message) for w in caught)
        finally:
            mujoco.set_mju_user_warning(previous)
        if messages:
            raise AssertionError("MuJoCo warnings: " + "\n".join(messages))

    def test_compiles_without_warnings(self):
        self.assertGreater(self.model.nbody, 1)
        self.assertAlmostEqual(self.model.opt.timestep, c.PHYSICS_DT)

    def test_required_names(self):
        for kind, names in ((mujoco.mjtObj.mjOBJ_BODY, c.REQUIRED_BODY_NAMES),
                            (mujoco.mjtObj.mjOBJ_GEOM, c.REQUIRED_GEOM_NAMES),
                            (mujoco.mjtObj.mjOBJ_JOINT, c.REQUIRED_JOINT_NAMES),
                            (mujoco.mjtObj.mjOBJ_CAMERA, c.REQUIRED_CAMERA_NAMES)):
            for name in names:
                with self.subTest(kind=kind, name=name):
                    self.assertGreaterEqual(mujoco.mj_name2id(self.model, kind, name), 0)

    def test_ego_mass_and_massless_rims(self):
        self.assertAlmostEqual(float(self.model.body_subtreemass[self.model.body(c.EGO_BODY).id]),
                               c.EGO_TARGET_MASS_KG, delta=c.EGO_MASS_TOLERANCE_KG)
        # MjModel has no per-geom mass. Require an explicit zero in MJCF so
        # inherited density cannot silently give visual rims extra inertia.
        geoms = {g.get("name"): g for g in ET.fromstring(self.xml).iter("geom") if g.get("name")}
        rims = set(c.EGO_RIM_GEOMS) | {name for name in geoms if name.split("_")[-1].startswith("rim")}
        for name in sorted(rims):
            with self.subTest(rim=name):
                self.assertIn(name, geoms)
                self.assertEqual(float(geoms[name].get("mass", "nan")), 0.0, "rim must declare mass=0")
                geom = self.model.geom(name)
                self.assertEqual(int(geom.contype.item()), 0)
                self.assertEqual(int(geom.conaffinity.item()), 0)

    def aabb(self, name):
        geom = self.model.geom(name)
        self.assertEqual(int(geom.type.item()), int(mujoco.mjtGeom.mjGEOM_BOX), f"{name} must be a box for exact AABB checks")
        rotation = self.data.geom_xmat[geom.id].reshape(3, 3)
        half = np.abs(rotation) @ geom.size
        center = self.data.geom_xpos[geom.id]
        return center - half, center + half

    def test_buildings_are_solid_and_do_not_overlap(self):
        names = [self.model.geom(i).name for i in range(self.model.ngeom)
                 if (self.model.geom(i).name or "").startswith("building_")]
        self.assertTrue(set(c.BUILDING_GEOMS).issubset(names))
        bounds = {}
        for name in names:
            geom = self.model.geom(name)
            self.assertNotEqual(int(geom.contype.item()), 0, name)
            self.assertNotEqual(int(geom.conaffinity.item()), 0, name)
            bounds[name] = self.aabb(name)
        for a, b in itertools.combinations(names, 2):
            alo, ahi = bounds[a]
            blo, bhi = bounds[b]
            overlap = np.minimum(ahi, bhi) - np.maximum(alo, blo)
            # HARD LIMIT: 1e-8 m tolerates floating transforms only; drop when: precision changes.
            self.assertFalse(np.all(overlap > 1e-8), f"building AABB overlap: {a}, {b}: {overlap}")

    def test_zero_sidewalk_to_grass_gap(self):
        for (sidewalk, grass), seam in zip(c.SIDEWALK_GRASS_PAIRS, c.SIDEWALK_GRASS_SEAMS):
            slo, shi = self.aabb(sidewalk)
            glo, ghi = self.aabb(grass)
            with self.subTest(sidewalk=sidewalk, grass=grass):
                edge_s, edge_g = (slo[1], ghi[1]) if seam < 0 else (shi[1], glo[1])
                self.assertAlmostEqual(edge_s, seam, delta=1e-8)
                self.assertAlmostEqual(edge_g, seam, delta=1e-8)
                self.assertLessEqual(slo[0], glo[0] + 1e-8)
                self.assertGreaterEqual(shi[0], ghi[0] - 1e-8)


if __name__ == "__main__":
    unittest.main()
