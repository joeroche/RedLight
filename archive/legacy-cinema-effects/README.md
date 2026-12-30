# Archived legacy cinema effects

`cinema_scene_legacy.py` is a frozen snapshot of `src/streetcraft/cinema_scene.py` before the cartoonish post-contact and tire effects were removed from the default renderer.

Removed from live rendering:

- **Black wreck swaps** (replacing intact vehicle and cyclist meshes with charred wreck meshes after high-harm or high-speed contact)
- **Debris chunks, masonry rubble, and wall cracks** spawned on impact
- **Persistent 6-second black skid streaks** drawn under all four wheels
- **Rear-tire smoke puffs** and **hood smoke plumes** after collision

Kept in the live renderer:

- Vehicle headlights, brake/taillamps, van hazards, and construction beacons
- Forma/low-poly meshes, vehicle paint preserved through contact, lighting moods, and cameras
- 70 m occlusion rays, shadow polygons, and critic Q(s,a) fan overlays
- Underlying MuJoCo simulation physics, contact accounting, and reward scoring (unchanged)

Do not import this file into live training, evaluation, or replay pipelines. It is retained strictly as design history.
