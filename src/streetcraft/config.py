"""Collision masks shared by the physics and replay scenes."""

# Collision bitmasks so tires roll only on road asphalt while chassis/bodies
# collide physically across actors, curbs, and parked cars.
BIT_ROAD = 1
BIT_TIRE = 2
BIT_EGO = 4
BIT_TRAFFIC = 8
BIT_CYCLIST = 16
BIT_PEDESTRIAN = 32
BIT_STATIC = 64
