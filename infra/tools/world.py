import math
from pathlib import Path


def resolve_map_name(client, requested):
    names = [Path(name).name for name in client.get_available_maps()]
    for candidate in (requested, f"{requested}_Opt", requested.removesuffix("_Opt")):
        if candidate in names:
            return candidate
    raise ValueError(f"CARLA map {requested!r} not found; available={sorted(names)}")


def ground_z(world, carla, x, y):
    labels = {"Sidewalks", "Roads", "Ground", "Terrain", "RoadLines"}
    hits = world.cast_ray(
        carla.Location(x=float(x), y=float(y), z=100.0),
        carla.Location(x=float(x), y=float(y), z=-30.0),
    )
    for hit in hits:
        if str(hit.label).split(".")[-1] in labels:
            return float(hit.location.z)
    projection = world.ground_projection(carla.Location(x=float(x), y=float(y), z=30.0), 120.0)
    if projection is None:
        raise RuntimeError(f"no ground at ({x:.2f}, {y:.2f})")
    return float(projection.location.z)


def spawn_walker(world, carla, blueprint_ids, pose, offsets):
    library = world.get_blueprint_library()
    z0 = ground_z(world, carla, pose[0], pose[1])
    errors = []
    for blueprint_id in blueprint_ids:
        matches = library.filter(blueprint_id)
        if not matches:
            errors.append(f"{blueprint_id}: unavailable")
            continue
        blueprint = matches[0]
        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "true")
        for offset in offsets:
            transform = carla.Transform(
                carla.Location(x=float(pose[0]), y=float(pose[1]), z=z0 + float(offset)),
                carla.Rotation(yaw=math.degrees(float(pose[2]))),
            )
            actor = world.try_spawn_actor(blueprint, transform)
            if actor is not None:
                actor.set_simulate_physics(True)
                return actor, blueprint.id, z0, float(offset)
        errors.append(f"{blueprint_id}: spawn rejected at all offsets")
    raise RuntimeError("unable to spawn walker: " + "; ".join(errors))
