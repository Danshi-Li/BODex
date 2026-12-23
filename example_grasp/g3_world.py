"""Separate native cuRobo collision queries for the table and grasp target."""

from dataclasses import replace

import torch

from g3_fingers import CONTACT_ZONE


def split_world(world):
    from curobo.geom.types import WorldConfig

    tables, objects = [], []
    for mesh in world.mesh:
        # g3_batch prefixes names with the environment number.
        (tables if "g3_table_" in mesh.name else objects).append(mesh)
    if len(objects) != 1 or not (tables or world.cuboid):
        raise ValueError("Expected a G3 table and one grasp target")
    return WorldConfig(mesh=tables, cuboid=world.cuboid), WorldConfig(mesh=objects)


class JointWorld:
    """Keep the primary checker table-only, including at the reverse start."""

    def __init__(self, mg, clearance, batch_size):
        from curobo.geom.sdf.world import WorldCollisionConfig
        from curobo.geom.sdf.world_mesh import WorldMeshCollision
        from curobo.rollout.cost.primitive_collision_cost import PrimitiveCollisionCost

        self.object_checker = WorldMeshCollision(WorldCollisionConfig(
            tensor_args=mg.tensor_args, cache={"mesh": 1}, n_envs=batch_size,
        ))
        cfg = mg.kinematics.kinematics_config
        hand = torch.zeros_like(cfg.link_sphere_idx_map, dtype=torch.bool).flatten()
        for name, idx in cfg.link_name_to_idx_map.items():
            if name.startswith(("right_hand_", "right_thumb_", "right_index_",
                                "right_middle_", "right_ring_", "right_pinky_")):
                hand |= cfg.link_sphere_idx_map.flatten() == idx
        if not hand.any():
            raise ValueError("No G3 hand collision spheres")
        self.hand = hand.view(1, 1, -1)
        self.clearance = clearance
        # Mutate this scalar in place so captured CUDA graphs see each leg.
        self.grasp = torch.zeros((), dtype=torch.bool, device=hand.device)
        for solver in (mg.js_trajopt_solver, mg.finetune_js_trajopt_solver):
            for rollout in solver.get_all_rollout_instances():
                rollout.scene_collision = self
                for kind in ("cost", "constraint"):
                    config = getattr(rollout, kind + "_cfg").primitive_collision_cfg
                    if config is not None:
                        obj = PrimitiveCollisionCost(replace(
                            config, world_coll_checker=self.object_checker,
                        ))
                        setattr(rollout, "object_" + kind, obj)

    def update(self, models):
        self.object_checker.clear_cache()
        if len(models) == 1:
            self.object_checker.load_collision_model(models[0], fix_cache_reference=True)
        else:
            self.object_checker.load_batch_collision_model(models)

    def __call__(self, rollout, state, env, progress, kind):
        spheres = state.robot_spheres
        radius = spheres[..., 3]
        # Inflate only enabled spheres for the table. Self and object distances
        # always use the original radii.
        padded = torch.where(radius > 0, radius + self.clearance, radius)
        table_query = torch.cat((spheres[..., :3], padded.unsqueeze(-1)), -1)
        # Both legs run in reverse. Only the connected prefix of the grasp
        # leg can touch the target. Keep wrist, camera and arm spheres active.
        palm = state.ee_pos_seq
        outside = (palm - palm[:, :1]).square().sum(-1) > CONTACT_ZONE**2
        near = outside.int().cumsum(1) == 0
        skip = self.grasp & self.hand & near.unsqueeze(-1)
        obj_radius = torch.where(skip, -1.0, radius)
        obj_query = torch.cat((spheres[..., :3], obj_radius.unsqueeze(-1)), -1)
        table = getattr(rollout, "primitive_collision_" + kind)
        obj = getattr(rollout, "object_" + kind)
        obj.speed_dt = table.speed_dt
        return table.forward(table_query, env, progress) + obj.forward(obj_query, env, progress)
