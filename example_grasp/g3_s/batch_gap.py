"""Separate mesh query on hand spheres. Persistent buffers are shared with captured graphs."""

import torch
from curobo.geom.sdf.world import CollisionQueryBuffer, WorldCollisionConfig
from curobo.geom.sdf.world_mesh import WorldMeshCollision
from curobo.geom.types import WorldConfig
from .grid import GAP
from .batch_margin import margins, penalty


class MeshGap:
    def __init__(self, mg, args, size):
        self.args = args
        self.world = WorldMeshCollision(
            WorldCollisionConfig(tensor_args=args, n_envs=size, cache={"mesh": 1}, max_distance=0.08)
        )
        kin = mg.kinematics.kinematics_config
        self.links = [
            k
            for k in kin.link_name_to_idx_map
            if k.startswith(
                (
                    "right_hand",
                    "right_thumb",
                    "right_index",
                    "right_middle",
                    "right_ring",
                    "right_pinky",
                )
            )
        ]
        self.ids = (
            torch.cat([kin.get_sphere_index_from_link_name(k) for k in self.links])
            .long()
            .unique()
        )
        assert len(self.ids) > 10, self.links
        self.queries = {}
        self.weight = args.to_device([240000.0])
        self.activation = args.to_device([GAP])
        self.contact = torch.full(
            (len(self.ids),), GAP, device=args.device, dtype=torch.float32
        )
        self.end = args.to_device([[0.0, 0.0, 0.0]] * size)
        self.delayed = args.to_device([0.0])
        self.fade = args.to_device([1.0])
        self.unit = args.to_device([1.0])
        self.smooth = args.to_device([0.0])

    def terms(self, state, mid, alignment, env):
        xyz = state.ee_pos_seq
        spheres = state.robot_spheres.index_select(2, self.ids).contiguous()
        key = (spheres.shape[0], spheres.requires_grad)
        if key not in self.queries:
            q = CollisionQueryBuffer()
            q.update_buffer_shape(spheres.shape, self.args, self.world.collision_types)
            esdf = CollisionQueryBuffer()
            esdf.update_buffer_shape(
                spheres.shape, self.args, self.world.collision_types
            )
            self.queries[key] = q, esdf
        d = self.world.get_sphere_distance(
            spheres,
            self.queries[key][0],
            self.weight,
            self.activation,
            env_query_idx=env, contact_distance=self.contact,
            return_loss=True,
        )
        # Keep the original pre-arrival term and its exact gradients. A separate
        # buffer avoids aliasing its saved backward state in the CUDA graph.
        signed = self.world.get_sphere_distance(
            spheres,
            self.queries[key][1],
            self.unit,
            self.activation,
            env_query_idx=env, contact_distance=self.contact,
            return_loss=True,
            compute_esdf=True,
        ).reshape(spheres.shape[:-1])
        before, margin = margins(xyz, alignment, mid, self.end[env.long(), None, :], self.delayed)
        post = self.weight * penalty(signed, spheres[..., 3].detach(), margin)
        active = (~before) & (margin > 0)
        extra = self.fade * active.float() * post.sum(-1)
        # Compute at the optimizer's native, constant-dt knots. No changing returned waypoints.
        r = state.state_seq.position[:, :, :7]
        jerk = r[:, 3:] - 3 * r[:, 2:-1] + 3 * r[:, 1:-2] - r[:, :-3]
        j = torch.nn.functional.pad(jerk.square().sum(-1), (2, 1))
        return (
            before.float() * d.reshape(spheres.shape[:-1]).sum(-1)
            + extra
            + self.smooth * 2.5e6 * j
        )
