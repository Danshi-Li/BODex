"""Share immutable, unscaled collision assets across headless workers."""
import fcntl
import hashlib
import json
import os
import pickle
import tempfile
from functools import lru_cache
from pathlib import Path


def install(directory):
    """Called only in the mixed planner's headless worker processes."""
    from curobo.util import world_cfg_generator as world
    from dexonomy.sim import mujoco_env as env

    # Config and asset files are treated as immutable during a run. Only trust
    # entries produced in a private cache owned by the user running the planner.
    directory.mkdir(mode=0o700, exist_ok=True, parents=True)
    if directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o022:
        raise ValueError(f"Use a private table cache directory: {directory}")
    original_mesh = world._read_g3_mesh_table_asset.__wrapped__
    original_scan = world._read_g3_table_asset.__wrapped__

    @lru_cache(maxsize=64)
    def read(asset_dir):
        root = Path(world._table_mesh_root(asset_dir))
        sim = Path(asset_dir) / "simready_asset"
        collision = sim / "collision_parameters.json"
        scan = collision.is_file()
        if scan:
            table = Path(asset_dir).name
            files = [collision, sim / "assets" / f"Table_{table}" / "normalization.json"]
            files.extend(sim / "model" / "decomposition" / (p.split("/")[-1] + ".stl")
                         for p in json.loads(collision.read_text())["disabled_source_colliders"]
                         if f"/Table_{table}/" in p)
        else:
            files = [root / "config.json"]
            model = json.loads(files[0].read_text()).get("model", {})
            for key in ("convex_decomposition_path", "convex_hull_path", "obj_path"):
                if model.get(key) and (root / model[key]).is_file():
                    files.append(root / model[key])
                    break
        key = (2, world.G3_TABLE_MAX_PIECES, [(str(p.resolve()), p.stat().st_mtime_ns)
                                              for p in files + [Path(world.__file__)]])
        path = directory / hashlib.sha256(repr(key).encode()).hexdigest()
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                with path.open("rb") as fp:
                    return pickle.load(fp)
            data = original_scan(asset_dir) if scan else original_mesh(asset_dir, include_uncapped=True)
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as fp:
                pickle.dump(data, fp, protocol=5)
            os.replace(fp.name, path)
            return data

    def collision_only(asset_dir):
        data = read(asset_dir)
        return data.get("uncapped", data["pieces"]), {}, {}

    world._read_g3_mesh_table_asset = world._read_g3_table_asset = read
    env._load_table_asset = collision_only
