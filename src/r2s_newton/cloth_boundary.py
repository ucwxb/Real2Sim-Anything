"""Record only the contact geometry and physics clock used by a cloth prefix."""
import numpy as np

from .contract import write_json


_CORNERS = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                     [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]], dtype=float)
_FACES = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
          [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]


class ClothBoundary:
    def __init__(self):
        self.assets = {}
        self.rows = []

    def box(self, name, body, pose, half_size, role):
        self.mesh(name, body, pose, _CORNERS * half_size, _FACES, role)

    def mesh(self, name, body, pose, vertices, faces, role):
        self.assets.setdefault(name, []).append({
            "body": int(body), "pose_xyzw": np.asarray(pose, dtype=float).tolist(), "role": role,
            "vertices": np.asarray(vertices, dtype=float).tolist(),
            "faces": np.asarray(faces, dtype=int).reshape(-1, 3).tolist(),
        })

    def sample(self, body_q):
        if not self.rows:
            self.bodies = sorted({mesh['body'] for meshes in self.assets.values()
                                  for mesh in meshes if mesh['body'] >= 0})
        self.rows.append(np.asarray(body_q[self.bodies], dtype=np.float32).copy())

    def save(self, folder, spec, expected_steps, compiled_key):
        if len(self.rows) != expected_steps + 1:
            raise ValueError("Cloth boundary did not capture every physics step from reset")
        rows = np.asarray(self.rows)
        if not np.isfinite(rows).all():
            raise ValueError("Cloth collision boundary has a non-finite pose")
        np.savez_compressed(folder / "cloth-contact-boundary.npz", body_poses_xyzw=rows)
        write_json(folder / "cloth-contact-boundary.json", {
            "schema": 1, "compiled_key": compiled_key, "bodies": self.bodies, "assets": self.assets,
            "physics_hz": spec["physics_hz"], "render_fps": spec["render_fps"],
            "settle_steps": spec["settle_steps"], "steps_from_reset": expected_steps,
        })
