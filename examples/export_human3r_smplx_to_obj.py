from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import os

import numpy as np
import torch
import trimesh

from smplx import create


def main():
    parser = argparse.ArgumentParser(
        description="Export one Human3R SMPL-X entry from an .npz file to OBJ"
    )
    parser.add_argument(
        "npz_path",
        type=str,
        help="Path to a Human3R SMPL-X .npz file",
    )
    parser.add_argument(
        "--model-folder",
        type=str,
        required=True,
        help="Path to the folder containing SMPL-X model files",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output OBJ path",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Which entry in the .npz arrays to export",
    )
    parser.add_argument(
        "--gender",
        type=str,
        default="neutral",
        choices=["neutral", "male", "female"],
        help="SMPL-X model gender to load",
    )

    args = parser.parse_args()

    data = np.load(args.npz_path, allow_pickle=True)

    required_keys = ["shape", "rotvec", "transl"]
    missing = [key for key in required_keys if key not in data.files]
    if missing:
        raise KeyError("Missing required keys: {}".format(", ".join(missing)))

    idx = args.index

    betas = data["shape"][idx]
    rotvec = data["rotvec"][idx]
    transl = data["transl"][idx]
    expression = data["expression"][idx] if "expression" in data.files else None

    if rotvec.shape[0] != 53:
        raise ValueError(
            "Expected rotvec shape [53, 3] for Human3R SMPL-X, got {}".format(
                rotvec.shape
            )
        )

    global_orient = rotvec[0:1].reshape(1, 3)
    body_pose = rotvec[1:22].reshape(1, 63)
    left_hand_pose = rotvec[22:37].reshape(1, 45)
    right_hand_pose = rotvec[37:52].reshape(1, 45)
    jaw_pose = rotvec[52:53].reshape(1, 3)
    leye_pose = np.zeros((1, 3), dtype=np.float32)
    reye_pose = np.zeros((1, 3), dtype=np.float32)

    model = create(
        args.model_folder,
        model_type="smplx",
        gender=args.gender,
        use_pca=False,
        num_betas=int(betas.shape[0]),
        num_expression_coeffs=int(expression.shape[0]) if expression is not None else 10,
    )

    model_output = model(
        betas=torch.tensor(betas, dtype=torch.float32).unsqueeze(0),
        global_orient=torch.tensor(global_orient, dtype=torch.float32),
        body_pose=torch.tensor(body_pose, dtype=torch.float32),
        left_hand_pose=torch.tensor(left_hand_pose, dtype=torch.float32),
        right_hand_pose=torch.tensor(right_hand_pose, dtype=torch.float32),
        jaw_pose=torch.tensor(jaw_pose, dtype=torch.float32),
        leye_pose=torch.tensor(leye_pose, dtype=torch.float32),
        reye_pose=torch.tensor(reye_pose, dtype=torch.float32),
        expression=(
            torch.tensor(expression, dtype=torch.float32).unsqueeze(0)
            if expression is not None
            else None
        ),
        transl=torch.tensor(transl, dtype=torch.float32).unsqueeze(0),
        return_verts=True,
    )

    vertices = model_output.vertices[0].detach().cpu().numpy()
    mesh = trimesh.Trimesh(vertices=vertices, faces=model.faces, process=False)

    output_dir = os.path.dirname(os.path.abspath(args.output))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    mesh.export(args.output)
    print("Wrote OBJ to {}".format(args.output))


if __name__ == "__main__":
    main()
