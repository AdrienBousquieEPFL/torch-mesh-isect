# -*- coding: utf-8 -*-

# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is
# holder of all proprietary rights on this computer program.
# You can only use this computer program if you have closed
# a license agreement with MPG or you get the right to use the computer
# program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and
# liable to prosecution.
#
# Copyright©2019 Max-Planck-Gesellschaft zur Förderung
# der Wissenschaften e.V. (MPG). acting on behalf of its Max Planck Institute
# for Intelligent Systems and the Max Planck Institute for Biological
# Cybernetics. All rights reserved.
#
# Contact: ps-license@tuebingen.mpg.de

from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import sys
import os

import time

import argparse

try:
    input = raw_input
except NameError:
    pass

import torch
import torch.nn as nn
import torch.autograd as autograd

from copy import deepcopy

import numpy as np
import tqdm

if not hasattr(np, 'infty'):
    np.infty = np.inf

import trimesh
from mesh_intersection.bvh_search_tree import BVH


def export_collision_artifacts(input_mesh, recv_faces, intr_faces, collisions,
                               export_dir):
    os.makedirs(export_dir, exist_ok=True)

    recv_path = os.path.join(export_dir, 'receiver_faces.obj')
    intr_path = os.path.join(export_dir, 'intruder_faces.obj')
    full_path = os.path.join(export_dir, 'full_mesh.obj')
    colored_path = os.path.join(export_dir, 'collision_overlay.ply')
    collision_path = os.path.join(export_dir, 'collisions.npy')

    trimesh.Trimesh(input_mesh.vertices, recv_faces, process=False).export(
        recv_path)
    trimesh.Trimesh(input_mesh.vertices, intr_faces, process=False).export(
        intr_path)
    input_mesh.export(full_path)

    colored_mesh = input_mesh.copy()
    num_faces = len(colored_mesh.faces)
    face_colors = np.tile(
        np.array([[180, 180, 180, 255]], dtype=np.uint8), (num_faces, 1))
    if len(collisions) > 0:
        face_colors[collisions[:, 0]] = np.array([0, 230, 0, 255],
                                                 dtype=np.uint8)
        face_colors[collisions[:, 1]] = np.array([230, 0, 0, 255],
                                                 dtype=np.uint8)
    colored_mesh.visual.face_colors = face_colors
    colored_mesh.export(colored_path)

    np.save(collision_path, collisions)

    print('Saved collision artifacts to', export_dir)
    print('  Full mesh:', full_path)
    print('  Colored overlay:', colored_path)
    print('  Receiver faces:', recv_path)
    print('  Intruder faces:', intr_path)
    print('  Collision indices:', collision_path)


if __name__ == "__main__":

    device = torch.device('cuda')

    parser = argparse.ArgumentParser()
    parser.add_argument('mesh_fn', type=str,
                        help='A mesh file (.obj, .ply, e.t.c.) to be checked' +
                        ' for collisions')
    parser.add_argument('--max_collisions', default=8, type=int,
                        help='The maximum number of bounding box collisions')
    parser.add_argument('--export_dir', default='', type=str,
                        help='Optional output directory for headless exports')
    parser.add_argument('--show_viewer', default=True,
                        type=lambda arg: arg.lower() in ['true', '1'],
                        help='Whether to open the interactive viewer')

    args, _ = parser.parse_known_args()

    mesh_fn = args.mesh_fn
    max_collisions = args.max_collisions
    export_dir = args.export_dir
    show_viewer = args.show_viewer

    input_mesh = trimesh.load(mesh_fn)

    print('Number of triangles = ', input_mesh.faces.shape[0])

    vertices = torch.tensor(input_mesh.vertices,
                            dtype=torch.float32, device=device)
    faces = torch.tensor(input_mesh.faces.astype(np.int64),
                         dtype=torch.long,
                         device=device)

    batch_size = 1
    triangles = vertices[faces].unsqueeze(dim=0)

    m = BVH(max_collisions=max_collisions)

    torch.cuda.synchronize()
    start = time.time()
    outputs = m(triangles)
    torch.cuda.synchronize()
    print('Elapsed time', time.time() - start)

    outputs = outputs.detach().cpu().numpy().squeeze()

    collisions = outputs[outputs[:, 0] >= 0, :]
    print(collisions.shape)

    print('Number of collisions = ', collisions.shape[0])
    print('Percentage of collisions (%)',
          collisions.shape[0] / float(triangles.shape[1]) * 100)
    recv_faces = input_mesh.faces[collisions[:, 0]]
    intr_faces = input_mesh.faces[collisions[:, 1]]

    if export_dir:
        export_collision_artifacts(input_mesh, recv_faces, intr_faces,
                                   collisions, export_dir)

    if not show_viewer:
        sys.exit(0)

    import pyrender

    material = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.0,
        alphaMode='BLEND',
        baseColorFactor=[0.3, 0.3, 0.3, 0.99])
    recv_material = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.0,
        alphaMode='BLEND',
        baseColorFactor=[0.0, 0.9, 0.0, 1.0])
    intr_material = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.0,
        alphaMode='BLEND',
        baseColorFactor=[0.9, 0.0, 0.0, 1.0])

    main_mesh = pyrender.Mesh.from_trimesh(input_mesh, material=material)

    recv_mesh = pyrender.Mesh.from_trimesh(
        trimesh.Trimesh(input_mesh.vertices, recv_faces),
        material=recv_material)
    intr_mesh = pyrender.Mesh.from_trimesh(
        trimesh.Trimesh(input_mesh.vertices, intr_faces),
        material=intr_material)

    scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 1.0],
                           ambient_light=(0.3, 0.3, 0.3))
    scene.add(main_mesh)
    scene.add(recv_mesh)
    scene.add(intr_mesh)

    pyrender.Viewer(scene, use_raymond_lighting=True, cull_faces=False)
