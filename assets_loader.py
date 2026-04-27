"""Load real assets from the assets/ folder and build MuJoCo models."""
import os
import re
import xml.etree.ElementTree as ET
from typing import Tuple, Optional
import numpy as np
import trimesh
import mujoco

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def load_asset_info(class_name: str) -> dict:
    """Load asset info from URDF and mesh."""
    props = parse_urdf(class_name)
    mesh_file = props("mesh_file")
    scale = props("scale")



def discover_asset_classes() -> list:
    """Return list of asset class names (subdirectory names in assets/)."""
    classes = []
    for name in sorted(os.listdir(ASSETS_DIR)):
        path = os.path.join(ASSETS_DIR, name)
        if os.path.isdir(path):
            urdf = os.path.join(path, f"{name}.urdf")
            if os.path.exists(urdf):
                classes.append(name)
    return classes


def parse_urdf(class_name: str):
    """Parse the URDF for an asset class and return a dict of properties."""
    obj_dir = os.path.join(ASSETS_DIR, class_name)
    urdf_path = os.path.join(obj_dir, f"{class_name}.urdf")
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    link = root.find("link")
    if link is None:
        raise ValueError(f"No <link> found in {urdf_path}")

    # Inertial
    inertial = link.find("inertial")
    mass = 1.0
    inertia = np.eye(3) * 0.1
    if inertial is not None:
        mass_elem = inertial.find("mass")
        if mass_elem is not None:
            mass = float(mass_elem.get("value", "1.0"))
        inertia_elem = inertial.find("inertia")
        if inertia_elem is not None:
            inertia = np.array([
                [float(inertia_elem.get("ixx", "0.1")),
                 float(inertia_elem.get("ixy", "0")),
                 float(inertia_elem.get("ixz", "0"))],
                [float(inertia_elem.get("ixy", "0")),
                 float(inertia_elem.get("iyy", "0.1")),
                 float(inertia_elem.get("iyz", "0"))],
                [float(inertia_elem.get("ixz", "0")),
                 float(inertia_elem.get("iyz", "0")),
                 float(inertia_elem.get("izz", "0.1"))],
            ])

    # Contact / friction
    contact = link.find("contact")
    lateral_friction = 1.5
    if contact is not None:
        lat = contact.find("lateral_friction")
        if lat is not None:
            lateral_friction = float(lat.get("value", "1.5"))

    # Visual and collision meshes
    mesh_file = None
    scale = "1 1 1"
    for geom in link.findall("collision"):
        mesh = geom.find("geometry/mesh")
        if mesh is not None:
            mesh_file = mesh.get("filename")
            scale = mesh.get("scale", "1 1 1")
            break
    if mesh_file is None:
        for geom in link.findall("visual"):
            mesh = geom.find("geometry/mesh")
            if mesh is not None:
                mesh_file = mesh.get("filename")
                scale = mesh.get("scale", "1 1 1")
                break

    # Fix path: URDFs reference assets/objects/... but we have assets/...
    if mesh_file:
        mesh_file = mesh_file.replace("assets/objects/", "assets/")
        # Make absolute
        if not os.path.isabs(mesh_file):
            mesh_file = os.path.join(os.path.dirname(ASSETS_DIR), mesh_file)
        # If still doesn't exist, try relative to ASSETS_DIR
        if not os.path.exists(mesh_file):
            alt = os.path.join(ASSETS_DIR, os.path.basename(os.path.dirname(mesh_file)), "meshes", os.path.basename(mesh_file))
            if os.path.exists(alt):
                mesh_file = alt

    return {
        "class_name": class_name,
        "mass": mass,
        "inertia": inertia,
        "lateral_friction": lateral_friction,
        "mesh_file": mesh_file,
        "scale": scale,
    }


def get_mesh_bbox(mesh_file: str, scale: str = "1 1 1") -> np.ndarray:
    """Return axis-aligned bounding box extents [x, y, z] of the mesh."""
    if mesh_file is None or not os.path.exists(mesh_file):
        return np.array([0.1, 0.1, 0.1])
    mesh = trimesh.load(mesh_file, force="mesh")
    s = np.fromstring(scale, sep=" ")
    extents = mesh.extents * s
    return extents


def build_mjcf(class_name: str,
               true_mass: Optional[float] = None,
               true_mu: Optional[float] = None,
               push_height_ratio: float = 0.7) -> Tuple[mujoco.MjModel, dict]:
    """
    Build a MuJoCo model using the real asset mesh.

    Parameters
    ----------
    class_name : str
        Asset class name (e.g. "061_foam_brick").
    true_mass : float, optional
        If provided, override the URDF mass and scale inertia accordingly.
    true_mu : float, optional
        If provided, override the URDF lateral friction.
    push_height_ratio : float
        Fraction of mesh height at which to push.

    Returns
    -------
    model : mujoco.MjModel
    info : dict
        Contains geometry and physics metadata for the controller/EKF.
    """
    props = parse_urdf(class_name)
    base_mass = props["mass"]
    base_inertia = props["inertia"]
    base_mu = props["lateral_friction"]
    mesh_file = props["mesh_file"]
    scale = props["scale"]

    mass = base_mass if true_mass is None else true_mass
    mu = base_mu if true_mu is None else true_mu

    # Scale inertia linearly with mass change
    if true_mass is not None and base_mass > 0:
        inertia = base_inertia * (mass / base_mass)
    else:
        inertia = base_inertia

    # Ensure positive definite inertia
    inertia = np.clip(inertia, 1e-6, None)

    # Get mesh bbox for controller geometry
    extents = get_mesh_bbox(mesh_file, scale)
    width = extents[0]  # x-dimension (push along x, pivot about y)
    depth = extents[1]
    height = extents[2]

    mesh_dir = os.path.dirname(mesh_file) if mesh_file else ""
    mesh_basename = os.path.basename(mesh_file) if mesh_file else ""

    # Build MJCF
    # We place the object on a table, with its bottom at z=0.
    # The URDF mesh origin is typically at its own coordinate frame.
    # We'll center the mesh and place the body so the bottom touches the table.
    mesh_z_offset = -extents[2] / 2.0  # shift so bbox bottom is at body origin

    xml = f"""
    <mujoco model="push_{class_name}">
      <compiler angle="radian" meshdir="{mesh_dir}" autolimits="true"/>
      <option timestep="0.002" integrator="Euler" gravity="0 0 -9.81">
        <flag warmstart="enable"/>
      </option>
      <statistic center="0 0 0.1" extent="0.5"/>

      <asset>
        <texture type="2d" name="table_tex" builtin="checker" rgb1="0.9 0.9 0.9"
                 rgb2="0.7 0.7 0.7" width="512" height="512"/>
        <material name="table_mat" texture="table_tex" texrepeat="5 5" reflectance="0.1"/>
        <mesh name="object_mesh" file="{mesh_basename}" scale="{scale}"/>
      </asset>

      <worldbody>
        <light pos="0 0 1.5" dir="0 0 -1" diffuse="0.5 0.5 0.5"/>
        <camera name="top" pos="0 -0.8 0.6" xyaxes="1 0 0 0 0.6 0.8"/>

        <!-- Table -->
        <body name="table" pos="0 0 -0.02">
          <geom name="table_geom" type="box" size="1.0 1.0 0.02"
                material="table_mat" friction="1.0 0.005 0.0001"
                contype="1" conaffinity="1"/>
        </body>

        <!-- Object -->
        <body name="box" pos="0 0 {height/2.0 + 0.001}">
          <freejoint name="box_joint"/>
          <inertial pos="0 0 0" mass="{mass}"
                    diaginertia="{inertia[0,0]} {inertia[1,1]} {inertia[2,2]}"/>
          <geom name="box_visual" type="mesh" mesh="object_mesh"
                pos="0 0 {mesh_z_offset}" rgba="1 1 1 1"/>
          <geom name="box_collision" type="mesh" mesh="object_mesh"
                pos="0 0 {mesh_z_offset}" friction="{mu} 0.005 0.0001"
                contype="1" conaffinity="1" solref="0.01 1"/>
        </body>
      </worldbody>
    </mujoco>
    """

    model = mujoco.MjModel.from_xml_string(xml)

    info = {
        "class_name": class_name,
        "mass": mass,
        "mu": mu,
        "width": width,
        "depth": depth,
        "height": height,
        "push_height": push_height_ratio * height,
        "mesh_file": mesh_file,
        "extents": extents,
    }
    return model, info
