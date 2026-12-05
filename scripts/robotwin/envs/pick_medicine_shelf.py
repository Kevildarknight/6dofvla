"""Pick a medicine bottle from a pharmacy shelf and put it in a tray (Panthera-HT, single arm).

Kept in 6dofvla and copied into RoboTwin/envs/ by collect.sh (a new file; no RoboTwin file
is edited). The layout follows scripts/robotwin/reachability.py for the Panthera base at
(0, -0.45, 0.75) facing +y:

- straight open shelf, 60 cm wide, front edge 0.37 m and bottle axes 0.45 m in front of the
  base axis, three levels with grasp heights 0.15 / 0.30 / 0.45 m above the base;
- five slots per level, 12 cm apart, numbered 1-5 from the robot's left (-x);
- a tray on the table at the robot's right, 0.52 m from the base axis, where a horizontal
  gripper can still reach the tray floor;
- a head camera behind and above the robot (HEAD_CAMERA) that sees the whole shelf and the
  tray; the embodiment's default head camera sees only the two lower levels.

RoboTwin's 080_pillbottle models are 15 cm tall and up to 11 cm wide, larger than both a
pharmacy bottle and the 8 cm Panthera gripper, so they are scaled by MEDICINE_SCALE (9 cm tall).
The expert grasps the bottle body from the front with the gripper horizontal, so it does not
use RoboTwin's annotated contact points.

The instruction names the slot ({B}, e.g. "middle shelf, slot 2"), because other bottles
(task config key medicine_distractors) can stand in the other slots.
"""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import transforms3d as t3d
import sapien

from ._base_task import Base_Task
from .utils import *

MEDICINE_SCALE = 0.6
BOTTLE_IDS = [1, 4, 5]  # models 2 and 3 are marked unstable and tip over on the boards
BASE = np.array([0.0, -0.45, 0.75])  # Panthera base in single-arm mode (embodiment config.yml)
TCP_OFFSET = 0.12  # RoboTwin targets sit 12 cm behind tool_link along the approach axis

SLOT_X = [-0.24, -0.12, 0.0, 0.12, 0.24]
LEVEL_GRASP_Z = [0.15, 0.30, 0.45]  # above the base, from the reachability study
LEVEL_NAMES = ["bottom", "middle", "top"]
BOTTLE_Y = BASE[1] + 0.45  # bottle axes 0.45 m in front of the base axis
SHELF_FRONT_Y = BASE[1] + 0.37
SHELF_BACK_Y = BASE[1] + 0.53
SHELF_HALF_WIDTH = 0.31
BOARD = 0.015  # board thickness
GRASP_FRACTION = 0.55  # grasp height as a fraction of the bottle height

TRAY_CENTER = np.array([0.52, BASE[1]])  # at the robot's right, 0.52 m from the base axis, clear of the shelf
TRAY_HALF = 0.075
TRANSIT = [0.2, -0.2, 1.0]  # tool_link waypoint between the shelf and the tray
APPROACH = 0.11  # pre-grasp distance in front of the bottle axis
RETRACT = 0.125  # pull-out distance; the bottle ends 0.325 m from the base axis, clear of the front edge
# Over-the-shoulder head camera: position and look-at point (world). Replaces the embodiment's
# head camera pose for this task only.
HEAD_CAMERA = ([0.2, -1.35, 1.65], [0.15, -0.2, 0.98])
TRAY_WALL = 0.035


def yaw_quat(direction):
    """Gripper pose quaternion (w, x, y, z) for a horizontal approach along `direction` (x, y)."""
    phi = np.arctan2(direction[1], direction[0])
    return [float(np.cos(phi / 2)), 0.0, 0.0, float(np.sin(phi / 2))]


class pick_medicine_shelf(Base_Task):

    def setup_demo(self, **kwags):
        self.single_arm_mode = kwags.get("arm_mode") == "single"
        self.n_distractors = int(kwags.get("medicine_distractors", 4))
        super()._init_task_env_(**kwags)
        self.place_head_camera()

    def place_head_camera(self):
        cams = self.cameras
        if cams.head_camera_id is None:
            return
        pos, look = (np.array(v, dtype=float) for v in HEAD_CAMERA)
        forward = (look - pos) / np.linalg.norm(look - pos)
        left = np.cross([0.0, 0.0, 1.0], forward)
        left /= np.linalg.norm(left)
        mat = np.eye(4)
        mat[:3, :3] = np.stack([forward, left, np.cross(forward, left)], axis=1)
        mat[:3, 3] = pos
        cams.static_camera_list[cams.head_camera_id].entity.set_pose(sapien.Pose(mat))

    # ---------------------------------------------------------------- scene
    def create_medicine(self, pose, model_id, name):
        """080_pillbottle scaled by MEDICINE_SCALE (create_actor always uses the model's own scale)."""
        modeldir = Path("assets/objects/080_pillbottle")
        with open(modeldir / f"model_data{model_id}.json") as f:
            model_data = json.load(f)
        model_data["scale"] = [s * MEDICINE_SCALE for s in model_data["scale"]]
        collision = get_glb_or_obj_file(modeldir / "collision", model_id)
        if collision == "" or not Path(collision).exists():
            collision = get_glb_or_obj_file(modeldir, model_id)
        visual = get_glb_or_obj_file(modeldir / "visual", model_id)
        if visual == "" or not Path(visual).exists():
            visual = get_glb_or_obj_file(modeldir, model_id)
        sub_scene, pose = preprocess(self, pose)
        builder = sub_scene.create_actor_builder()
        builder.set_physx_body_type("dynamic")
        # Grippy plastic: with the scene default (0.5) the light bottle slips out while the arm swings.
        material = self.scene.create_physical_material(1.0, 0.9, 0.0)
        builder.add_multiple_convex_collisions_from_file(filename=str(collision), scale=model_data["scale"],
                                                         material=material)
        builder.add_visual_from_file(filename=str(visual), scale=model_data["scale"])
        entity = builder.build(name=name)
        entity.set_name(name)
        entity.set_pose(pose)
        actor = Actor(entity, model_data)
        actor.set_mass(0.03)
        height = model_data["extents"][1] * model_data["scale"][1]
        return actor, height

    def board(self, center, half_size, color, name):
        return create_box(scene=self, pose=sapien.Pose(center), half_size=half_size,
                          color=color, is_static=True, name=name)

    def load_shelf(self):
        wood = (0.72, 0.56, 0.38)
        table_z = 0.74
        mid_y = (SHELF_FRONT_Y + SHELF_BACK_Y) / 2
        half_depth = (SHELF_BACK_Y - SHELF_FRONT_Y) / 2
        self.board_tops = []
        top_z = table_z
        for level, grasp_z in enumerate(LEVEL_GRASP_Z):
            board_top = BASE[2] + grasp_z - GRASP_FRACTION * self.nominal_height
            self.board_tops.append(board_top)
            self.board([0.0, mid_y, board_top - BOARD / 2], [SHELF_HALF_WIDTH, half_depth, BOARD / 2], wood,
                       f"shelf_board_{level}")
            top_z = board_top
        roof = top_z + (self.board_tops[1] - self.board_tops[0])
        self.board([0.0, mid_y, roof - BOARD / 2], [SHELF_HALF_WIDTH, half_depth, BOARD / 2], wood, "shelf_roof")
        side_half_h = (roof - table_z) / 2
        for sign in (-1, 1):
            self.board([sign * (SHELF_HALF_WIDTH + BOARD / 2), mid_y, table_z + side_half_h],
                       [BOARD / 2, half_depth, side_half_h], wood, f"shelf_side_{sign:+d}")
        self.board([0.0, SHELF_BACK_Y + BOARD / 2, table_z + side_half_h],
                   [SHELF_HALF_WIDTH + BOARD, BOARD / 2, side_half_h], wood, "shelf_back")
        # Thin coloured label strips under every slot, so slots are visible in the head camera.
        for level, board_top in enumerate(self.board_tops):
            for slot, x in enumerate(SLOT_X):
                shade = 0.25 + 0.15 * slot
                self.board([x, SHELF_FRONT_Y - 0.001, board_top - BOARD / 2], [0.035, 0.001, BOARD / 2 * 0.8],
                           (0.95, 0.95 - shade * 0.4, 0.3 + shade * 0.3), f"label_{level}_{slot}")
        self.add_prohibit_area(sapien.Pose([0.0, mid_y, table_z + 0.05]), padding=0.05)

    def load_tray(self):
        color = (0.35, 0.55, 0.85)
        cx, cy = TRAY_CENTER
        floor_top = 0.74 + 0.006
        self.tray = self.board([cx, cy, 0.743], [TRAY_HALF, TRAY_HALF, 0.003], color, "tray")
        for dx, dy, hx, hy in ((TRAY_HALF, 0, 0.003, TRAY_HALF), (-TRAY_HALF, 0, 0.003, TRAY_HALF),
                               (0, TRAY_HALF, TRAY_HALF, 0.003), (0, -TRAY_HALF, TRAY_HALF, 0.003)):
            self.board([cx + dx, cy + dy, floor_top + TRAY_WALL / 2], [hx, hy, TRAY_WALL / 2], color, "tray_wall")
        self.tray_floor_z = floor_top
        self.add_prohibit_area(sapien.Pose([cx, cy, 0.76]), padding=0.08)

    def load_actors(self):
        # Height of the bottle used to place the boards; all five models are about 1.94 units tall.
        self.nominal_height = 1.94 * 0.08 * MEDICINE_SCALE
        self.load_shelf()
        self.load_tray()

        slots = [(level, slot) for level in range(3) for slot in range(5)]
        order = np.random.permutation(len(slots))
        self.target_level, self.target_slot = slots[order[0]]
        self.medicine_id = int(np.random.choice(BOTTLE_IDS))
        self.medicine, self.medicine_height = self.place_bottle(self.target_level, self.target_slot,
                                                                self.medicine_id, "medicine")
        self.distractors = []
        for k in order[1:1 + self.n_distractors]:
            level, slot = slots[k]
            actor, _ = self.place_bottle(level, slot, int(np.random.choice(BOTTLE_IDS)), f"distractor_{level}_{slot}")
            self.distractors.append(actor)

    def place_bottle(self, level, slot, model_id, name):
        x = SLOT_X[slot] + np.random.uniform(-0.01, 0.01)
        y = BOTTLE_Y + np.random.uniform(-0.008, 0.008)
        yaw = np.random.uniform(-np.pi, np.pi)
        # Models are y-up; [0.5, 0.5, 0.5, 0.5] stands them up, then a random turn about z.
        q_up = np.array([0.5, 0.5, 0.5, 0.5])
        q_yaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        q = t3d.quaternions.qmult(q_yaw, q_up)
        pose = sapien.Pose([x, y, self.board_tops[level] + 0.002], q)
        return self.create_medicine(pose, model_id, name)

    # --------------------------------------------------------------- expert
    def target(self, tcp, direction):
        """RoboTwin arm target for a tool_link position `tcp` and a horizontal approach `direction`."""
        d = np.array([direction[0], direction[1], 0.0])
        d /= np.linalg.norm(d)
        p = np.asarray(tcp, dtype=float) - TCP_OFFSET * d
        return p.tolist() + yaw_quat(d)

    def play_once(self):
        arm_tag = ArmTag("left")
        p = self.medicine.get_pose().p
        forward = [0.0, 1.0]
        grasp = np.array([p[0], p[1], p[2] + GRASP_FRACTION * self.medicine_height])

        self.move(self.open_gripper(arm_tag, pos=1.0))
        # Line up in front of the slot, then go straight in so the fingers clear the boards. The
        # distances are short because a horizontal gripper 15 cm above the base reaches only
        # from about 0.33 m (reachability.py), which matters for the middle bottom slots.
        self.move(self.move_to_pose(arm_tag, self.target(grasp + [0.0, -APPROACH, 0.0], forward)))
        self.move(self.move_to_pose(arm_tag, self.target(grasp, forward)))
        self.move(self.close_gripper(arm_tag, pos=0.0))
        # Lift clear of the board first: dragged along it, the bottle pivots between the fingers.
        self.move(self.move_by_displacement(arm_tag, z=0.025))
        self.move(self.move_by_displacement(arm_tag, y=-RETRACT))

        # Carry to the tray through a point in front of the robot, turning the gripper in two halves
        # so the bottle is not swung round in one long move. At the tray the gripper points away
        # from the base so the arm can reach the floor.
        to_tray = TRAY_CENTER - BASE[:2]
        self.move(self.move_to_pose(arm_tag, self.target(TRANSIT, [1.0, 1.0])))
        place_z = self.tray_floor_z + 0.02 + GRASP_FRACTION * self.medicine_height
        place = np.array([TRAY_CENTER[0], TRAY_CENTER[1], place_z])
        self.move(self.move_to_pose(arm_tag, self.target(place + [0.0, 0.0, 0.08], to_tray)))
        self.move(self.move_to_pose(arm_tag, self.target(place, to_tray)))
        self.move(self.open_gripper(arm_tag, pos=1.0))
        # Up first (a horizontal gripper cannot pull back this low, see reachability.py), then
        # back, so the demo shows the arm leaving the released bottle.
        back = -0.06 * to_tray / np.linalg.norm(to_tray)
        self.move(self.move_by_displacement(arm_tag, z=0.08))
        self.move(self.move_by_displacement(arm_tag, x=back[0], y=back[1]))

        self.info["info"] = {
            "{A}": f"080_pillbottle/base{self.medicine_id}",
            "{B}": f"{LEVEL_NAMES[self.target_level]} shelf, slot {self.target_slot + 1}",
        }
        return self.info

    def check_success(self):
        p = self.medicine.get_pose().p
        inside = np.all(np.abs(p[:2] - TRAY_CENTER) < TRAY_HALF - 0.01)
        low = p[2] < self.tray_floor_z + 0.05
        return bool(inside and low and self.robot.is_left_gripper_open())
