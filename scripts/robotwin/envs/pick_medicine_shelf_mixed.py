"""Pharmacy shelf with medicine boxes and bottles (Panthera-HT, single arm).

Same shelf, tray, camera and expert as pick_medicine_shelf (this class inherits from it), but
each slot holds either a pill bottle or a medicine box, and the target is a box or a bottle.

RoboTwin has no medicine boxes, so this task generates them on first use (ensure_box_assets):
BOX_DESIGNS lists invented product names (not real brands), each with its own colours and box
size. Every box becomes an OBJ mesh whose texture atlas prints a front with the name and dose,
a back with text lines, sides with a barcode, and a lid, plus a RoboTwin object description
(description/objects_description/medicine_box/base<N>.json) used for the {A} placeholder.
Collision is an exact box. Boxes stand with the printed front towards the robot (small random
yaw), and the gripper closes across the box width (4.5-5.5 cm; the gripper opens to 8 cm).

Task config keys:
  medicine_distractors  other items on the shelf (default 4)
  box_fraction          probability that the target and each distractor is a box (default 0.5)
  box_designs           design ids allowed in this run (default TRAIN_DESIGNS); use
                        HELDOUT_DESIGNS in an eval config to test boxes never seen in training
"""

import json
from pathlib import Path

import numpy as np
import sapien
import transforms3d as t3d

from . import pick_medicine_shelf as base_task
from .pick_medicine_shelf import (
    BOTTLE_IDS,
    BOTTLE_Y,
    SLOT_X,
    pick_medicine_shelf,
)
from .utils import *

ASSET_DIR = Path("assets/objects/medicine_box")
DESC_DIR = Path("description/objects_description/medicine_box")
ASSET_VERSION = "3"

# name, active ingredient line, dose line, main colour, accent colour, (width x, depth y, height z) in m,
# and plain descriptions for the instruction ({A}); the last two are unseen at training time.
BOX_DESIGNS = [
    ("ZOLVEX", "Paracetamol", "500 mg", (0.10, 0.35, 0.75), (0.95, 0.80, 0.20), (0.050, 0.025, 0.095),
     ["blue Zolvex box", "Zolvex medicine box", "blue and white medicine box", "box of Zolvex tablets"],
     ["blue box labelled Zolvex", "Zolvex pack with a yellow stripe"]),
    ("TRUVANOL", "Ibuprofen", "200 mg", (0.80, 0.15, 0.15), (1.00, 1.00, 1.00), (0.048, 0.022, 0.090),
     ["red Truvanol box", "Truvanol medicine box", "red and white medicine box", "box of Truvanol tablets"],
     ["red box labelled Truvanol", "Truvanol pack"]),
    ("PELOCIN", "Amoxicillin", "250 mg", (0.15, 0.55, 0.30), (0.95, 0.95, 0.95), (0.055, 0.030, 0.100),
     ["green Pelocin box", "Pelocin medicine box", "green antibiotic box", "box of Pelocin capsules"],
     ["green box labelled Pelocin", "Pelocin capsule pack"]),
    ("OSTRAVIT", "Vitamin D3", "1000 IU", (0.95, 0.55, 0.10), (0.30, 0.20, 0.10), (0.052, 0.035, 0.105),
     ["orange Ostravit box", "Ostravit vitamin box", "orange vitamin box", "box of Ostravit tablets"],
     ["orange box labelled Ostravit", "Ostravit vitamin pack"]),
    ("QUENALOR", "Loratadine", "10 mg", (0.55, 0.25, 0.65), (0.90, 0.85, 0.95), (0.046, 0.022, 0.088),
     ["purple Quenalor box", "Quenalor allergy box", "purple medicine box", "box of Quenalor tablets"],
     ["purple box labelled Quenalor", "Quenalor allergy pack"]),
    ("LUMACET", "Omeprazole", "20 mg", (0.05, 0.60, 0.65), (1.00, 1.00, 1.00), (0.050, 0.028, 0.098),
     ["teal Lumacet box", "Lumacet medicine box", "turquoise medicine box", "box of Lumacet capsules"],
     ["teal box labelled Lumacet", "Lumacet capsule pack"]),
    ("BRAVOFEN", "Aspirin", "81 mg", (0.95, 0.95, 0.92), (0.85, 0.10, 0.10), (0.054, 0.026, 0.092),
     ["white Bravofen box", "Bravofen medicine box", "white box with a red stripe", "box of Bravofen tablets"],
     ["white box labelled Bravofen", "Bravofen pack with red text"]),
    ("NEXADOL", "Metformin", "500 mg", (0.20, 0.20, 0.25), (0.40, 0.80, 0.95), (0.048, 0.032, 0.102),
     ["dark grey Nexadol box", "Nexadol medicine box", "dark medicine box", "box of Nexadol tablets"],
     ["grey box labelled Nexadol", "Nexadol pack"]),
    # Held out (HELDOUT_DESIGNS): not in the default training mix.
    ("TERVICIL", "Cetirizine", "10 mg", (0.95, 0.80, 0.15), (0.15, 0.30, 0.60), (0.050, 0.024, 0.094),
     ["yellow Tervicil box", "Tervicil medicine box", "yellow medicine box", "box of Tervicil tablets"],
     ["yellow box labelled Tervicil", "Tervicil pack"]),
    ("MEDIRA", "Amlodipine", "5 mg", (0.85, 0.40, 0.55), (1.00, 1.00, 1.00), (0.052, 0.027, 0.097),
     ["pink Medira box", "Medira medicine box", "pink medicine box", "box of Medira tablets"],
     ["pink box labelled Medira", "Medira pack"]),
]
TRAIN_DESIGNS = list(range(8))
HELDOUT_DESIGNS = [8, 9]
BOX_YAW = np.deg2rad(8.0)  # boxes stand roughly square to the shelf front
# Wider than pick_medicine_shelf (0.31). There, slots 1 and 5 are 7 cm from the side panels while an
# open gripper spans 7.5 cm from its centre (4 cm gap + 3.5 cm finger), so the outer finger hits the
# panel and the arm swings the other finger into a box. Slot positions are unchanged.
SHELF_HALF_WIDTH = 0.345


# ------------------------------------------------------------------ assets
def _font(size, bold=True):
    from PIL import ImageFont

    for name in (("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _light(c):
    """True for colours too pale for text on white (and that need dark text on them)."""
    return 0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2] > 0.7


def _rgb(c):
    return tuple(int(255 * v) for v in c)


def _fit_text(draw, text, width, size, bold=True):
    font = _font(size, bold)
    while size > 8 and draw.textlength(text, font=font) > width:
        size -= 2
        font = _font(size, bold)
    return font


def _face_images(design, px_per_m=10000):
    """Images for the six faces, each at the face's true aspect ratio."""
    from PIL import Image, ImageDraw

    name, ingredient, dose, main, accent, (w, d, h), _, _ = design
    rng = np.random.default_rng(sum(map(ord, name)))  # fixed barcode per design
    white = (250, 250, 248)
    size = lambda a, b: (int(a * px_per_m), int(b * px_per_m))

    def panel(width_m, height_m, bg=white):
        img = Image.new("RGB", size(width_m, height_m), bg)
        return img, ImageDraw.Draw(img)

    # Front: coloured top band with the name, white middle with ingredient and dose, accent stripe.
    # Pale boxes (white BRAVOFEN, yellow TERVICIL) print the dose and bottom band in the accent colour.
    ink = accent if _light(main) else main
    on_main = (30, 30, 30) if _light(main) else white
    front, dr = panel(w, h)
    W, H = front.size
    dr.rectangle([0, 0, W, int(0.38 * H)], fill=_rgb(main))
    dr.rectangle([0, int(0.38 * H), W, int(0.44 * H)], fill=_rgb(accent))
    dr.rectangle([0, int(0.90 * H), W, H], fill=_rgb(ink))
    font = _fit_text(dr, name, 0.9 * W, int(0.16 * H))
    dr.text((W / 2, 0.20 * H), name, font=font, fill=on_main, anchor="mm")
    dr.text((W / 2, 0.56 * H), ingredient, font=_fit_text(dr, ingredient, 0.9 * W, int(0.09 * H), False),
            fill=(40, 40, 40), anchor="mm")
    dr.text((W / 2, 0.70 * H), dose, font=_fit_text(dr, dose, 0.9 * W, int(0.12 * H)), fill=_rgb(ink), anchor="mm")
    dr.text((W / 2, 0.82 * H), "30 tablets", font=_font(int(0.05 * H), False), fill=(90, 90, 90), anchor="mm")

    # Back: name band and grey text lines.
    back, dr = panel(w, h)
    dr.rectangle([0, 0, W, int(0.15 * H)], fill=_rgb(main))
    for k in range(9):
        y = int((0.24 + 0.07 * k) * H)
        dr.rectangle([int(0.1 * W), y, int((0.3 + 0.6 * rng.uniform(0.5, 1.0)) * W), y + int(0.02 * H)],
                     fill=(150, 150, 150))

    def side():
        img, dr = panel(d, h)
        sw, sh = img.size
        dr.rectangle([0, 0, sw, int(0.38 * sh)], fill=_rgb(main))
        dr.rectangle([0, int(0.38 * sh), sw, int(0.44 * sh)], fill=_rgb(accent))
        # Barcode, for a later scanning task.
        x = int(0.15 * sw)
        while x < 0.85 * sw:
            bar = int(rng.integers(1, 4))
            dr.rectangle([x, int(0.55 * sh), x + bar, int(0.80 * sh)], fill=(20, 20, 20))
            x += bar + int(rng.integers(1, 4))
        return img

    top, dr = panel(w, d, _rgb(main))
    TW, TH = top.size
    dr.text((TW / 2, TH / 2), name, font=_fit_text(dr, name, 0.9 * TW, int(0.5 * TH)), anchor="mm",
            fill=on_main)
    bottom, _ = panel(w, d, _rgb(main))
    return {"front": front, "back": back, "left": side(), "right": side(), "top": top, "bottom": bottom}


# Face frames in box coordinates (x width, y depth with the front at -y, z height):
# outward normal, image right, image up. right x up = normal, so the triangles face outwards.
FACES = {
    "front": ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    "back": ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
    "left": ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
    "right": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "top": ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    "bottom": ((0, 0, -1), (1, 0, 0), (0, -1, 0)),
}
CELL = 512  # atlas cell size in pixels; 3 x 2 cells


def _write_box(design, idx):
    from PIL import Image

    name, ingredient, dose, _, _, dims, seen, unseen = design
    half = np.array(dims) / 2
    faces = _face_images(design)
    atlas = Image.new("RGB", (3 * CELL, 2 * CELL), (255, 255, 255))
    lines = [f"mtllib box{idx}.mtl", "usemtl box"]
    v_lines, vt_lines, vn_lines, f_lines = [], [], [], []
    for k, (face, (n, r, u)) in enumerate(FACES.items()):
        col, row = k % 3, k // 3
        atlas.paste(faces[face].resize((CELL, CELL), Image.LANCZOS), (col * CELL, row * CELL))
        n, r, u = (np.array(a, float) for a in (n, r, u))
        c = n * half + [0.0, 0.0, half[2]]  # origin at the bottom face, like the bottles
        r_h, u_h = r * half, u * half
        corners = [c - r_h - u_h, c + r_h - u_h, c + r_h + u_h, c - r_h + u_h]
        # UV of the cell corners (OBJ v runs upwards), inset half a pixel against bleeding.
        e = 0.5
        u0, u1 = (col * CELL + e) / (3 * CELL), ((col + 1) * CELL - e) / (3 * CELL)
        v_top, v_bot = 1 - (row * CELL + e) / (2 * CELL), 1 - ((row + 1) * CELL - e) / (2 * CELL)
        uvs = [(u0, v_bot), (u1, v_bot), (u1, v_top), (u0, v_top)]
        base = 4 * k
        for p, (tu, tv) in zip(corners, uvs):
            v_lines.append("v {:.6f} {:.6f} {:.6f}".format(*p))
            vt_lines.append(f"vt {tu:.6f} {tv:.6f}")
        vn_lines.append("vn {:.0f} {:.0f} {:.0f}".format(*n))
        a, b, cc, dd = (base + i + 1 for i in range(4))
        f_lines += [f"f {a}/{a}/{k + 1} {b}/{b}/{k + 1} {cc}/{cc}/{k + 1}",
                    f"f {a}/{a}/{k + 1} {cc}/{cc}/{k + 1} {dd}/{dd}/{k + 1}"]
    (ASSET_DIR / f"box{idx}.obj").write_text("\n".join(lines + v_lines + vt_lines + vn_lines + f_lines) + "\n")
    (ASSET_DIR / f"box{idx}.mtl").write_text(
        f"newmtl box\nKa 1 1 1\nKd 1 1 1\nKs 0.05 0.05 0.05\nNs 10\nmap_Kd box{idx}.png\n")
    atlas.save(ASSET_DIR / f"box{idx}.png")
    desc = {"raw_description": "medicine box", "seen": seen, "unseen": unseen,
            "name": name, "ingredient": ingredient, "dose": dose}
    (DESC_DIR / f"base{idx}.json").write_text(json.dumps(desc, indent=4))


def ensure_box_assets():
    """Writes the box meshes, textures and descriptions into RoboTwin if they are missing or stale."""
    stamp = ASSET_DIR / "VERSION"
    if stamp.exists() and stamp.read_text().strip() == ASSET_VERSION:
        return
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    DESC_DIR.mkdir(parents=True, exist_ok=True)
    for idx, design in enumerate(BOX_DESIGNS):
        _write_box(design, idx)
    stamp.write_text(ASSET_VERSION + "\n")


# -------------------------------------------------------------------- task
class pick_medicine_shelf_mixed(pick_medicine_shelf):

    def setup_demo(self, **kwags):
        self.box_fraction = float(kwags.get("box_fraction", 0.5))
        self.box_designs = list(kwags.get("box_designs", TRAIN_DESIGNS))
        ensure_box_assets()
        super().setup_demo(**kwags)

    def load_shelf(self):
        saved = base_task.SHELF_HALF_WIDTH
        base_task.SHELF_HALF_WIDTH = SHELF_HALF_WIDTH  # read by the parent's load_shelf
        try:
            super().load_shelf()
        finally:
            base_task.SHELF_HALF_WIDTH = saved

    def create_box_medicine(self, pose, design_id, name):
        dims = np.array(BOX_DESIGNS[design_id][5])
        sub_scene, pose = preprocess(self, pose)
        builder = sub_scene.create_actor_builder()
        builder.set_physx_body_type("dynamic")
        material = self.scene.create_physical_material(1.0, 0.9, 0.0)
        builder.add_box_collision(pose=sapien.Pose([0, 0, dims[2] / 2]), half_size=dims / 2, material=material)
        builder.add_visual_from_file(filename=str(ASSET_DIR / f"box{design_id}.obj"))
        entity = builder.build(name=name)
        entity.set_name(name)
        entity.set_pose(pose)
        actor = Actor(entity, {"extents": dims.tolist(), "scale": [1.0, 1.0, 1.0]})
        actor.set_mass(0.04)
        return actor, float(dims[2])

    def place_box(self, level, slot, design_id, name):
        x = SLOT_X[slot] + np.random.uniform(-0.01, 0.01)
        y = BOTTLE_Y + np.random.uniform(-0.008, 0.008)
        yaw = np.random.uniform(-BOX_YAW, BOX_YAW)
        pose = sapien.Pose([x, y, self.board_tops[level] + 0.002], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        return self.create_box_medicine(pose, design_id, name)

    def place_item(self, level, slot, name):
        """A box or a bottle; returns (actor, height, description path for {A})."""
        if np.random.rand() < self.box_fraction:
            design = int(np.random.choice(self.box_designs))
            actor, height = self.place_box(level, slot, design, name)
            return actor, height, f"medicine_box/base{design}"
        model = int(np.random.choice(BOTTLE_IDS))
        actor, height = self.place_bottle(level, slot, model, name)
        return actor, height, f"080_pillbottle/base{model}"

    def load_actors(self):
        self.nominal_height = 1.94 * 0.08 * 0.6  # same boards as pick_medicine_shelf
        self.load_shelf()
        self.load_tray()

        slots = [(level, slot) for level in range(3) for slot in range(5)]
        order = np.random.permutation(len(slots))
        self.target_level, self.target_slot = slots[order[0]]
        self.medicine, self.medicine_height, self.medicine_desc = self.place_item(
            self.target_level, self.target_slot, "medicine")
        self.medicine_id = int(self.medicine_desc.rsplit("base", 1)[1])  # read by the parent play_once
        self.distractors = []
        for k in order[1:1 + self.n_distractors]:
            level, slot = slots[k]
            actor, _, _ = self.place_item(level, slot, f"distractor_{level}_{slot}")
            self.distractors.append(actor)

    def play_once(self):
        info = super().play_once()
        info["info"]["{A}"] = self.medicine_desc
        return info
