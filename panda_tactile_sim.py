import os
import sys
import mujoco
import mujoco.viewer
import time
import numpy as np
import h5py
import random
from datetime import datetime
import xml.etree.ElementTree as ET

class NativeTactileSensor:
    def __init__(self, model, data, width=320, height=240):
        self.model = model
        self.data = data
        self.width = width
        self.height = height
        self.renderer = mujoco.Renderer(model, height, width)
        self.cam_names = ["wrist_camera", "left_digit_camera", "right_digit_camera"]
        self.cam_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name) for name in self.cam_names]

    def render_all(self):
        images = {}
        for name, cam_id in zip(self.cam_names, self.cam_ids):
            self.renderer.update_scene(self.data, camera=cam_id)
            if "digit" in name:
                self.renderer.enable_depth_rendering()
                depth = self.renderer.render()
                tactile_depth = np.clip((0.05 - depth) / 0.05, 0, 1)
                img = (tactile_depth * 255).astype(np.uint8)
                img = np.stack([img]*3, axis=-1)
            else:
                self.renderer.disable_depth_rendering()
                img = self.renderer.render()
            images[name] = img
        return images

class GSOSelector:
    def __init__(self, gso_root_path):
        self.models_path = os.path.join(gso_root_path, "models")
        self.object_names = [d for d in os.listdir(self.models_path) 
                            if os.path.isdir(os.path.join(self.models_path, d)) and not d.startswith(".")]
        print(f"Found {len(self.object_names)} GSO objects.")

    def get_random_object(self):
        obj_name = random.choice(self.object_names)
        obj_dir = os.path.join(self.models_path, obj_name)
        return obj_name, os.path.abspath(os.path.join(obj_dir, "model.xml"))

def process_xml_to_absolute(xml_path):
    """Parses an XML and makes all file paths absolute."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    base_dir = os.path.dirname(xml_path)
    
    # 1. Update Compiler Meshdir
    compiler = root.find("compiler")
    mesh_prefix = ""
    if compiler is not None:
        if "meshdir" in compiler.attrib:
            mesh_prefix = compiler.get("meshdir")
            # We will handle meshdir by prepending it to files directly
            # and then removing the meshdir attribute to avoid confusion
            del compiler.attrib["meshdir"]

    # 2. Update all file references
    for tag in ["mesh", "texture", "skin"]:
        for item in root.findall(f".//{tag}"):
            if "file" in item.attrib:
                rel_path = item.get("file")
                # Combine base + prefix + relative
                full_path = os.path.abspath(os.path.join(base_dir, mesh_prefix, rel_path))
                item.set("file", full_path)
    return root

def build_scene(panda_xml_path, obj_xml_path):
    # Process both XMLs to be absolute
    panda_root = process_xml_to_absolute(panda_xml_path)
    obj_root = process_xml_to_absolute(obj_xml_path)
    
    # Merge Assets
    panda_assets = panda_root.find("asset")
    obj_assets = obj_root.find("asset")
    if obj_assets is not None:
        for item in obj_assets:
            panda_assets.append(item)
            
    # Merge Body
    worldbody = panda_root.find("worldbody")
    
    # 1. Add Floor (Ensure it is solid and large)
    floor = ET.Element("geom", name="table_floor", size="2 2 0.05", type="plane", rgba="0.2 0.3 0.4 1")
    worldbody.append(floor)
    
    # 2. Add Object
    obj_worldbody = obj_root.find("worldbody")
    obj_body = obj_worldbody.find("body")
    
    # Wrap obj in a parent with freejoint and position
    wrapper = ET.Element("body", name="target_obj", pos="0.45 0 0.05")
    wrapper.append(ET.Element("freejoint"))
    wrapper.append(obj_body)
    worldbody.append(wrapper)
    
    return ET.tostring(panda_root, encoding="unicode")

class PandaController:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        # Use substring search for actuator because name might have changed during merge
        self.finger_actuator_idx = -1
        for i in range(model.nu):
            if "actuator8" in mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i):
                self.finger_actuator_idx = i
                break
        self.reset_state()

    def reset_state(self):
        self.home_pos = [0, -0.785, 0, -2.356, 0, 1.57, 0.785]
        self.pre_grasp = [0, 0.2, 0, -2.2, 0, 2.4, 0.785]
        self.grasp_pos = [0, 0.45, 0, -2.0, 0, 2.45, 0.785]
        self.state = "HOME"
        self.state_start_time = 0
        self.episode_finished = False

    def step(self, current_time):
        elapsed = current_time - self.state_start_time
        if self.state == "HOME":
            self._set_arm_ctrl(self.home_pos); self._set_finger_ctrl(255)
            if elapsed > 2.0: self.state = "PRE_GRASP"; self.state_start_time = current_time
        elif self.state == "PRE_GRASP":
            self._set_arm_ctrl(self.pre_grasp); self._set_finger_ctrl(255)
            if elapsed > 2.0: self.state = "GRASP"; self.state_start_time = current_time
        elif self.state == "GRASP":
            self._set_arm_ctrl(self.grasp_pos); self._set_finger_ctrl(255)
            if elapsed > 2.0: self.state = "CLOSE"; self.state_start_time = current_time
        elif self.state == "CLOSE":
            self._set_arm_ctrl(self.grasp_pos); self._set_finger_ctrl(130) 
            if elapsed > 2.0: self.state = "LIFT"; self.state_start_time = current_time
        elif self.state == "LIFT":
            lift_pos = self.grasp_pos.copy(); lift_pos[1] -= 0.5
            self._set_arm_ctrl(lift_pos); self._set_finger_ctrl(130)
            if elapsed > 2.0: self.episode_finished = True

    def _set_arm_ctrl(self, target_joints):
        for i in range(len(target_joints)): self.data.ctrl[i] = target_joints[i]
    def _set_finger_ctrl(self, value):
        if self.finger_actuator_idx != -1: self.data.ctrl[self.finger_actuator_idx] = value

class DataRecorder:
    def __init__(self, output_dir="recorded_data"):
        self.output_dir = output_dir
        if not os.path.exists(output_dir): os.makedirs(output_dir)
        self.reset()
    def reset(self):
        self.buffer = {"wrist_rgb": [], "left_tactile": [], "right_tactile": [], "qpos": [], "ctrl": [], "time": []}
    def record_step(self, images, data):
        self.buffer["wrist_rgb"].append(images["wrist_camera"])
        self.buffer["left_tactile"].append(images["left_digit_camera"])
        self.buffer["right_tactile"].append(images["right_digit_camera"])
        self.buffer["qpos"].append(data.qpos.copy())
        self.buffer["ctrl"].append(data.ctrl.copy())
        self.buffer["time"].append(data.time)
    def save_episode(self, obj_name):
        if len(self.buffer["time"]) == 0: return
        filename = os.path.join(self.output_dir, f"episode_{datetime.now().strftime('%Y%m%d_%H%M%S')}.h5")
        with h5py.File(filename, "w") as f:
            for key, val in self.buffer.items(): f.create_dataset(key, data=np.array(val), compression="gzip")
            f.attrs["object"] = obj_name
        print(f"Saved: {obj_name}")
        self.reset()

def main():
    workspace_root = os.getcwd()
    gso_path = os.path.join(workspace_root, "props", "gso_models")
    panda_xml = os.path.join(workspace_root, "mujoco_menagerie", "franka_emika_panda", "panda.xml")
    
    gso = GSOSelector(gso_path)
    recorder = DataRecorder(output_dir=os.path.join(workspace_root, "recorded_data"))

    while True:
        obj_name, obj_xml = gso.get_random_object()
        scene_xml = build_scene(panda_xml, obj_xml)
        
        # Load model directly from the absolute-path-fixed string
        model = mujoco.MjModel.from_xml_string(scene_xml)
        data = mujoco.MjData(model)
        tactile = NativeTactileSensor(model, data)
        controller = PandaController(model, data)

        print(f"--- Episode: {obj_name} ---")
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running() and not controller.episode_finished:
                step_start = time.time()
                controller.step(data.time)
                mujoco.mj_step(model, data)
                if int(data.time * 100) % 10 == 0:
                    recorder.record_step(tactile.render_all(), data)
                viewer.sync()
                time_until_next_step = model.opt.timestep - (time.time() - step_start)
                if time_until_next_step > 0: time.sleep(time_until_next_step)
            
            if controller.episode_finished: recorder.save_episode(obj_name)
            if not viewer.is_running(): break

if __name__ == "__main__":
    main()
