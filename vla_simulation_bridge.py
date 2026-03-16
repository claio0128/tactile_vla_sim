import os
import sys
import mujoco
import mujoco.viewer
import time
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor
import xml.etree.ElementTree as ET

# --- 1. VLA MODEL WRAPPER ---
class VLAPolicy:
    def __init__(self, model_id="openvla/openvla-7b"):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Loading VLA Policy to {self.device}...")
        
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_id, 
            torch_dtype=torch.float16, 
            low_cpu_mem_usage=True, 
            trust_remote_code=True
        )
        
        # Quantization for speed on Mac
        try:
            from torchao.quantization import quantize_, Int8WeightOnlyConfig
            quantize_(self.model, Int8WeightOnlyConfig(version=2))
            print("VLA Quantized (8-bit).")
        except:
            print("VLA Running in standard FP16.")
            
        self.model.to(self.device)
        print("VLA Policy Ready.")

    def get_action(self, image_np, instruction):
        # Prepare Input
        image = Image.fromarray(image_np)
        prompt = f"In: {instruction}\nOut:"
        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.device, dtype=torch.float16)
        
        # Predict
        with torch.inference_mode():
            action = self.model.predict_action(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                unnorm_key="bridge_orig"
            )
        return action # [dx, dy, dz, droll, dpitch, dyaw, gripper]

# --- 2. ROBOT ENVIRONMENT & UTILS ---
# (Re-using your XML building logic)
def build_merged_xml(panda_xml_path, obj_xml_path):
    def process_xml_to_absolute(xml_path):
        tree = ET.parse(xml_path); root = tree.getroot(); base_dir = os.path.dirname(xml_path)
        compiler = root.find("compiler"); mesh_prefix = ""
        if compiler is not None and "meshdir" in compiler.attrib:
            mesh_prefix = compiler.get("meshdir"); del compiler.attrib["meshdir"]
        for tag in ["mesh", "texture", "skin"]:
            for item in root.findall(f".//{tag}"):
                if "file" in item.attrib:
                    item.set("file", os.path.abspath(os.path.join(base_dir, mesh_prefix, item.get("file"))))
        return root

    panda_root = process_xml_to_absolute(panda_xml_path)
    obj_root = process_xml_to_absolute(obj_xml_path)
    panda_assets = panda_root.find("asset")
    obj_assets = obj_root.find("asset")
    if obj_assets is not None:
        for item in obj_assets: panda_assets.append(item)
    worldbody = panda_root.find("worldbody")
    worldbody.append(ET.Element("geom", name="table_floor", size="2 2 0.05", type="plane", rgba="0.2 0.3 0.4 1"))
    obj_body = obj_root.find("worldbody").find("body")
    wrapper = ET.Element("body", name="target_obj", pos="0.45 0 0.05")
    wrapper.append(ET.Element("freejoint"))
    wrapper.append(obj_body)
    worldbody.append(wrapper)
    return ET.tostring(panda_root, encoding="unicode")

def main():
    # Paths
    workspace_root = os.getcwd()
    panda_xml = os.path.join(workspace_root, "mujoco_menagerie", "franka_emika_panda", "panda.xml")
    gso_path = os.path.join(workspace_root, "props", "gso_models", "models")
    # Let's pick a simple object for the first test (e.g. a bottle)
    obj_xml = os.path.join(gso_path, "Nutri_Grain_Cereal_Bars_Apple_Cinnamon", "model.xml")
    
    # 1. Load VLA Model
    vla = VLAPolicy()
    
    # 2. Build and Load Scene
    scene_xml = build_merged_xml(panda_xml, obj_xml)
    model = mujoco.MjModel.from_xml_string(scene_xml)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, 224, 224) # OpenVLA expects 224x224
    
    # Wrist Camera ID
    wrist_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera")
    finger_actuator_idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8")

    print("\n--- VLA-MuJoCo Baseline Test ---")
    instruction = "Pick up the object."
    print(f"Goal: {instruction}")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            
            # 1. Capture Vision (Robot's Eyes)
            renderer.update_scene(data, camera=wrist_cam_id)
            obs_img = renderer.render()
            
            # 2. Query VLA Policy
            # (Note: In a real test, we do this at ~5-10Hz, not 500Hz)
            if int(data.time * 100) % 20 == 0:
                print("Thinking...")
                action = vla.get_action(obs_img, instruction)
                # action = [dx, dy, dz, droll, dpitch, dyaw, gripper]
                
                # 3. Apply Action (Delta Control)
                # OpenVLA returns deltas. We add them to current state.
                # Simplified: move joints based on delta cartesian (would need IK for real)
                # For this baseline, let's just print and simulate basic reach.
                print(f"VLA suggested movement: {action[:3]}")
                
                # Control the gripper
                if finger_actuator_idx != -1:
                    # action[6] > 0.5 means open, < 0.5 means close.
                    data.ctrl[finger_actuator_idx] = 255 if action[6] > 0.5 else 0

            # Step Physics
            mujoco.mj_step(model, data)
            viewer.sync()

            # Sync time
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

if __name__ == "__main__":
    main()
