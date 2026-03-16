import mujoco
import mujoco.viewer
import time

# A simple XML model for a plane and a cube
xml = """
<mujoco>
  <worldbody>
    <light diffuse=".5 .5 .5" pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="1 1 .01" rgba=".9 .9 .9 1"/>
    <body pos="0 0 1">
      <joint type="free"/>
      <geom type="box" size=".1 .1 .1" rgba="0 1 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""

# Load the model and data
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

# Launch the passive viewer
with mujoco.viewer.launch_passive(model, data) as viewer:
    # Run the simulation loop
    start_time = time.time()
    while viewer.is_running() and time.time() - start_time < 30:
        step_start = time.time()

        # Step the physics
        mujoco.mj_step(model, data)

        # Update the viewer
        viewer.sync()

        # Try to keep the simulation running in real-time
        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

print("Simulation finished.")
