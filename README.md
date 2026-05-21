# KUKA Dual-Arm Box Task - Isaac Sim 5.1 Extension

This project implements an Omniverse Kit / Isaac Sim extension for a dual-arm KUKA box-handling workflow.  It assumes Isaac Sim 5.1.0 at runtime, while keeping the core task and safety logic testable in a normal Python environment.

## Implemented Scope

- Two KUKA arm references loaded from Isaac assets.
- Table, fixed box body, dynamic lid, and dynamic payload block.
- Collision, mass, and PhysX contact-offset setup for task objects.
- Full task state machine:
  1. Arm 1 moves above the lid and grasps it.
  2. Arm 1 moves the lid to a temporary position and releases it.
  3. Arm 2 moves to the block and grasps it.
  4. Arm 2 places the block into the box and releases it.
  5. Arm 1 re-grasps the lid and closes the box.
  6. Both arms return to home pose.
- Extension UI with Start, Reset, status display, box/block X-Y sliders, and a virtual safety-zone toggle.
- Collaborative safety monitor with a virtual AABB zone, hysteresis, pause/resume behavior, and a depth-camera scaffold.

## Project Layout

```text
NWW/
├── extension.toml
├── extension.py              # compatibility wrapper
├── scene_builder.py          # compatibility wrapper
├── arm_controller.py         # compatibility wrapper
├── state_machine.py          # compatibility wrapper
├── safety_monitor.py         # compatibility wrapper
├── kuka_box_task/
│   ├── __init__.py
│   ├── compat.py             # Isaac 5.x / legacy namespace compatibility helpers
│   ├── extension.py          # Kit lifecycle, UI, scene wiring
│   ├── scene/
│   │   └── scene_builder.py
│   ├── task/
│   │   ├── arm_controller.py
│   │   └── state_machine.py
│   └── safety/
│       └── safety_monitor.py
└── tests/
    ├── test_state_machine.py
    └── test_safety_monitor.py
```

The root Python files remain as wrappers so existing imports still work.  The actual implementation lives under `kuka_box_task/`.

## Isaac Sim 5.1 Notes

The extension prefers Isaac Sim 5.x style namespaces such as `isaacsim.core.api`, while falling back to legacy `omni.isaac.*` modules when needed.  Because this workspace does not include Isaac Sim, the following runtime APIs must still be smoke-tested inside Isaac Sim 5.1.0:

- `World`, `DynamicCuboid`, `FixedCuboid`, and `Robot` constructors.
- KUKA LBR iiwa USD, URDF, and RMPflow config asset paths.
- `RmpFlow`, `ArticulationMotionPolicy`, and `MotionPolicyController` constructor signatures.
- `SurfaceGripper` constructor and initialization signature.

If the LBR iiwa RMPflow config path differs in Isaac Sim 5.1.0, update `SceneConfig.rmpflow_config_path` in `kuka_box_task/scene/scene_builder.py`.

## Installing As An Extension

1. Add this repository folder to Isaac Sim's extension search paths.
2. Start Isaac Sim 5.1.0.
3. Open Extension Manager.
4. Search for `KUKA Dual-Arm Box Task`.
5. Enable the extension.

The extension module declared in `extension.toml` is `kuka_box_task`.

## Running The Task

1. Enable the extension and open the `KUKA Box Task` window.
2. Press `Start Task`.
3. Press Play in Isaac Sim if simulation is not already running.
4. Watch the status label progress through opening lid, picking object, placing object, closing lid, homing, and done.

Use the X/Y sliders to change box and block positions, then press `Apply Positions & Rebuild` to rebuild the scene and restart the task with the new positions.

## Collaborative Safety

The implemented safety path is a virtual work-cell safety zone:

- Sensor model: AABB safety zone in world coordinates.
- Detection source: registered human-proxy prim paths.
- Detection logic: a hazard must be seen for several consecutive frames before the task pauses.
- Clear logic: the zone must remain clear for several frames before the task resumes.
- Strategy: pause both arms, zero joint velocity, preserve gripper hold, then resume from the saved FSM state.

The depth-camera path is scaffolded in `SafetyMonitor._check_depth_camera()`.  A production version should attach an RGB-D or depth camera to the cell, read `distance_to_camera` frames through Replicator or an OmniGraph pipeline, count near pixels inside the region of interest, and map outer/inner zones to reduced speed or full stop.

For a human-shared digital twin, add:

- Depth/RGB-D cameras or lidar for workspace intrusion detection.
- Optional contact/force-torque sensors for unexpected collision detection.
- Human-proxy tracking from skeleton, marker, or semantic segmentation data.
- Safety policies such as speed reduction, protective stop, gripper hold, operator acknowledgement, and clear-zone hysteresis before resume.

## Local Verification Without Isaac Sim

The tests avoid Isaac imports and validate the FSM and safety helper logic:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m py_compile .\kuka_box_task\task\state_machine.py .\kuka_box_task\safety\safety_monitor.py .\kuka_box_task\scene\scene_builder.py .\kuka_box_task\task\arm_controller.py .\kuka_box_task\extension.py
```

If `numpy` is not installed, the unit tests skip cleanly instead of failing with Isaac-related import errors.

## Isaac Sim 5.1 Verification Checklist

- Extension Manager loads `KUKA Dual-Arm Box Task` without import errors.
- UI window displays Start, Reset, status, sliders, and safety checkbox.
- Pressing Start creates table, box, lid, block, and two KUKA arms.
- Output log shows explicit state transitions.
- Lid and block attach/release through the configured gripper path.
- Task completes and reaches `DONE` with both arms returning home.
- A registered human proxy entering the safety zone pauses motion and resumes after leaving.
- Rebuilding after slider changes does not duplicate physics callbacks or stale prims.

## Known Limitations

- The project cannot be fully runtime-validated without Isaac Sim 5.1.0 installed.
- Surface gripper creation may require minor constructor adjustment depending on the exact Isaac Sim 5.1 API.
- The KUKA asset and RMPflow config paths should be verified in the target Isaac Sim installation.
- The box body is fixed for simulation stability; lid and block remain dynamic.
- Depth-camera safety is implemented as a scaffold and concept path, not a fully tuned sensor pipeline.
