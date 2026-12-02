# Gento

Robot-side client ported from `openpi_tj_trian_New` `vla_client/openpi_client_gento.py`.

It reads `/tj/joint_states`, the two gripper feedback topics, and the compressed quad image, then sends that observation to the policy server. Returned 21D actions are published on `/tj/control/user/joint_cmd_*` and the gripper topics.

The quad image is not decoded here. The server must accept `compressed_image` and split it into `cam_high`, `cam_left_wrist`, and `cam_right_wrist`.

```bash
python -m examples.gento.main \
  --policy-host 6.6.7.1 \
  --policy-port 8000 \
  --task-prompt "uncap the pen"
```

Run this in the robot's ROS 2 environment (`rclpy`, `marvin_msgs`). Clear faults, set ready, and set run mode before starting. The client itself calls `/tj/control/set_input` with data `3`, and sets it back to `0` on exit.
