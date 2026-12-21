# 一条 UMI 数据如何求 Gento 全身逆解

一条 29 维数据不能直接交给 SDK。这一帧里 SDK 只被调用三次：一次躯干正解，两次单臂逆解。头的两个角和两只夹爪不进逆解。

单臂内部怎么从 TCP 拆出 J1～J7，见 [Gento Skye 双臂逆运动学](https://github.com/HengdongTech/tianji_gento_skye_sdk/blob/161d7742e055bf89f1537b9492ef49f3b6f88e10/lecture-notes/skye_dual_arm_ik_zh.md)。本文只写这条 29 维数据到全身关节的调用顺序。

数据来自 [TacVerse · XTac-UMI-G1 Head-view](https://huggingface.co/collections/TacVerse/tacverse-xtac-umi-g1-head-view)，字段以 [xtac-umi-g1-arrange-desk-items-a](https://huggingface.co/datasets/TacVerse/xtac-umi-g1-arrange-desk-items-a) 的 `meta/info.json` 为准。`observation.state` 和 `action` 都是下面这 29 个数。求演示轨迹的关节角时，用 `observation.state`。

## 29 个数怎么切

| 下标 | 字段 | 这一步交给谁 |
|---|---|---|
| 0–2 | `left_tcp.x y z` | 组左手 4×4 |
| 3–8 | `left_tcp.r1 … r6` | 组左手 4×4 |
| 9 | `left_gripper.pos` | 原样映射到左夹爪，不进逆解 |
| 10–12 | `right_tcp.x y z` | 组右手 4×4 |
| 13–18 | `right_tcp.r1 … r6` | 组右手 4×4 |
| 19 | `right_gripper.pos` | 原样映射到右夹爪，不进逆解 |
| 20–22 | `head.x y z` | 用来定这段的起点头系，以及头的两个角 |
| 23–28 | `head.r1 … r6` | 同上 |

`r1…r6` 按 UMI 的记法是旋转矩阵的前两列。第三列由前两列叉乘得到。位置在卡面上没有写单位，这套跟踪位姿一般是米，送进 SDK 前乘 1000 变成毫米。用一帧里手从桌面抬起的高度核对，应是几百毫米。

`info.json` 里有 `tcp_frame_convention: mirrored-v1`，左右夹爪轴向是镜像定义的。卡面没有给出轴对应表。还原之后，用视频里一帧已知朝向核对右爪。`observation.tracker_confidence` 低的帧不拿去解，关节保持上一帧。

## SDK 实际算什么

运动学在 [GentoRobot.py](https://github.com/HengdongTech/tianji_gento_skye_sdk/blob/161d7742e055bf89f1537b9492ef49f3b6f88e10/SDK/00040701/PYTHON_SDK/GentoRobot.py) 里分成两套，没有一个函数同时吐出全身关节。

| 调用 | 输入 | 输出 |
|---|---|---|
| `skye_body_forward_kinematics` | 3 个数：`[升降 mm, 腰俯仰 °, 腰旋转 °]` | 左、右臂基座在世界系下的两张 4×4 |
| `inverse_kinematics(0, params)` | 左手目标，已经写在左臂基座系 | 左臂 J1～J7 |
| `inverse_kinematics(1, params)` | 右手目标，已经写在右臂基座系 | 右臂 J1～J7 |

臂的逆解一次只解一条。躯干角定下来之后，两条臂互不进入对方的方程，连续调用两次即可。`inverse_kinematics` 只计算，不驱动机械臂。

三个躯干数的顺序以 [FXSkyeBodyKinematics.h](https://github.com/HengdongTech/tianji_gento_skye_sdk/blob/161d7742e055bf89f1537b9492ef49f3b6f88e10/SDK/00040701/C_SDK/Kinematics/SkyeBodyKinematics/FXSkyeBodyKinematics.h) 为准：`jv[0]` 是升降（毫米），`jv[1]` 是俯仰（度），`jv[2]` 是绕竖直轴的转角（度）。拼到下面的 21 维命令时，`jv[2]` 放进腰 yaw，`jv[1]` 放进腰 pitch。

`skye_body_inverse_kinematics(左位置, 右位置)` 只吃已经在 Gento 世界系里的两只手的位置，用来在「靠近参考躯干」和「两臂长度靠近参考臂长」之间做平衡。它不看朝向，也不吃头。跟踪系里的原始 `xyz` 不要直接送进去。

## 启动时做一次

连上机器人之后：

```python
robot.init_single_arm_config(0)
robot.init_single_arm_config(1)
```

这两次把左右臂的杆长、限位读进来。后面每一帧都复用这个运动学句柄。

一段数据还要先定一个基准。选这一段里跟踪置信度高的第一帧，记下头的 4×4，记为 `T_head0`。人在房间里走动时，跟踪原点每段都不一样，后面每一帧都相对这个头来写。

同时定一个标称躯干，例如 `[80.0, 5.0, 0.0]`（升降毫米，俯仰度，旋转度）。第一版可以把整段都钉在这组数上。肩距用于缩放平移：两侧肩距是 `2 × 230.5 = 461 mm`，比例用起点处两手距离和 461 mm 来定。

## 每一帧

### 1. 组三张 4×4

对左手、右手、头各做一次：位置乘 1000；`r1…r6` 还原成 3×3；按 `mirrored-v1` 把左右夹爪的轴对齐到 Gento 的工具轴。得到 `T_left`、`T_right`、`T_head`。下标 9 和 19 的夹爪留着，这一步不用。

### 2. 变到起点头系，再放到标称躯干上

```text
T_h0_left = inverse(T_head0) @ T_left
T_h0_right = inverse(T_head0) @ T_right
T_h0_head = inverse(T_head0) @ T_head
```

把起点头系放在标称躯干对应的世界系位置上，得到 Gento 世界系里的两只手 `T_left_in_world`、`T_right_in_world`。头相对起点的转动留在 `T_h0_head` 里，用来取头的 yaw 和 pitch。

头的横滚、头的平移、人的走动，这条链没有对应关节，减掉 `T_head0` 之后就去掉了。

### 3. 定这一帧的躯干和头

臂的逆解不算这几个数。第一版躯干继续用标称值：

```python
body = [80.0, 5.0, 0.0]  # 升降 mm，腰俯仰 °，腰旋转 °
```

头的两个角从 `T_h0_head` 的转动里取：绕竖直轴的转角给头 yaw，俯仰给头 pitch。横滚丢掉。若转角已经超出脖子的范围，大的水平转角改加到 `body[2]`，剩下的留给头 yaw；腰俯仰 `body[1]` 只给一小部分，肩到俯仰轴有 433.5 mm，腰一俯仰两侧肩会一起动。

### 4. SDK：躯干正解

```python
T_left_base, T_right_base = robot.skye_body_forward_kinematics(body)
```

返回的是这一组躯干角下，左、右臂基座在世界系里的 4×4。实现是 [FXSkyeBodyKinematics.cpp](https://github.com/HengdongTech/tianji_gento_skye_sdk/blob/161d7742e055bf89f1537b9492ef49f3b6f88e10/SDK/00040701/C_SDK/Kinematics/SkyeBodyKinematics/FXSkyeBodyKinematics.cpp) 的 `OnKineLR`。

### 5. 换到各臂自己的基座

臂逆解要求目标写在这条臂的基座系里。换系和厂家示例 [example_kine_BasicKinematics_withGentoSkyeBody.py](https://github.com/HengdongTech/tianji_gento_skye_sdk/blob/161d7742e055bf89f1537b9492ef49f3b6f88e10/SDK/00040701/PYTHON_EXAMPLE/example_kine_BasicKinematics_withGentoSkyeBody.py) 相同：

```python
T_left_in_arm = robot.matrix_multiply(
    robot.invert_rigid_matrix4x4(T_left_base), T_left_in_world)
T_right_in_arm = robot.matrix_multiply(
    robot.invert_rigid_matrix4x4(T_right_base), T_right_in_world)
```

换完不要再手减 174.5 mm。174.5 mm 是基座到肩的杆长，求解器内部会用。

### 6. SDK：左臂逆解，再右臂逆解

4×4 按行拉成 16 个数，写入 `m_Input_IK_TargetTCP`。`m_Input_IK_RefJoint` 填 7 个参考角：这一段的第一帧用一个家里的姿态，之后用上一帧解出的 7 个角。`m_Input_IK_ZSPType = 0`。

```python
left = FX_InvKineSolverParams()
left.m_Input_IK_TargetTCP[:] = T_left_in_arm 按行展开的 16 个数
left.m_Input_IK_RefJoint[:] = 上一帧的左臂 7 角
left.m_Input_IK_ZSPType = 0
robot.inverse_kinematics(0, left)

right = FX_InvKineSolverParams()
right.m_Input_IK_TargetTCP[:] = T_right_in_arm 按行展开的 16 个数
right.m_Input_IK_RefJoint[:] = 上一帧的右臂 7 角
right.m_Input_IK_ZSPType = 0
robot.inverse_kinematics(1, right)
```

成功时，7 个关节角在 `m_Output_RetJoint`。入口是 [GentoRobot.inverse_kinematics](https://github.com/HengdongTech/tianji_gento_skye_sdk/blob/161d7742e055bf89f1537b9492ef49f3b6f88e10/SDK/00040701/PYTHON_SDK/GentoRobot.py#L3264)，M6 内部走到 [FX_InvKine_Pilot](https://github.com/HengdongTech/tianji_gento_skye_sdk/blob/161d7742e055bf89f1537b9492ef49f3b6f88e10/SDK/00040701/C_SDK/Kinematics/ArmKinematics/FXKinematics.cpp#L1338)。

某一帧有一条臂无解时，只在当前升降 `body[0]` 和腰旋转 `body[2]` 附近小范围改了，从第 4 步重试。仍然无解就保持上一帧的 14 个臂关节。

### 7. 拼成下发的一帧

21 维顺序与 [Gento 客户端的动作拆分](../../examples/gento/main.py#L430-L436) 一致：

```text
左臂 7，左夹爪，右臂 7，右夹爪，升降，腰 yaw，腰 pitch，头 yaw，头 pitch
```

| 位置 | 从哪来 |
|---|---|
| 左臂 7 | `inverse_kinematics(0)` 的 `m_Output_RetJoint` |
| 左夹爪 | 下标 9，按 0～1 线性映射到 Gento 开合 |
| 右臂 7 | `inverse_kinematics(1)` 的 `m_Output_RetJoint` |
| 右夹爪 | 下标 19，同样映射 |
| 升降 | `body[0]` |
| 腰 yaw | `body[2]` |
| 腰 pitch | `body[1]` |
| 头 yaw、头 pitch | 第 3 步从 `T_h0_head` 取出的两个角 |

下一帧回到第 1 步。参考关节换成刚解出的这 14 个角。躯干若仍钉死，就继续用同一组 `body`。
