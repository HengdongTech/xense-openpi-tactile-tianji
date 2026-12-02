# 推理部署说明

本文说明如何在真机上跑本仓库的 π₀ / π₀.₅ 策略，覆盖 BiARX5、BiFlexiv Rizon4 RT 和 Gento 三套客户端。命令和参数都取自当前代码（`scripts/serve_policy.py`、`examples/*/main.py`、`examples/*/README.md`）。

## 整体结构

推理分两端，中间走 WebSocket：

```
GPU 机器                                   机器人控制机
scripts/serve_policy.py  <── WebSocket ──>  examples/<robot>/main.py
（加载 checkpoint，0.0.0.0:8000）            （读传感器、发 observation、执行 action）
```

- 服务端：`scripts/serve_policy.py` 加载训练配置和 checkpoint，用 `WebsocketPolicyServer` 监听 `0.0.0.0:<port>`，默认端口 8000。这部分和上游 openpi 一致。
- 客户端：每台机器人一个 `examples/<robot>/main.py`，通过 `packages/xense-client` 里的 `WebsocketClientPolicy` 连接服务端，再用 `ActionChunkBroker`（普通分块执行）或 `RTCActionChunkBroker`（实时修正）消费动作块。

## 1. 启动策略服务端（GPU 机器）

```bash
cd ~/xense-openpi-tactile-tianji
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=<配置名> \
    --policy.dir=<checkpoint 目录>
```

- `<配置名>` 就是 YAML 文件名（不带 `.yaml`）。查找顺序：先找 `configs/<name>.yaml`（本机私有，gitignore），再找 `configs/_examples/<name>.yaml`，最后找 Python 里生成的配置。
- `<checkpoint 目录>` 指到具体步数，例如 `checkpoints/<config>/<exp>/29999`。目录里要有 `params/` 和 `assets/`（归一化统计量），推理时按训练配置做输入输出变换。
- 其他参数：
  - `--port 8000`：服务端口。
  - `--default_prompt "..."`：observation 里没带 `prompt` 时用这个。
  - `--record`：把每次推理的输入输出写到 `policy_records/`，排查问题用。

注意：`--env BI_ARX5` 虽然在 `EnvMode` 里，但 `DEFAULT_CHECKPOINT` 没有给它配默认 checkpoint，直接用 `--env BI_ARX5` 会报 `Unsupported environment mode`。BiARX5 也要用 `policy:checkpoint` 的写法。

启动后日志会打印主机名和 IP；客户端的 host 填这台机器在对应网口上的 IP。

## 2. BiARX5（双臂 ARX5，14 维关节）

### 前置条件

- 在 `lerobot-xense` 或带 `lerobot` BiARX5 集成的环境里运行，并安装客户端包：
  ```bash
  pip install -r examples/bi_arx5_real/requirements.txt
  pip install -e packages/xense-client
  ```
- CAN 总线（每次开机后执行）：
  ```bash
  sudo ip link set can1 type can bitrate 1000000
  sudo ip link set can3 type can bitrate 1000000
  sudo ip link set up can1
  sudo ip link set up can3
  ```

### 服务端配置

BiARX5 的数据配置是 `LeRobotAlohaDataConfig`。现有示例：`configs/_examples/tie_shoes_50_episodes_no_adjust_training_time_rtc_0426_h100.yaml`（训练时开了 RTC）。

### 客户端

```bash
python -m examples.bi_arx5_real.main \
    --host <GPU_IP> --port 8000 \
    --left_arm_port=can1 \
    --right_arm_port=can3 \
    --action_horizon=25 \
    --use_multithreading=true
```

常用参数（默认值见 `examples/bi_arx5_real/main.py` 的 `Args`）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--host` / `--port` | `0.0.0.0` / `8000` | 策略服务端地址 |
| `--action_horizon` | `30` | 每个动作块执行多少步（`ActionChunkBroker`） |
| `--runtime_hz` | `30` | 控制循环频率 |
| `--controller_dt` | `0.002` | 底层控制器周期（500 Hz） |
| `--dry_run` | `False` | 只打印动作，不动机器 |
| `--rtc_enabled` | `False` | 改用 `RTCActionChunkBroker` |
| `--action_queue_size_to_get_new_actions` | `20` | RTC：队列剩多少步时请求新块 |
| `--execution_horizon` | `30` | RTC：每块执行步数 |
| `--blend_steps` | `5` | RTC：新旧块交接时混合的步数 |
| `--record` | `False` | 推理同时录 LeRobot 数据集 |
| `--record_repo_id` / `--record_root` / `--task` | — | 录制数据集的名字、保存位置、任务描述 |

首次上机先跑 `--dry_run`，确认动作数值合理后再真跑。录制数据可以用 `lerobot2mcap convert` 转成 MCAP，在 Foxglove 里检查。

## 3. BiFlexiv Rizon4 RT（双臂 Flexiv，20 维 TCP + 夹爪）

### 网络

机器人 FastDDS（1 kHz）和策略推理要走两根物理网线，否则大块图像会挤占控制链路，导致 RT 循环卡顿：

| 网口 | IP | 连接 |
|---|---|---|
| 主板网口 | DHCP（192.168.142.x） | 路由器，接两台 Flexiv |
| USB-C 网卡 | `10.142.1.2/24` | 网线直连 GPU 机器（`10.142.1.1/24`） |

```bash
# 控制机
sudo ip addr add 10.142.1.2/24 dev <usb 网卡名>
# GPU 机器
sudo ip addr add 10.142.1.1/24 dev <网卡名>
ping 10.142.1.1
```

### 服务端配置

数据配置是 `LeRobotBiFlexivDataConfig`。示例有很多，如 `pi05_base_bi_flexiv_pack_6_cosmetic_bottles_lora`，以及文件名带 `rtc` 的训练时 RTC 版本，都在 `configs/_examples/` 下。

### 客户端

`--args.robot-recipe` 必填，对应 `recipes/` 下的台架配置（也可以给一个 YAML 路径）。

```bash
mamba run -n lerobot-xense python -m examples.bi_flexiv_rizon4_rt.main \
    --args.robot-recipe forward-05 \
    --args.host 10.142.1.1 \
    --args.port 8000
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--args.robot-recipe` | 必填 | 台架 recipe 名或路径 |
| `--args.host` / `--args.port` | `localhost` / `8000` | 策略服务端地址 |
| `--args.runtime-hz` | `20.0` | 推理/执行频率 |
| `--args.action-horizon` | `50` | 每个动作块的步数 |
| `--args.stiffness-ratio` | `0.2` | 笛卡尔刚度（0–1），首次上机建议 `0.1` |
| `--args.inner-control-hz` | `1000` | 1 kHz RT 循环多久取一次新指令 |
| `--args.interpolate-cmds` | `True` | 指令之间线性插值 |
| `--args.dry-run` | `False` | 只打印动作 |
| `--args.rtc-enabled` | `False` | 开 RTC，配合下面三个参数 |
| `--args.pico4-intervention` | `False` | Pico4 VR 人工接管（两侧握把同时按住接管，松开交还） |

RTC 示例：

```bash
mamba run -n lerobot-xense python -m examples.bi_flexiv_rizon4_rt.main \
    --args.robot-recipe forward-05 \
    --args.host 10.142.1.1 --args.port 8000 \
    --args.rtc-enabled \
    --args.action-queue-size-to-get-new-actions 40 \
    --args.execution-horizon 50 \
    --args.blend-steps 3
```

`--args.pico4-intervention` 和 `--args.rtc-enabled` 不能同时开，程序启动时会直接拒绝。

## 4. Gento（21 维关节，ROS 2 `/tj` 接口）

### 现状（先看这一段）

客户端 `examples/gento/main.py` 移植自 `openpi_tj_data_collector`（分支 `openpi_tj_trian_New`）的 `vla_client/openpi_client_gento.py`；服务端 `scripts/gento_serve_policy.py` 移植自同一仓库的 `scripts/serve_policy_gento_ws.py`。

客户端不在本地解码图像，而是把四宫格压缩包原样发出去：

```
{"compressed_image": {packets, format, quad_width, quad_height, image_size},
 "state": 21 维, "prompt": "..."}
```

`gento_serve_policy.py` 负责解码（JPEG/PNG/H264）并拆四宫格：左上是 `cam_high`，左下是 `cam_left_wrist`，右下是 `cam_right_wrist`，两路腕部图底部 48 行置零，再缩放到 224。普通的 `scripts/serve_policy.py` 没有这一步，Gento 不能用它。

**还缺的一样：** 本仓库没有 Gento 的训练配置（默认的 `pi05_gento_finetune`），也没有 `GentoInputs/GentoOutputs` 变换。`get_config` 找不到配置时服务端会直接报错。只放一个 YAML 不够：YAML 的 `data.type` 必须是 `registry.py` 里注册过的 DataConfig，而 `LeRobotGentoDataConfig` 和 `gento_policy.py` 本仓库都没有。要先把这两样从 `openpi_tj_data_collector` 移植过来并注册，再写 `configs/<name>.yaml`，用 `--config-name` 指定。

### 启动服务端

```bash
cd ~/xense-openpi-tactile-tianji
uv run scripts/gento_serve_policy.py \
    --checkpoint-dir <checkpoint 目录> \
    --config-name <配置名> \
    --port 8000
```

参数：`--chunk-size 30`（返回的动作块截到前 30 步），`--state-dim 21` 和 `--action-dim 21`，`--default-prompt`，`--record`，`--no-warmup`（跳过启动时用零图做的一次预热推理）。checkpoint 目录里要有 `params/` 或 `model.safetensors`。

### 机器人准备

在机器人的 ROS 2 环境里（需要 `rclpy`、`marvin_msgs`）：

```bash
ros2 service call /tj/control/clear_fault std_srvs/srv/Trigger "{}"
ros2 service call /tj/control/set_ready   std_srvs/srv/Trigger "{}"
ros2 service call /tj/control/set_mode    marvin_msgs/srv/Int "{data: 3}"
```

确认这些话题有数据：`/tj/joint_states`（19 个关节位置）、`/tj/info/gripper_feedback_L`、`/tj/info/gripper_feedback_R`、`/quad_tile/compressed_undistorted`。

### 客户端

```bash
cd ~/xense-openpi-tactile-tianji
pip install -e packages/xense-client
python -m examples.gento.main \
    --policy-host 6.6.7.1 \
    --policy-port 8000 \
    --task-prompt "uncap the pen"
```

启动流程：等第一帧观测（`--state-timeout` 20 s），然后发 1 s 保持指令，调用 `/tj/control/set_input` 置 3（Custom 输入），再用 3 s 走到预设起始姿态，最后进入推理循环。退出时把 `set_input` 置回 0。

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--policy-host` / `--policy-port` | `6.6.7.1` / `8000` | 策略服务端 |
| `--task-prompt` | `uncap the pen` | 语言指令 |
| `--action-rate` | `30` | 策略动作关键帧频率（Hz） |
| `--control-rate` | `200` | 插值后发布 ROS 指令的频率（Hz） |
| `--replan-steps` | `6` | 每个动作块执行几步后重新推理 |
| `--image-size` | `224` | 发给策略的方图边长 |
| `--disable-action-post` | 关 | 只推理不发控制指令，首次联调用 |
| `--no-set-custom-input` | — | 不切 `set_input`（手动控制输入源时用） |
| `--no-startup-pose` | — | 跳过起始姿态 |
| `--max-angular-step` | `0.12` rad | 每步关节角限幅 |
| `--max-lift-step` | `0.01` m | 每步升降限幅 |
| `--max-gripper-step` | `0.2` | 每步夹爪限幅（0..1） |
| `--cv-show-inputs` | 关 | 用 OpenCV 显示输入图像 |

state 和 action 都是 21 维，顺序如下：

| 下标 | 含义 |
|---|---|
| 0–6 | 左臂 7 关节 |
| 7 | 左夹爪（0..1） |
| 8–14 | 右臂 7 关节 |
| 15 | 右夹爪（0..1） |
| 16 | 升降 lift |
| 17, 18 | waist_yaw, waist_pitch |
| 19, 20 | head_yaw, head_pitch |

动作分别发到 `/tj/control/user/joint_cmd_A`、`joint_cmd_B`、`joint_cmd_body`、`joint_cmd_head` 和 `/tj/control/gripperValueL/R`。注意 `joint_cmd_body` 的顺序是 `[lift, waist_pitch, waist_yaw, ...]`，和 21 维向量里腰部 yaw 在前、pitch 在后相反，客户端里已经做了换序。

## 5. 上机检查清单

1. 服务端日志出现 `Creating server`，客户端能连上并打印 metadata。
2. 先跑空跑：BiARX5 用 `--dry_run`，BiFlexiv 用 `--args.dry-run`，Gento 用 `--disable-action-post`。看打印出的动作维度和数值范围是否和训练数据一致。
3. 确认图像键名、相机顺序和训练时一致。三套机器人的相机映射都在各自 policy 的 `*Inputs` 里。
4. 真跑时先调低刚度或限幅，手放在急停上。
5. 推理延迟大时，先查网络（BiFlexiv 必须分网口），再考虑开 RTC 或调小 `replan_steps` / `action_horizon`。

## 已知问题

- 本机 `scripts/check_cuda_stack.py` 报 torchcodec 加载 `libnppicc.so.12` 失败。这只影响用 torchcodec 解码视频（训练读数据）；推理服务端不解视频，一般不受影响。
- Gento 还缺训练配置和 policy 变换，见第 4 节。
