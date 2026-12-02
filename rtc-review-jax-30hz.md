# RTC 审查结论（JAX checkpoint，30 Hz）

日期：2026-12-02。对照提交：`bdfbd4f`。

本文是 `rtc-review.md` 按实际部署条件筛选后的版本。部署条件：服务端加载 JAX checkpoint，控制和取动作都是 30 Hz。PyTorch 相关的问题不在本文范围内。实现说明见 `rtc.md`，完整的审查和验证记录见 `rtc-review.md`。

## 结论

模型侧的 RTC 实现是对的，不需要改。在这个部署条件下，一定会遇到的问题只有一个：开了 RTC 后，每个 episode 开头会跳一下。其余问题要么取决于启动参数，要么触发概率很低。

如果跑的是 Gento 客户端，RTC 目前根本没有启用，下面的客户端问题都不适用，见第 4 节。

仓库代码没有改动，下面的修法都还没做。

## 1. 模型侧：正确

训练损失、采样、服务端的前缀换算都按论文（[Training-Time Action Conditioning for Efficient Real-Time Chunking](https://arxiv.org/abs/2512.05964)，Algorithm 1）实现，并在真实代码上跑过，权重是小尺寸的随机初始化。

| 检查 | 结果 |
|---|---|
| 仓库自带的 RTC 测试（`model_test.py` 的 RTC 用例、`policy_rtc_test.py`） | 3 个通过 |
| 采样返回的前 `inference_delay` 步与输入前缀逐位相同（π₀ 和 π₀.₅） | 相同 |
| `inference_delay = 0` 时前缀被完全忽略 | 是 |
| 损失只算后段，每行为 0 的个数等于采到的延迟 | 是 |
| 前缀端到端往返：绝对动作经 `Policy`、采样、输出变换后原样回来（Flexiv 增量、Rebot/Elite 分侧增量、XTac-UMI 相对位姿） | 最大偏差 3e-7，即 float32 舍入 |

有一点要知道，但不是 bug：开了训练时 RTC 后，日志里的 loss 大约是不开时的 32 倍（实测 32.7）。原因是照论文写法对动作维求和，而标准损失是取平均。所以开和不开 RTC 的 loss 曲线不能直接比。

## 2. 一定会遇到的问题

### 每个 episode 开头跳一下

条件：客户端开了 `--rtc-enabled`。

位置：`packages/xense-client/src/xense_client/rtc_action_chunk_broker.py:151-153`

warmup 分两阶段。第二阶段把第一块动作的最后 20 步当作前缀，冻住其中前 `default_delay` 步。这时队列是空的，合并按 0 步截断，于是冻住的这几步成为机器人最先执行的动作。

用真实的 broker 加一个假策略跑出来的结果（第 k 块的动作值记为 `1000k + t`，`default_delay = 4`）：

```
✅ WARMUP Phase 2 complete. Latency: 50ms (JIT). Using default_delay=4 for merge. Warmup done.
RTC: Truncate at 0, estimated=4, real=0
first executed actions: [1030.0, 1031.0, 1032.0, 1033.0, 2004.0, 2005.0]
```

开机最先执行的是第一块的第 30 到 33 步。按 30 Hz 算，那是约 1 秒后才该到的位置，而机器人这时还停在原地。第 5 步起是连续的，跳变只发生在第一步，每个 episode 都会出现。

`default_delay` 在 BiARX5 和单臂 Flexiv 上是 2，其他示例是 4。XTac-UMI 的前缀长度是 30，所以它执行的是第 20 到 23 步。

跳多大取决于任务开头动得多快，没有在真机上量过。底层控制器的限速能不能把它吃掉，也没有核实。

修法有两种，都在 broker 的副本上打补丁试过：

| 改法 | 开机后执行的前 6 步 |
|---|---|
| 现状 | `1030, 1031, 1032, 1033, 2004, 2005` |
| 第二阶段的 `inference_delay` 传 0（推荐） | `2000, 2001, 2002, 2003, 2004, 2005` |
| 取头部 `self._warmup_prev_chunk[:N]` | `1000, 1001, 1002, 1003, 2004, 2005` |

推荐传 0：机器人静止时没有需要衔接的旧动作，而且 JIT 只看形状，冻结步数传 0 不影响预热效果。

## 3. 取决于启动参数的问题

### 3.1 `--action-hz` 大于 0 时的隐藏延迟

条件：BiFlexiv、Elite、Rebot 的示例里把 `--action-hz` 设成大于 0 的值。默认是 0，这时走同步的 `Runtime`，没有这个问题。注意显式写 `--action-hz 30` 也会进入拆线程模式，问题仍在。

拆线程模式下，`RTCActionChunkBroker` 外面多套一层 `PacedBroker`（默认缓冲 50 步）。RTC 把"被取走的动作"当作"已执行的动作"。动作线程一旦卡顿，缓冲里就积压几步，之后不会回落，延迟估计也看不到这段积压。

用真实的 RTC broker 和 `PacedBroker` 跑出来的结果（60 Hz，动作线程卡三次：100、150、100 ms）：

| `paced_queue_size` | 每 60 步的错开量 |
|---|---|
| 50（默认） | 6, 5, 14, 13, 19, 18, 18, 18 |
| 2 | 3, 2, 3, 2, 3, 2, 2, 2 |
| 1 | 2, 1, 2, 1, 2, 1, 1, 1 |
| 50，动作线程不卡顿 | 全程 0 |

这组数是在 60 Hz 下跑的，30 Hz 没有单独跑。机制与频率无关：每卡顿一个周期就多积压一步，所以 30 Hz 下同样的卡顿积压的步数约为一半，对应的时间相同。

它不会让机器人执行错的动作，队列里的动作仍然连续。造成的是一段看不见的延迟，以及前缀和观测对不上。真机上动作线程多久卡一次、对成功率影响多大，没有数据。

做法：不需要拆线程时不要设 `--action-hz`。要设的话，开 RTC 时把 `paced_queue_size` 设成 1 或 2，模拟里总用时没有变慢。

### 3.2 `serve_policy.py --record` 配 RTC 客户端会报错

条件：服务端加了 `--record`，客户端开了 RTC。与 JAX 还是 PyTorch 无关。

`--record` 把策略包进 `PolicyRecorder`，它的 `infer(self, obs)` 不接受 RTC 参数。用真实的 WebSocket 服务端和客户端跑了 3 秒，客户端日志是：

```
x1 : Error in RTC background thread: Error in inference server: … TypeError: PolicyRecorder.infer() got an unexpected keyword argument 'prev_chunk_left_over'
x29: Error in RTC background thread: received 1011 (internal error) Internal server error. …
```

真正的原因只出现一次，之后服务端已经断开连接，客户端每 0.1 秒重试一次，不会重连。等满 120 秒后报的是 "Is the policy server running?"，容易误判成网络问题。

做法：开 RTC 时不要加 `--record`。要修的话，让 `PolicyRecorder.infer` 接受并透传额外参数。

### 3.3 checkpoint 没开训练时 RTC 时，前缀被静默忽略

条件：客户端开了 `--rtc-enabled`，但 checkpoint 的训练配置里 `enable_training_time_rtc` 是 `false`。

JAX 的 `sample_actions` 收下前缀但不用，不报错也不警告。客户端照常按延迟截断，衔接处会跳。

判断方法：

- 服务端启动日志里要有 `Using training_time_rtc_sample_actions for inference`。没有这行，说明 checkpoint 没开训练时 RTC。
- 客户端日志 `RTC Prefix Freeze Check` 的 `max` 应接近 0。明显大于 0 说明前缀没被冻住。

## 4. Gento 客户端：RTC 目前没有启用

`examples/gento/main.py` 没有用 `RTCActionChunkBroker`。它是同步方式：每次请求一块动作，取前 6 步（`--replan-steps`），按 30 Hz 的关键帧插值到 200 Hz 下发，推理期间不衔接上一块。

`xense-openpi` 里的 `pi05_gento.yaml` 没有写 `enable_training_time_rtc`，默认是关的。本仓库的 `scripts/gento_serve_policy.py` 按配置名加载策略，把动作块截到 `chunk_size`（默认 30）步，也没有处理 RTC 参数。

所以 Gento 这条链路现在训练和推理都没有用到 RTC，第 2、3 节的问题都碰不到。要给 Gento 用上 RTC，需要做三件事：

1. 训练配置里打开 `enable_training_time_rtc`，重新训练。
2. Gento 客户端接上 `RTCActionChunkBroker`，或者自己实现"推理期间继续执行上一块、新块回来后按延迟衔接"。
3. `gento_serve_policy.py` 把客户端发来的 `prev_chunk_left_over` 和 `inference_delay` 传给策略。

## 5. 概率低的问题

- **`reset()` 时有推理正在进行，结果会被带进下个 episode。** 模拟里复现了：episode 2 开头执行的 4 步来自 episode 1 最后一次观测。真机回零位要几秒，进行中的请求通常已经返回，所以实际碰到的概率不高。
- **队列耗尽后发起请求，会冻结几步与任务无关的动作。** 队列为 0 时冻结步数没有被钳到 0，机器人会先执行几步"归一化零点加当前状态"的动作。要有一次请求失败、失败期间队列耗尽、并且连接还能用，才会触发。
- **冻结步数超出训练范围。** 训练时最多冻 9 步。30 Hz 下要一次约 267 ms 以上的往返才会让客户端的估计值超过 9，正常情况下不会碰到。实际部署的往返时间没有测过。

## 6. 没有验证的部分

- 没有加载真实 checkpoint，没有上真机。开头那一跳有多大、隐藏延迟对成功率影响多大，都没有数据。
- 客户端的问题是用真实的客户端代码加假策略跑出来的，没有接真实的机器人环境。
- 验证脚本在 `/tmp/rtc_sim/`，不在仓库里，重启后会丢。清单见 `rtc-review.md` 附录。

## 7. 建议

1. 开 RTC 的话，先修 warmup：第二阶段的 `inference_delay` 传 0。改动只有一行。
2. 开 RTC 时不加 `--record`，不设 `--action-hz`。
3. 每次换 checkpoint，先看服务端启动日志确认训练时 RTC 真的开着。
4. 把验证脚本改写成仓库里的回归测试，至少覆盖 warmup 开头的动作和"返回的前缀等于输入前缀"。
