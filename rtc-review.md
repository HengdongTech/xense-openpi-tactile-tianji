# RTC 代码审查

审查日期：2026-12-02。对照提交：`bdfbd4f`。实现说明见 `rtc.md`，本文只写审查结论。

范围：

- 模型：`src/openpi/models/pi0.py`、`src/openpi/models_pytorch/pi0_pytorch.py`、`pi0_config.py`
- 服务端：`src/openpi/policies/policy.py`、`src/openpi/serving/websocket_policy_server.py`、`scripts/serve_policy.py`
- 客户端：`packages/xense-client/src/xense_client/` 下的 `rtc_action_chunk_broker.py`、`action_queue.py`、`paced_broker.py`、`websocket_client_policy.py`、`runtime/runtime.py`、`runtime/decoupled_runtime.py`
- 示例：`examples/{bi_arx5_real,bi_flexiv_rizon4_rt,bi_elite_cs66_rt,bi_rebot_b601_rt,xtac_umi_bi_flexiv_rizon4_rt}/main.py`
- 对照论文：Black et al., [Training-Time Action Conditioning for Efficient Real-Time Chunking](https://arxiv.org/abs/2512.05964)，Algorithm 1

验证方式（第二轮复核后更新）：

- 第一轮写"这台机器没有 JAX、PyTorch、lerobot 环境"，这是错的。conda 里的 `lerobot-xense` 有 JAX 0.5.3、PyTorch 2.10 和 pytest，`xense-taccap` 有带 `get_logger` 的 lerobot 分支。第二轮在这两个环境里把结论实际跑了一遍。
- 仓库自带测试：`model_test.py::test_pi05_training_time_rtc_model` 和 `policy_rtc_test.py` 共 3 个通过；`paced_broker_test.py`、`decoupled_runtime_test.py`、`runtime_test.py` 共 20 个通过（这 20 个用标准 logging 代替 `get_logger`）。
- 模型和服务端：用真实的 `Pi0`、`PI0Pytorch`、`Policy` 代码，权重是 `dummy` 尺寸的随机初始化。PyTorch 的图像嵌入换成了同宽度的张量，因为 `dummy` 配置下图像塔维度对不上。
- 客户端：真实的 `RTCActionChunkBroker`、`ActionQueue`、`PacedBroker`，后面接一个假策略代替 WebSocket；H3 另外用真实的 WebSocket 服务端和客户端跑过。
- 没有做的：没有加载真实 checkpoint，没有上真机，没有比较 JAX 和 PyTorch 在同一组权重下的数值。所以"会跳多大""对成功率影响多大"这类问题本文回答不了。

下表"依据"一栏：实测 = 在真实代码上跑出来的；模拟 = 真实客户端代码加假策略；读代码 = 只读了代码。

## 结论

模型部分基本按论文实现，采样比论文更严格。主要问题在客户端：每个 episode 开头前几步执行的是错的动作；开了 `action_hz` 后，RTC 对齐会被一层看不见的缓冲拖偏。服务端有两种部署组合会直接报错。

| 编号 | 级别 | 问题 | 依据 |
|---|---|---|---|
| H1 | 高 | warmup 后执行的前几步是第一块动作的尾部 | 模拟 |
| H2 | 中到高 | `action_hz > 0` 且动作线程卡顿后，`PacedBroker` 积压，RTC 前缀和机器人实际位置错开 | 模拟 |
| H3 | 高 | PyTorch checkpoint 或 `--record` 配 RTC 客户端，服务端每次都报 `TypeError` | 实测 |
| M1 | 中 | `reset()` 时若有推理在途，上个 episode 的结果会进入下个 episode | 模拟 |
| M2 | 中 | 客户端的冻结步数可能超出训练时见过的范围 | 读代码 |
| M3 | 低 | 服务端为换算前缀把整条输入变换（含图像缩放、分词）再跑一遍 | 实测（只测了缩放） |
| M4 | 中 | 没有测试检查前缀真的被冻住；PyTorch RTC 和客户端队列没有测试 | 读代码 |
| L1–L8 | 低 | 损失量级、取前缀的竞态、空队列时冻结零点动作、过时注释等 | 见第 3 节 |

## 1. 做对了的部分

这些按论文 Algorithm 1 逐项核对过，并在真实代码上跑过：

| 检查 | 结果 |
|---|---|
| 采样返回的前 `delay` 步与输入前缀逐位相同（JAX 和 PyTorch，π₀ 和 π₀.₅） | 全部相同 |
| `delay = 0` 时前缀被完全忽略 | 两次输出差为 0 |
| 后段随前缀变化（π₀.₅ 需先扰动参数，新建模型的 adaRMS 零初始化会把残差支路关掉） | 是 |
| RTC 损失形状 `(b, ah)`，每行为 0 的个数等于采到的 `delay` | 是 |
| RTC 损失与标准损失的比值（同一组权重，`delay` 固定为 0） | JAX 32.7，PyTorch 31.8 |
| 前缀端到端往返：绝对动作 → `Policy` → 采样 → 输出变换 → 绝对动作（Flexiv 增量、Rebot/Elite 分侧增量、XTac-UMI 相对位姿） | 最大偏差 3e-7，即 float32 舍入 |
| JIT：`None` 前缀和数组前缀各编译一次，冻结步数变化不重编译 | 是 |


- **训练损失和论文一致。** `time ~ Uniform(0,1)`，`delay ~ Uniform{0,…,max_delay-1}`，前缀用真值动作，后段照常加噪，损失只算后段。论文的时间约定是 1 为干净，openpi 是 0 为干净，本仓库按 openpi 约定统一翻过来了（前缀时间置 0），前后一致。
- **逐步时间条件。** 论文要求每个动作 token 能有不同的时间。π₀ 走 MLP，π₀.₅ 走 adaRMSNorm，两边都支持 `(b, ah)` 形状的时间，参数量不变。
- **采样比论文更严格。** 论文的 `sample_actions` 只在每步之前冻前缀，返回的前缀等于 `prefix + dt * v_t`，有小偏差。本仓库在每步更新之后再冻一次（`pi0.py:545`、`pi0_pytorch.py:687`），返回的前缀和输入逐位相同。
- **前缀在服务端换算。** 客户端发执行空间的绝对动作，服务端用当前观测的 `state` 过同一套输入变换，换回训练空间。新块输出时加回的是同一个 `state`，所以冻结区经过输出变换后能原样还原。`policy_rtc_test.py` 覆盖了 BiFlexiv 和 Rebot 两种增量掩码。
- **合并逻辑。** 按真实消耗的步数截断，和论文"推理开始后第 d 步切到新块的第 d 步"的做法一致。延迟估计取最近最大值加余量，只要真实延迟不超过估计值，衔接点就落在冻结区里，没有跳变。
- **前缀取头部。** `get_left_over(fixed_length)` 截断时保留头部、补齐时补在尾部，补的部分不会进冻结区。
- **默认参数和论文量级相当。** 论文真机用 50 Hz、`delay ∈ [0,10)`，最长 200 ms；本仓库 30 Hz、`max_delay = 10`，最长 300 ms。

## 2. 主要问题

### H1 warmup 后执行的前几步是第一块的尾部

位置：`rtc_action_chunk_broker.py:151-153`

```python
prev_chunk_left_over = self._warmup_prev_chunk[
    -self._action_queue_size_to_get_new_actions :
]
```

warmup 第二阶段用第一块的最后 20 步当前缀，冻住其中前 `default_delay` 步。这时队列是空的，合并时 `real_delay = 0`，于是这几步原样成为机器人执行的第一批动作。

模拟（`action_horizon = 50`，`default_delay = 4`，第 k 块的动作值为 `1000k + t`）：

```
call (1, None, 0)
call (2, [1030.0, 1031.0, 1032.0, 1033.0], 4)
first executed actions: [1030.0, 1031.0, 1032.0, 1033.0, 2004.0, 2005.0]
```

开机执行的是第一块的第 30 到 33 步，也就是按 30 Hz 算约 1 秒后才该到的位置，而机器人这时还停在原地。后面第二块的动作是以这 4 步为条件生成的，所以第 5 步以后是连续的，跳变只发生在第一步。这个问题每个 episode 都会出现。

直接原因是日志和实际行为不一致。第二阶段打印 `Using default_delay=4 for merge`，但 `ActionQueue.merge()` 不用传进去的估计值，只按队列下标算真实延迟，这时是 0：

```
✅ WARMUP Phase 2 complete. Latency: 50ms (JIT). Using default_delay=4 for merge. Warmup done.
RTC: Truncate at 0, estimated=4, real=0
```

各示例的 `default_delay`：BiARX5 和单臂 Flexiv 为 2，其他为 4。XTac-UMI 的前缀长度是 30，所以它执行的是第一块的第 20 到 23 步。跳多大取决于任务开头动得多快。底层控制器有没有限速能把它吃掉，没有核实。

修复有两种，都在 broker 的副本上打补丁跑过，仓库本身没改：

| 改法 | 开机后执行的前 6 步 |
|---|---|
| 现状 | `1030, 1031, 1032, 1033, 2004, 2005` |
| 取头部 `self._warmup_prev_chunk[: N]` | `1000, 1001, 1002, 1003, 2004, 2005` |
| 第二阶段的 `inference_delay` 传 0 | `2000, 2001, 2002, 2003, 2004, 2005` |

两种都行。取头部只改一行。传 0 更干净：机器人静止时本来就没有需要衔接的旧动作，而且 JIT 只看形状，冻结步数传 0 不影响预热效果。

### H2 `action_hz > 0` 时 RTC 前缀和机器人错开

位置：`paced_broker.py:159-204`、`decoupled_runtime.py:205-258`

BiFlexiv、Elite、Rebot 设置 `action_hz > 0` 时会走 `DecoupledRuntime`，并在 `RTCActionChunkBroker` 外面再套一层 `PacedBroker`：

```
RTC 队列 ──生产线程按 action_hz 取──▶ PacedBroker 队列（最多 50）──动作线程按 action_hz 取──▶ 机器人
```

RTC 把"生产线程取走的步"当作"机器人已执行的步"。两条线程频率相同，落后时都只重置节拍、不补步。动作线程一旦卡顿（比如 `apply_action` 慢了一下），PacedBroker 里就多积几步，之后不会回落。

模拟（60 Hz，动作线程在第 60、180、300 步分别卡 100、150、100 ms）：

```
executed   RTC 已取走 − 机器人已执行
   60        6
  120        4
  180       14
  240       13
  300       19
  360       18
  420       18
```

三次小卡顿之后，RTC 认为已经执行、机器人实际还没执行的动作有 18 步，60 Hz 下约 300 ms。上限是 `paced_queue_size`（默认 50）。

上面这组数是用计数器代替 RTC broker 得到的。第二轮换成真实的 `RTCActionChunkBroker`（假策略延迟 100 ms）重跑，结果一致，并顺带检验了缓解办法：

| `paced_queue_size` | 每 60 步的错开量 | 480 步总用时 | 取动作等待 p99 |
|---|---|---|---|
| 50（默认） | 6, 5, 14, 13, 19, 18, 18, 18 | 8.30 s | 0.0 ms |
| 2 | 3, 2, 3, 2, 3, 2, 2, 2 | 8.30 s | 0.2 ms |
| 1 | 2, 1, 2, 1, 2, 1, 1, 1 | 8.30 s | 0.0 ms |
| 50，动作线程不卡顿 | 全程 0 | 8.00 s | 0.2 ms |

两点要说清楚：

- 动作线程不卡顿时错开量是 0。这个问题只在 `apply_action` 或订阅者（比如录制）偶尔超过一个周期之后才出现，出现后不会自己恢复。真机上动作线程多久卡一次，没有测。
- 它不会让机器人执行"错的动作"，队列里的动作仍是连续的。它造成的是一段延迟估计看不到的隐藏延迟，以及前缀和观测对不上。对任务成功率影响多大，没有真机数据，所以级别写成"中到高"。

后果：

- 队列层面的衔接仍然连续，不会因此跳变。
- 模型假设前缀第一步就是观测之后紧接着要执行的动作，现在它其实在观测之后 18 步。前缀和当前状态之间的距离变大，这是训练时没见过的条件。
- 这段积压不进 RTC 的延迟估计，`RTC: Truncate … real=…` 日志也看不出来，等于多了一段隐藏延迟，反应变慢。

修复（任选其一）：

- 开 RTC 时把 `paced_queue_size` 设成 1 或 2，让生产线程被背压卡住，RTC 队列只在机器人真的执行时才前进。
- 或者改成动作线程执行完后通知 RTC，用执行计数代替取出计数。

### H3 两种服务端组合会每次报 `TypeError`

**PyTorch checkpoint。** broker 每次请求都带 `execution_horizon`（`rtc_action_chunk_broker.py:214-218`）。`Policy.infer` 不做过滤，把所有参数原样交给采样函数（`policy.py:125-145`）。JAX 的两个采样函数都有 `**kwargs`，PyTorch 的两个都没有。在真实的 `Policy` 加 `PI0Pytorch` 上实测：

```
enable_training_time_rtc=True : TypeError: PI0Pytorch.training_time_rtc_sample_actions() got an unexpected keyword argument 'execution_horizon'
enable_training_time_rtc=False: TypeError: PI0Pytorch.sample_actions() got an unexpected keyword argument 'prev_chunk_left_over'
```

第二行是第一轮没写到的：没开训练时 RTC 的 PyTorch checkpoint 连前缀参数都不收。JAX 在同样情况下是静默忽略（见 L7）。

**`serve_policy.py --record`。** 这个选项把策略包进 `PolicyRecorder`（`serve_policy.py:109-110`），而 `PolicyRecorder.infer(self, obs)`（`policy.py:195`）不收任何关键字参数。不论 JAX 还是 PyTorch，只要客户端开了 RTC，就会抛 `TypeError`。

两种情况的表现一样。用真实的 `WebsocketPolicyServer`、`PolicyRecorder`、`WebsocketClientPolicy` 和 RTC broker 跑了 3 秒，客户端日志是：

```
x1 : Error in RTC background thread: Error in inference server: … TypeError: PolicyRecorder.infer() got an unexpected keyword argument 'prev_chunk_left_over'
x29: Error in RTC background thread: received 1011 (internal error) Internal server error. …
```

真正的原因只出现一次，之后服务端已经断开连接，客户端每 0.1 秒重试一次，全是 1011，不会重连。`warmup()` 等满 120 秒后报的是 "Is the policy server running?"，容易误判成网络问题。

修复：`Policy.infer` 只把采样函数认识的参数传下去（或者 PyTorch 两个采样函数加 `**kwargs`）；`PolicyRecorder.infer` 加 `**kwargs` 并透传。

## 3. 次要问题

### M1 `reset()` 时推理在途，旧结果进入新 episode

位置：`rtc_action_chunk_broker.py:410-424`、`264-274`

`reset()` 清空队列、把 warmup 状态改回初始，但不管后台线程正在进行的请求。这个请求回来时，`_warmup_done` 为假、`_warmup_prev_chunk` 为空，它就被当成新 episode 的 warmup 第一阶段结果存下来。

模拟（推理 300 ms，在请求进行中调用 `reset()`，再对 episode 2 做 warmup）：

```
episode 2 first actions: [1030.0, 1031.0, 1032.0, 1033.0, 2004.0, 2005.0]
```

episode 2 执行的前 4 步来自 episode 1 最后一次观测。这和 H1 叠加：即使修好 H1，冻住的头部也仍然来自上一个 episode。

实际发生的概率不高：两种 runtime 都先调 `environment.reset()`（真机回零位要几秒）再调 `agent.reset()`，在途请求通常已经回来了。dry run 或回零很快的环境更容易碰到。

修复：给每次请求带上 episode 编号，`reset()` 时编号加一，回来的结果编号不符就丢弃。

### M2 冻结步数可能超出训练范围

训练时 `delay` 最大是 `max_delay - 1 = 9`。客户端估计值是最近 10 次真实延迟的最大值加 `delay_margin`（2），所以真实延迟到 8 步时估计值就是 10，超出训练范围，并且接下来 10 次推理都会用这个值。

8 步对应的往返时间取决于取动作的频率：

| 取动作频率 | 超出训练范围所需的往返时间 |
|---|---|
| 30 Hz | 约 267 ms 以上 |
| 60 Hz（`action_hz = 60`） | 约 133 ms 以上 |

第一轮写"网络抖一下就会超过"，对 30 Hz 说重了：要一次 267 ms 以上的往返才会触发。60 Hz 下 133 ms 就够，论文报告的端到端延迟是 108 ms，所以 60 Hz 时很可能经常超过。本仓库模型在实际部署里的往返时间没有测。冻结步数超出训练范围后模型表现如何，也没有测。

论文也指出训练时 RTC 需要按预期延迟选延迟分布。修复：服务端在 metadata 里带上 `max_delay`，客户端把估计值钳到 `max_delay - 1` 以内；如果经常被钳住，说明该加大训练时的 `max_delay`。

### M3 前缀换算重跑整条输入变换

位置：`policy.py:93-100`

为了换算 `prev_chunk_left_over`，服务端把整份观测拷一份，连同图像和 prompt 一起再过一遍输入变换。真正需要的只有动作相关的几步（`DeltaActions`、`Normalize`、补维），图像缩放和分词是白做的。

在这台机器上测了图像缩放这一步（三路相机缩到 224×224）：480×640 的图每次多 2.5 ms，720×1280 多 5.7 ms。分词没测。相对一次推理的时间，这点开销不大，所以从"中"降为"低"。

### M4 测试缺口

- `model_test.py::test_pi05_training_time_rtc_model` 只检查损失和动作的形状，没有断言返回动作的前 `delay` 步等于前缀。`policy_rtc_test.py` 检查了送进采样函数的前缀数值，但没有检查经过输出变换后能否还原。这两项第二轮手工跑过，都成立，只是没有固化成测试。
- PyTorch 的 RTC 损失和采样没有测试。H3 的第一种情况就是这么漏掉的。
- `ActionQueue` 和 `RTCActionChunkBroker` 没有测试。H1 和 M1 用几十行假策略就能复现，适合直接写成回归测试。
- `paced_broker_test.py` 测了生产线程限速，没测积压。

### L1 损失量级

`_compute_loss_training_time_rtc` 对动作维求和、除以 0 或 1，得到 `(b, ah)`；训练脚本再对所有位置求平均。

- 对动作维求和是照论文 Algorithm 1 写的（论文是 `sum(loss * mask) / sum(mask)`，`mask` 形状为 `(b, ah, 1)`），所以 RTC 损失大约是 openpi 标准损失（对动作维取平均）的 32 倍。日志里的 loss 不能和不开 RTC 的实验直接比；全局梯度裁剪（`clip_gradient_norm = 1.0`）也会更早触发。
- 论文除以后段位置数，本仓库除以全部位置数，差一个约 0.9 的系数（平均延迟 4.5、`ah = 50`），对每个后段位置的相对权重没有影响。
- docstring 说"已按有效后段位置数相除"（`pi0_pytorch.py:447-450`），和代码不符。

这一条不影响正确性，对训练效果的影响没测过。

### L2 取前缀和记下标之间有竞态

`action_index_before_inference` 在 `rtc_action_chunk_broker.py:129` 记下，`get_left_over()` 在第 189 行才取。如果控制循环恰好在这两行之间取走一步，前缀就从下一步开始，而截断仍按旧下标算，结果会跳过一个动作。两行之间只有几次日志调用，30 Hz 下概率很低。修复：在同一把锁里同时取下标和前缀。

同类问题：`real_delay_before_merge`（第 299 行）在锁外算，`merge()` 在锁内又算一次，两者可能差一步。前者只用于延迟估计和日志。

### L3 写死的回退值

`rtc_action_chunk_broker.py:313-322`：真实延迟为 0、时间换算超过 10 步时，下一次的延迟写死为 4，没有用 `default_delay`。

### L4 `delta_state_dim` 已无作用，几处注释过时

- broker 的 `delta_state_dim` 只存下来不用（第 78-81 行），前缀换算已经全在服务端。`examples/bi_flexiv_rizon4_rt/main.py:405-412` 和 `action_queue.py:205-215` 的注释仍按旧做法写，`diff-vs-openpi.md` 第 66、101 行也是旧说法。
- `pi0.py:465-471` 说假前缀长度 20 是为了避免重编译。实际上第一次传的是 `None`，第二次传的是数组，pytree 结构不同，无论长度多少都会各编译一次，这也是 broker 要做两阶段 warmup 的原因。假前缀的长度不影响什么。
- `pi0.py:554-558` 说"没有循环后的再冻结"，但循环里每步更新之后都会再冻一次，这段注释过时了，诊断值应当总是 0。
- `pi0_config.py:38` 注释写 330 ms，实际最大延迟是 9 步，即 300 ms。

### L5 客户端改写共享的观测

`WebsocketClientPolicy.infer` 直接往 `obs` 里加 `__rtc_kwargs__`（`websocket_client_policy.py:55-56`）。这个字典和 runtime 交给订阅者的观测是同一个对象。现在 BiARX5 的录制器只取固定字段，不受影响；以后有订阅者遍历所有键时，会录进前缀数组。修复：先拷一份浅副本再加键。

### L6 混合 6D 旋转

`blend_steps > 0` 时，`ActionQueue` 对所有维度线性混合，包括 BiFlexiv、Elite、Rebot 的 6D 旋转。线性混合出来的 6D 向量不再正交。这几个示例默认 `blend_steps = 0`，只有手动打开时才有影响。下发前有没有做正交化，没有核实。

### L7 没开训练时 RTC 的 checkpoint 也能配 RTC 客户端

JAX 的 `sample_actions` 收下前缀但不用，客户端照常工作，没有任何提示，只是衔接处会跳。可以在服务端 metadata 里带上 `enable_training_time_rtc`，客户端开 RTC 时检查并警告。现在只能看客户端 `RTC Prefix Freeze Check` 的数值是否明显大于 0 来判断。

### L8 队列已空时发起请求，会冻结"零点动作"

位置：`rtc_action_chunk_broker.py:178-185`

```python
current_qsize = self._action_queue.qsize()
if current_qsize > 0:
    estimated_delay_steps = min(estimated_delay_steps, current_qsize)
```

注释说冻结步数不能超过队列剩余步数，否则会把补的零当前缀冻住。但队列为 0 时这个钳制被跳过了，前缀长度是 0，冻结步数却还是"最近最大值加余量"。

模拟（第 3 次请求卡 1 秒后失败，队列在这期间耗尽，随后重试）：

```
requests (k, prefix shape, delay): [(1, None, 4), (2, (20, 1), 4), (3, (20, 1), 6), (4, (0, 1), 6)]
executed 44..61: [2044, 2045, …, 2049, 0, 0, 0, 0, 0, 0, 4006, 4007, …]
```

服务端这一侧也实测了：真实的 `Policy` 和模型收到空前缀加 `inference_delay = 6` 时，返回的前 6 步是同一个值，等于"归一化空间的零点反归一化，再加当前状态"。机器人会先执行 6 步这个与任务无关的动作。空前缀的形状是新的，JAX 还会在这时重编译一次（dummy 模型上约 2.6 秒）。

触发条件比较窄：要有一次请求失败，失败期间队列耗尽，而且连接还能用。现在服务端一报错就断开连接、客户端不重连（见 H3），所以服务端错误走不到这里。客户端自己抛的异常可以走到，例如 `XtacUmiPolicyAdapter` 在观测里缺腕部相机时抛 `ValueError`。以后如果加了重连，这条路径会更容易触发。

修复：队列为空时把冻结步数置 0，并且不发空前缀（传 `None` 或保持固定长度）。

## 4. 建议的处理顺序

1. H1：改一行，每个 episode 都受影响。两种改法都验证过。
2. H3：`Policy.infer` 过滤参数，`PolicyRecorder.infer` 透传参数。
3. H2：开 RTC 且 `action_hz > 0` 时，先把 `paced_queue_size` 改成 1 或 2（验证过，不拖慢节拍）；长期改成按执行计数。
4. M4：把附录里的脚本改写成测试。
5. M1、M2、L2、L8：episode 编号、钳住延迟、在同一把锁里取下标和前缀、空队列时冻结步数置 0。
6. 其余注释和文档顺手改。

## 附：验证脚本

脚本都在 `/tmp/rtc_sim/`，是临时文件，没有进仓库，重启后会丢。仓库代码没有改动。

模型和服务端（`lerobot-xense` 环境，`PYTHONPATH` 指向本仓库的 `src` 和 `packages/xense-client/src`）：

- `verify_jax.py`：JAX 采样的前缀逐位相同、损失形状与比值、JIT 重编译次数。
- `verify_pi05_dep.py`：π₀.₅ 后段对前缀的依赖（新建模型与扰动参数后对比）。
- `verify_torch.py`：H3，`Policy` 加 `PI0Pytorch` 和 `PolicyRecorder` 收到 RTC 参数时的报错。
- `verify_torch2.py`：PyTorch 的 RTC 损失和采样。
- `verify_roundtrip.py`：前缀经 `Policy` 端到端往返，三类动作变换。
- `empty_server.py`：L8 的服务端一侧。
- `ws_record.py`：H3，真实 WebSocket 服务端加 `--record` 的包装。
- `m3_cost.py`：M3，图像缩放的额外耗时。

客户端（`xense-taccap` 环境，真实的 Xense logger）：

- `real_sim.py`：H1。假策略按模型的方式冻结 `prev_chunk_left_over[:delay]`。
- `h1_variants.py`：H1 的两种改法，跑在 `patched_head/`、`patched_delay0/` 两份打了补丁的副本上。
- `real_paced.py`：H2，内层用计数器。
- `h2_real.py`：H2，内层用真实的 `RTCActionChunkBroker`，对比三种 `paced_queue_size`。
- `real_reset_race.py`：M1。推理 300 ms，在请求进行中调用 `reset()`。
- `empty_queue.py`：L8 的客户端一侧。
- `stubplugin.py`：让 `lerobot-xense` 环境能跑客户端自带的 pytest（用标准 logging 代替 `get_logger`）。
