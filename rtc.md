# RTC 实现说明：训练时与推理时

对照提交：`bdfbd4f`（2026-12-02）。本文按当前代码逐段写成，引用的行号以这个提交为准。

RTC 是 Real-Time Chunking：模型还在算下一块动作时，机器人继续执行上一块。等新块回来，它的开头必须和机器人这段时间已经执行掉的动作对得上，否则衔接处会跳。本仓库把这件事拆成两层：

| 层 | 文件 | 负责什么 |
|---|---|---|
| 模型：训练时 RTC | `src/openpi/models/pi0.py`、`src/openpi/models_pytorch/pi0_pytorch.py` | 训练时随机冻结动作块开头若干步，让模型学会"前缀已定、只补后半段" |
| 模型：RTC 采样 | 同上，`training_time_rtc_sample_actions` | 推理时把客户端传来的前缀冻住，只对后半段去噪 |
| 服务端 | `src/openpi/policies/policy.py`、`src/openpi/serving/websocket_policy_server.py` | 选采样函数；把客户端发来的前缀换算回模型的训练空间 |
| 客户端 | `packages/xense-client/src/xense_client/rtc_action_chunk_broker.py`、`action_queue.py` | 后台线程异步要块、估计延迟、新旧块拼接 |

本仓库没有 Physical Intelligence 第一篇 RTC 论文里的推理时引导（用伪逆或向量-雅可比积做软约束 inpainting）。仓库里的"推理时 RTC"是硬冻结前缀，前提是 checkpoint 用 `enable_training_time_rtc: true` 训练过。代码里注释写的 "RTC guidance" 指的就是这个前缀冻结。

## 1. 配置

两个字段在 `Pi0Config`（`src/openpi/models/pi0_config.py:36-38`）：

```python
# training-time RTC config
enable_training_time_rtc: bool = False
max_delay: int = 10  # steps 330ms @ 30fps
```

YAML 里写在 `model:` 下：

```yaml
model:
  pi05: true
  enable_training_time_rtc: true
  max_delay: 10
```

`max_delay` 是训练时延迟的上界，不含本身：实际采样 `delay ∈ {0, 1, …, max_delay-1}`，默认 0 到 9 步。在 30 fps 的数据上，9 步约 300 ms。

`configs/_examples/` 里开了这项的有 BiFlexiv 的大部分任务、BiRebot B601 抓放、Dobot Nova5、BiARX5 系鞋带（`tie_shoes_*_training_time_rtc_*`）。没开的有 Elite 鸡蛋托盘、Tron2、XTac-UMI G1 清盘子、Flexiv 叠圆柱和缠胶带。所有示例都没改 `max_delay`，用的是默认值 10。

这个开关同时决定训练损失和推理采样函数，所以训练和部署必须用同一份配置。

## 2. 训练时 RTC：损失

入口在 `Pi0.compute_loss`（`pi0.py:238-253`）：开关关着走 `_compute_loss_standard`，开着走 `_compute_loss_training_time_rtc`。PyTorch 的 `PI0Pytorch.forward`（`pi0_pytorch.py:343-357`）做同样的分发。

一个 batch 里每条样本的处理（`pi0.py:287-335`）：

1. 采一个流匹配时间 `time ~ Uniform(0, 1)`，和一个整数延迟 `delay ~ Uniform{0, …, max_delay-1}`。
2. 前缀掩码 `action_prefix_mask[b, t] = t < delay[b]`。
3. 每个动作步有自己的时间：前缀位置记 0（干净动作），后面的位置用 `time`。

   ```python
   time_masked = jnp.where(action_prefix_mask, 0.0, time[:, None])          # (b, ah)
   x_t = time_masked[:, :, None] * noise + (1 - time_masked[:, :, None]) * actions
   u_t = noise - actions
   ```

   所以前缀位置的输入就是真值动作，后面的位置是加噪的动作。
4. 前向和标准损失一样，只是 `embed_suffix` 收到的时间是 `(b, ah)` 而不是 `(b,)`。
5. 损失只算后段：

   ```python
   loss = (v_t - u_t) ** 2                                                  # (b, ah, ad)
   action_postfix_mask = jnp.logical_not(action_prefix_mask)[:, :, None]   # (b, ah, 1)
   loss = jnp.sum(loss * action_postfix_mask, axis=-1) / (jnp.sum(action_postfix_mask, axis=-1) + 1e-8)
   ```

和标准损失相比有三处不同：

| | 标准 | 训练时 RTC |
|---|---|---|
| 时间分布 | `Beta(1.5, 1) * 0.999 + 0.001` | `Uniform(0, 1)` |
| 时间形状 | 每条样本一个 `(b,)` | 每个动作步一个 `(b, ah)`，前缀为 0 |
| 损失范围 | 全部动作步 | 只有 `t >= delay` 的步 |

### 逐步时间怎么进模型

`embed_suffix`（`pi0.py:173-235`）接受 `(b,)` 或 `(b, ah)` 两种时间，形状不对会直接报错。

- π₀：时间编码和动作 token 拼起来过 MLP。逐步时间时，时间编码已经是 `(b, ah, emb)`，不再沿序列复制。
- π₀.₅：时间过 `time_mlp` 后作为 adaRMSNorm 的条件。逐步时间时条件是 `(b, ah, emb)`，每个动作 token 用自己的缩放和偏移。JAX 的 `adarms_cond` 类型上接受 `b _t _d`（`src/openpi/models/gemma.py:404`）。PyTorch 在 `src/openpi/models_pytorch/transformers_compat/gemma.py:79-87` 处理两种形状的广播。

### PyTorch 版

`_compute_loss_training_time_rtc`（`pi0_pytorch.py:439-492`）逐行对应 JAX 版：同样的 `Uniform(0,1)` 时间、`torch.randint(0, max_delay)` 延迟、前缀时间置 0、只算后段损失。`forward` 的 `time` 参数在 RTC 分支里不用，`scripts/train_pytorch.py` 本来也只传 `observation` 和 `actions`。

## 3. 推理时 RTC：模型采样

### 选哪个采样函数

`Policy.__init__`（`policy.py:57-78`）：模型上 `_enable_training_time_rtc` 为真，就用 `training_time_rtc_sample_actions`，否则用原来的 `sample_actions`。JAX 版会过 `module_jit`，PyTorch 版直接调。

### `training_time_rtc_sample_actions`

JAX 在 `pi0.py:437-560`，PyTorch 在 `pi0_pytorch.py:583-687`。参数里多了两个：

- `prev_chunk_left_over`：上一块还没执行的动作，形状 `(b, remaining_len, ad)`，已经在模型的训练空间里（见第 4 节）。
- `inference_delay`：这次要冻结几步，标量或 `(b,)`。

流程：

1. 第一次推理时 `prev_chunk_left_over` 是 `None`，用一块全零的假前缀，`inference_delay` 置 0，相当于不冻结。JAX 代码注释说假前缀长度写死为 20 是为了避免重编译，但传 `None` 和传数组的 pytree 结构不同，JIT 无论如何都会各编译一次。这正是客户端要做两阶段 warmup 的原因（见第 5 节）。
2. `inference_delay` 为 `None` 时记警告，按 0 处理。
3. 前缀补零或截断到 `action_horizon`，再按 `t < inference_delay` 生成掩码。补的零都在掩码外面，不起作用。
4. 先算一次图像和语言的 KV cache，和标准采样一样。
5. 每个去噪步：

   ```python
   x_t = jnp.where(action_prefix_mask[:, :, None], action_prefix, x_t)   # 先把前缀冻回去
   time_masked = jnp.where(action_prefix_mask, 0.0, time)                # 前缀时间为 0
   ... v_t = 模型(x_t, time_masked) ...
   x_t = jnp.where(action_prefix_mask[:, :, None], action_prefix, x_t + dt * v_t)  # 更新后再冻一次
   ```

   这和训练时的输入分布一致：前缀永远是干净动作、时间为 0，只有后段从噪声走到 `t = 0`。默认 10 步欧拉积分。
6. JAX 版循环结束后用 `jax.debug.print` 打一行 `RTC sampler prefix diagnostics`，报告 `max|x0 - prefix|`。因为每步更新后都会再冻一次，这个值应当是 0。PyTorch 版不打这行，在返回前再冻一次前缀。

没开 `enable_training_time_rtc` 的 checkpoint 走 `sample_actions`，整块一起去噪，客户端传来的前缀会被忽略（JAX 版 `sample_actions` 用 `**kwargs` 收下但不用）。

## 4. 服务端：前缀换回训练空间

### 参数怎么传过来

客户端 `WebsocketClientPolicy.infer(obs, **kwargs)` 把 RTC 参数塞进 `obs["__rtc_kwargs__"]`。服务端 `websocket_policy_server.py:63-69` 取出来，调用 `policy.infer(obs, **rtc_kwargs)`。broker 每次发三个参数：`prev_chunk_left_over`、`inference_delay`、`execution_horizon`。

### 前缀的空间

客户端手里的动作是输出变换之后的，也就是发给机器人的绝对动作。模型要的前缀在训练空间里：可能是相对当前状态的增量，并且归一化过、补齐到 32 维。

`Policy.infer`（`policy.py:88-100`）的做法是：拷一份当前观测，把 `prev_chunk_left_over` 放进 `actions` 字段，过一遍和训练时相同的输入变换（`DeltaActions`、`Normalize`、补维等），再把变换后的 `actions` 作为前缀交给采样函数（`policy.py:143-144`）。增量用的是这次观测的 `state`，和新块输出时加回去的 `state` 是同一个，所以冻住的前缀经过输出变换后能原样还原成客户端发来的绝对动作。

这里先拷一份可写数组，因为 msgpack 解出来的数组可能只读，而 `DeltaActions` 会原地改。

`src/openpi/policies/policy_rtc_test.py` 检查这一步：BiFlexiv（前 18 维增量）和 Rebot B601（每侧 9 维增量）两种掩码下，前缀都按当前状态做增量并归一化。

## 5. 客户端：`RTCActionChunkBroker` 与 `ActionQueue`

### 结构

`RTCActionChunkBroker` 包在 `WebsocketClientPolicy` 外面：

- 控制循环每个 tick 调 `infer(obs)`。它只做两件事：把 `obs` 存成最新观测，从队列里取一步动作返回。
- 后台线程 `_get_actions_loop` 看到队列剩余步数 `<= action_queue_size_to_get_new_actions`（默认 20），就拿最新观测去服务端要一块新的。

`ActionQueue` 有两条数组：`original_queue` 用来取前缀，`queue` 发给机器人。现在服务端负责换算前缀，broker 把同一份动作放进两条队列（`rtc_action_chunk_broker.py:232-239`）。

### 每次要块的步骤

1. 记下当前队列下标 `action_index_before_inference`。
2. 估计这次要冻结几步（`rtc_action_chunk_broker.py:172-185`）：

   ```
   estimated_delay = max(最近 10 次真实延迟) + delay_margin   # 没有历史时用 default_delay
   estimated_delay = min(estimated_delay, 队列剩余步数)
   ```

   取最大值再加余量是故意偏保守：只要真实延迟不超过估计值，衔接点就落在冻结区里，新块和旧块在那里逐位相同。
3. 取前缀：`get_left_over(fixed_length=20)` 返回队列里接下来 20 步。多了截掉尾巴，少了用最后一步补到尾部。长度固定是为了 JAX 不重编译。保留头部是因为模型冻结的是前缀的前 `inference_delay` 步，那几步必须是机器人马上要执行的。
4. 调服务端，回来后用往返时间算 `ceil(latency * frequency_hz)` 步，用于记录。
5. 打一行 `RTC Prefix Freeze Check`：新块前 `inference_delay` 步和发出去的前缀逐位比较，应当接近 0。这是在执行空间里做的端到端检查，覆盖服务端换算、模型冻结和输出变换三段。
6. 合并（`action_queue.py:146-266`）：
   - `real_delay` = 推理期间控制循环实际取走的步数。
   - 新块从 `real_delay` 处截断，替换整条队列，下标归零。
   - `blend_steps > 0` 时，新块头几步和旧队列剩余部分线性混合，权重 `alpha = (i+1)/(blend_steps+1)`。真实延迟落在冻结区内时，这段新旧相同，混合不改变结果。
   - 打两行日志：`RTC Alignment Check`（只对绝对动作有意义）和 `RTC Actual Jump`（新块第一步和上一步执行动作之差）。
7. 把这次的真实延迟放进最近 10 次的窗口，作为下一次的估计。

### 一次完整的衔接（30 Hz，默认参数）

假设 `action_horizon = 50`，往返 150 ms，最近最大真实延迟 5 步，`delay_margin = 2`：

1. 队列剩 20 步时触发，前缀 = 接下来的 20 步，`inference_delay = 5 + 2 = 7`。
2. 模型生成 50 步，前 7 步等于前缀，后 43 步重新生成。
3. 推理这 150 ms 里控制循环取走 5 步，`real_delay = 5`。
4. 新块从第 5 步开始放进队列。第 5、6 步仍在冻结区，和旧队列原来要执行的动作一样，衔接没有跳变。从第 7 步起是新生成的动作，模型已经以前 7 步为条件，所以接得上。
5. 队列现在有 45 步，再取 25 步后下一次触发。

如果真实延迟超过估计值（比如这次突然卡了 10 步），截断点落在新生成的部分，第一步就可能跳。窗口里会记下这个 10，下一次的估计跟着变大。

### Warmup

`reset()` 之后、第一个 `infer()` 之前调用 `warmup(obs)`，会阻塞到两次推理都完成：

- 第一阶段：前缀为 `None`，模型整块生成，结果不执行，只为触发 JIT 编译。
- 第二阶段：用第一阶段结果的一部分作为前缀，`inference_delay = default_delay`，结果放进队列开始执行。

每个 episode 都会重新 warmup。第一次 JIT 大约每阶段 400 ms，之后缓存命中，大约每阶段 50 ms。

### 不开 RTC 时

`ActionQueue(rtc_enabled=False)` 走追加模式，新块直接接在剩余动作后面，不截断。不过示例脚本关掉 `rtc_enabled` 时根本不建这个 broker，而是用普通的 `ActionChunkBroker`：每次取 `action_horizon` 步执行完再要下一块，推理期间机器人停着等。

## 6. 各示例的参数默认值

| 参数 | 作用 | BiARX5 | BiFlexiv / Elite / Rebot |
|---|---|---|---|
| `rtc_enabled` | 是否用 `RTCActionChunkBroker` | `False` | `False` |
| `runtime_hz` | 控制循环频率，也是 broker 换算延迟的频率 | 30 | 30 |
| `action_hz` | 大于 0 时动作线程单独按这个频率取动作，broker 也按它换算 | 无 | 0（不拆） |
| `action_queue_size_to_get_new_actions` | 剩多少步时要新块，也是前缀长度 | 20 | 20 |
| `execution_horizon` | 发给服务端，模型侧不用 | 30 | 50 |
| `blend_steps` | 衔接处混合步数 | 5 | 0 |
| `default_delay` | warmup 和没有历史时的冻结步数 | 2 | 4 |
| `delay_margin` | 估计延迟的余量 | 2（未暴露） | 2（只有 Rebot 暴露参数） |

开 RTC 的命令行写法见 `inference.md`。

## 7. 已知问题

完整的审查结论、模拟结果和修复建议在 `rtc-review.md`。上机前最需要知道的四条：

1. 每个 episode 开头，前 `default_delay` 步执行的是 warmup 第一块的尾部（约 1 秒后的位置），可能跳一下。
2. 开了 `action_hz` 时，动作线程一旦卡顿，`PacedBroker` 就会积压，RTC 前缀和机器人实际位置随之错开，最多可达 `paced_queue_size` 步，之后不会自己恢复。开 RTC 时建议把 `paced_queue_size` 设成 1 或 2。
3. 服务端是 PyTorch checkpoint，或者开了 `--record` 时，RTC 客户端的每次请求都会报 `TypeError`。
4. 没开训练时 RTC 的 checkpoint 也能配 RTC 客户端，前缀会被忽略，没有任何提示。判断方法见下一节。

## 8. 上机前怎么检查

- 服务端启动日志里应有 `Using training_time_rtc_sample_actions for inference`。没有这行说明 checkpoint 的配置没开训练时 RTC。
- JAX 服务端每次推理会打 `RTC sampler prefix diagnostics`，`max|x0 - prefix|` 应为 0。
- 客户端日志 `RTC Prefix Freeze Check` 的 `max` 应接近 0。服务端是 0 而客户端不是 0，问题在前缀换算或输出变换。
- `RTC: Truncate at …, estimated=…, real=…` 里 `real` 应不大于 `estimated`。经常超过时，把 `delay_margin` 调大或者查网络。
- `RTC Actual Jump` 反映衔接处真实的跳变大小，是最终要看的数。
- Rebot、BiFlexiv、Elite、XTac-UMI 的示例开 `dry_run` 时会把它传给 broker，每步返回 `rtc_metrics`，包括往返毫秒数、估计延迟、真实延迟和合并后的队列长度。BiARX5 也有 `dry_run`，但没传给 broker，拿不到这些指标。
