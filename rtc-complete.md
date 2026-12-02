# RTC：实现说明与代码审查

日期：2026-12-02。对照提交：`bdfbd4f`。行号以这个提交为准。

本文合并三份文档：

| 原文件 | 内容 |
|---|---|
| `rtc.md` | 按当前代码写的实现说明 |
| `rtc-review.md` | 对照论文的完整审查、模拟结果和验证脚本 |
| `rtc-review-jax-30hz.md` | 按实际部署条件筛过的结论 |

部署条件：服务端加载 JAX checkpoint，控制和取动作都是 30 Hz。PyTorch 的问题单独写在第 6.3 节，当前这条链路碰不到。仓库代码没有改动，下面的修法都还没做。

## 1. 当前部署下的结论

模型侧的 RTC 实现是对的，不需要改。在 JAX checkpoint、30 Hz 这个条件下，开了 RTC 之后每个 episode 开头会跳一下。其余问题要么取决于启动参数，要么触发概率很低。

如果跑的是 Gento 客户端，RTC 目前没有启用，第 6 节里的客户端问题都不适用，见第 7 节。

| 编号 | 级别 | 当前这条链路 | 问题 |
|---|---|---|---|
| H1 | 高 | 客户端开了 `--rtc-enabled` 就一定会遇到 | warmup 后最先执行的是第一块动作的尾部 |
| H2 | 中到高 | 仅当 `--action-hz` 大于 0 | 动作线程卡顿后 `PacedBroker` 积压，前缀和机器人错开，之后不回落 |
| H3 | 高 | `--record` 会触发；PyTorch 那一半当前用不到 | 服务端 `TypeError`，客户端最后报成“服务没起来” |
| M1 | 中 | 概率低 | `reset()` 时推理还在进行，结果会进下一个 episode |
| M2 | 中 | 30 Hz 下概率低 | 冻结步数可能超过训练时见过的 0–9 |
| M3 | 低 | 会发生，开销小 | 换算前缀时把整条输入变换再跑一遍 |
| M4 | 中 | 不影响这次运行 | 前缀冻结和客户端队列没有回归测试 |
| L1 | 低 | 看 loss 曲线时要注意 | 训练时 RTC 的 loss 大约是标准损失的 32 倍 |
| L2–L6 | 低 | 见各条 | 取前缀的竞态、写死的回退值、过时注释、共享观测、6D 旋转混合 |
| L7 | 低到中 | 仅当 checkpoint 没开训练时 RTC | 前缀被静默忽略，衔接处会跳 |
| L8 | 低 | 触发条件窄 | 队列耗尽后发起请求，会冻结几步与任务无关的动作 |

上机前先做这四件事：

1. 修 warmup：第二阶段的 `inference_delay` 传 0。改动一行，两种改法都在 broker 副本上验证过。
2. 开 RTC 时不加 `--record`，不设 `--action-hz`。
3. 每次换 checkpoint，看服务端启动日志里有没有 `Using training_time_rtc_sample_actions for inference`。
4. 把 `/tmp/rtc_sim/` 里的验证脚本改成仓库里的回归测试，至少覆盖 warmup 开头的动作，以及“返回的前缀等于输入前缀”。

## 2. RTC 在本仓库里怎么实现

RTC 是 Real-Time Chunking：模型还在算下一块动作时，机器人继续执行上一块。等新块回来，它的开头必须和机器人这段时间已经执行掉的动作对得上，否则衔接处会跳。本仓库把这件事拆成两层：

| 层 | 文件 | 负责什么 |
|---|---|---|
| 模型：训练时 RTC | `src/openpi/models/pi0.py`、`src/openpi/models_pytorch/pi0_pytorch.py` | 训练时随机冻结动作块开头若干步，让模型学会“前缀已定、只补后半段” |
| 模型：RTC 采样 | 同上，`training_time_rtc_sample_actions` | 推理时把客户端传来的前缀冻住，只对后半段去噪 |
| 服务端 | `src/openpi/policies/policy.py`、`src/openpi/serving/websocket_policy_server.py` | 选采样函数；把客户端发来的前缀换算回模型的训练空间 |
| 客户端 | `packages/xense-client/src/xense_client/rtc_action_chunk_broker.py`、`action_queue.py` | 后台线程异步要块、估计延迟、新旧块拼接 |

本仓库没有 Physical Intelligence 第一篇 RTC 论文里的推理时引导（用伪逆或向量-雅可比积做软约束 inpainting）。仓库里的“推理时 RTC”是硬冻结前缀，前提是 checkpoint 用 `enable_training_time_rtc: true` 训练过。代码里注释写的 "RTC guidance" 指的就是这个前缀冻结。

对照论文：Black et al., [Training-Time Action Conditioning for Efficient Real-Time Chunking](https://arxiv.org/abs/2512.05964)，Algorithm 1。

### 2.1 配置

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

`max_delay` 是训练时延迟的上界，不含本身：实际采样 `delay ∈ {0, 1, …, max_delay-1}`，默认 0 到 9 步。在 30 fps 的数据上，9 步约 300 ms。配置注释写的 330 ms 把上界自己也算进去了，见 L4。

`configs/_examples/` 里开了这项的有 BiFlexiv 的大部分任务、BiRebot B601 抓放、Dobot Nova5、BiARX5 系鞋带（`tie_shoes_*_training_time_rtc_*`）。没开的有 Elite 鸡蛋托盘、Tron2、XTac-UMI G1 清盘子、Flexiv 叠圆柱和缠胶带。所有示例都没改 `max_delay`，用的是默认值 10。

这个开关同时决定训练损失和推理采样函数，所以训练和部署必须用同一份配置。

### 2.2 训练时 RTC：损失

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

论文的时间约定是 1 为干净，openpi 是 0 为干净。本仓库按 openpi 约定把前缀时间置 0，训练和采样一致。

对动作维求和是照论文 Algorithm 1 写的（论文是 `sum(loss * mask) / sum(mask)`，`mask` 形状为 `(b, ah, 1)`）。openpi 标准损失对动作维取平均，所以开了训练时 RTC 之后，日志里的 loss 大约是不开时的 32 倍。同一组权重、`delay` 固定为 0 时，JAX 实测比值 32.7，PyTorch 31.8。两条曲线不能直接比。全局梯度裁剪（`clip_gradient_norm = 1.0`）也会更早触发。论文除以后段位置数，本仓库除以全部位置数，差一个约 0.9 的系数（平均延迟 4.5、`ah = 50`），对每个后段位置的相对权重没有影响。详见 L1。

#### 逐步时间怎么进模型

`embed_suffix`（`pi0.py:173-235`）接受 `(b,)` 或 `(b, ah)` 两种时间，形状不对会直接报错。

- π₀：时间编码和动作 token 拼起来过 MLP。逐步时间时，时间编码已经是 `(b, ah, emb)`，不再沿序列复制。
- π₀.₅：时间过 `time_mlp` 后作为 adaRMSNorm 的条件。逐步时间时条件是 `(b, ah, emb)`，每个动作 token 用自己的缩放和偏移。JAX 的 `adarms_cond` 类型上接受 `b _t _d`（`src/openpi/models/gemma.py:404`）。PyTorch 在 `src/openpi/models_pytorch/transformers_compat/gemma.py:79-87` 处理两种形状的广播。

参数量不变。π₀.₅ 新建模型的 adaRMS 零初始化会把残差支路关掉，所以“后段随前缀变化”这个检查要先扰动参数。

#### PyTorch 版

`_compute_loss_training_time_rtc`（`pi0_pytorch.py:439-492`）逐行对应 JAX 版：同样的 `Uniform(0,1)` 时间、`torch.randint(0, max_delay)` 延迟、前缀时间置 0、只算后段损失。`forward` 的 `time` 参数在 RTC 分支里不用，`scripts/train_pytorch.py` 本来也只传 `observation` 和 `actions`。

### 2.3 推理时 RTC：模型采样

#### 选哪个采样函数

`Policy.__init__`（`policy.py:57-78`）：模型上 `_enable_training_time_rtc` 为真，就用 `training_time_rtc_sample_actions`，否则用原来的 `sample_actions`。JAX 版会过 `module_jit`，PyTorch 版直接调。

#### `training_time_rtc_sample_actions`

JAX 在 `pi0.py:437-560`，PyTorch 在 `pi0_pytorch.py:583-687`。参数里多了两个：

- `prev_chunk_left_over`：上一块还没执行的动作，形状 `(b, remaining_len, ad)`，已经在模型的训练空间里（见第 2.4 节）。
- `inference_delay`：这次要冻结几步，标量或 `(b,)`。

流程：

1. 第一次推理时 `prev_chunk_left_over` 是 `None`，用一块全零的假前缀，`inference_delay` 置 0，相当于不冻结。JAX 代码注释说假前缀长度写死为 20 是为了避免重编译，但传 `None` 和传数组的 pytree 结构不同，JIT 无论如何都会各编译一次。这正是客户端要做两阶段 warmup 的原因（见第 2.5 节）。假前缀的长度不影响什么。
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

   论文的 `sample_actions` 只在每步之前冻前缀，返回的前缀等于 `prefix + dt * v_t`，有小偏差。本仓库在每步更新之后再冻一次（`pi0.py:545`、`pi0_pytorch.py:687`），返回的前缀和输入逐位相同。`pi0.py:554-558` 说“没有循环后的再冻结”，这段注释过时了。
6. JAX 版循环结束后用 `jax.debug.print` 打一行 `RTC sampler prefix diagnostics`，报告 `max|x0 - prefix|`。因为每步更新后都会再冻一次，这个值应当是 0。PyTorch 版不打这行，在返回前再冻一次前缀。

没开 `enable_training_time_rtc` 的 checkpoint 走 `sample_actions`，整块一起去噪。JAX 版 `sample_actions` 用 `**kwargs` 收下前缀但不用，不报错也不警告（L7）。PyTorch 版两个采样函数都没有 `**kwargs`，会直接 `TypeError`（H3）。

### 2.4 服务端：前缀换回训练空间

#### 参数怎么传过来

客户端 `WebsocketClientPolicy.infer(obs, **kwargs)` 把 RTC 参数塞进 `obs["__rtc_kwargs__"]`。服务端 `websocket_policy_server.py:63-69` 取出来，调用 `policy.infer(obs, **rtc_kwargs)`。broker 每次发三个参数：`prev_chunk_left_over`、`inference_delay`、`execution_horizon`。`execution_horizon` 模型侧不用。

#### 前缀的空间

客户端手里的动作是输出变换之后的，也就是发给机器人的绝对动作。模型要的前缀在训练空间里：可能是相对当前状态的增量，并且归一化过、补齐到 32 维。

`Policy.infer`（`policy.py:88-100`）的做法是：拷一份当前观测，把 `prev_chunk_left_over` 放进 `actions` 字段，过一遍和训练时相同的输入变换（`DeltaActions`、`Normalize`、补维等），再把变换后的 `actions` 作为前缀交给采样函数（`policy.py:143-144`）。增量用的是这次观测的 `state`，和新块输出时加回去的 `state` 是同一个，所以冻住的前缀经过输出变换后能原样还原成客户端发来的绝对动作。

这里先拷一份可写数组，因为 msgpack 解出来的数组可能只读，而 `DeltaActions` 会原地改。

`src/openpi/policies/policy_rtc_test.py` 检查这一步：BiFlexiv（前 18 维增量）和 Rebot B601（每侧 9 维增量）两种掩码下，前缀都按当前状态做增量并归一化。端到端往返（Flexiv 增量、Rebot/Elite 分侧增量、XTac-UMI 相对位姿）最大偏差 3e-7，即 float32 舍入。

为了换算前缀，服务端把整份观测拷一份，连同图像和 prompt 一起再过一遍输入变换。真正需要的只有动作相关的几步，图像缩放和分词是多做的。开销见 M3。

### 2.5 客户端：`RTCActionChunkBroker` 与 `ActionQueue`

#### 结构

`RTCActionChunkBroker` 包在 `WebsocketClientPolicy` 外面：

- 控制循环每个 tick 调 `infer(obs)`。它只做两件事：把 `obs` 存成最新观测，从队列里取一步动作返回。
- 后台线程 `_get_actions_loop` 看到队列剩余步数 `<= action_queue_size_to_get_new_actions`（默认 20），就拿最新观测去服务端要一块新的。

`ActionQueue` 有两条数组：`original_queue` 用来取前缀，`queue` 发给机器人。现在服务端负责换算前缀，broker 把同一份动作放进两条队列（`rtc_action_chunk_broker.py:232-239`）。

#### 每次要块的步骤

1. 记下当前队列下标 `action_index_before_inference`。
2. 估计这次要冻结几步（`rtc_action_chunk_broker.py:172-185`）：

   ```
   estimated_delay = max(最近 10 次真实延迟) + delay_margin   # 没有历史时用 default_delay
   estimated_delay = min(estimated_delay, 队列剩余步数)
   ```

   取最大值再加余量是故意偏保守：只要真实延迟不超过估计值，衔接点就落在冻结区里，新块和旧块在那里逐位相同。队列剩余步数为 0 时，这个钳制被跳过，见 L8。
3. 取前缀：`get_left_over(fixed_length=20)` 返回队列里接下来 20 步。多了截掉尾巴，少了用最后一步补到尾部。长度固定是为了 JAX 不重编译。保留头部是因为模型冻结的是前缀的前 `inference_delay` 步，那几步必须是机器人马上要执行的。补的部分不会进冻结区。
4. 调服务端，回来后用往返时间算 `ceil(latency * frequency_hz)` 步，用于记录。
5. 打一行 `RTC Prefix Freeze Check`：新块前 `inference_delay` 步和发出去的前缀逐位比较，应当接近 0。这是在执行空间里做的端到端检查，覆盖服务端换算、模型冻结和输出变换三段。
6. 合并（`action_queue.py:146-266`）：
   - `real_delay` = 推理期间控制循环实际取走的步数。
   - 新块从 `real_delay` 处截断，替换整条队列，下标归零。
   - `blend_steps > 0` 时，新块头几步和旧队列剩余部分线性混合，权重 `alpha = (i+1)/(blend_steps+1)`。真实延迟落在冻结区内时，这段新旧相同，混合不改变结果。
   - 打两行日志：`RTC Alignment Check`（只对绝对动作有意义）和 `RTC Actual Jump`（新块第一步和上一步执行动作之差）。
7. 把这次的真实延迟放进最近 10 次的窗口，作为下一次的估计。

下标和前缀不在同一把锁里取，存在一步的竞态，见 L2。

#### 一次完整的衔接（30 Hz，默认参数）

假设 `action_horizon = 50`，往返 150 ms，最近最大真实延迟 5 步，`delay_margin = 2`：

1. 队列剩 20 步时触发，前缀 = 接下来的 20 步，`inference_delay = 5 + 2 = 7`。
2. 模型生成 50 步，前 7 步等于前缀，后 43 步重新生成。
3. 推理这 150 ms 里控制循环取走 5 步，`real_delay = 5`。
4. 新块从第 5 步开始放进队列。第 5、6 步仍在冻结区，和旧队列原来要执行的动作一样，衔接没有跳变。从第 7 步起是新生成的动作，模型已经以前 7 步为条件，所以接得上。
5. 队列现在有 45 步，再取 25 步后下一次触发。

如果真实延迟超过估计值（比如这次突然卡了 10 步），截断点落在新生成的部分，第一步就可能跳。窗口里会记下这个 10，下一次的估计跟着变大。

#### Warmup

`reset()` 之后、第一个 `infer()` 之前调用 `warmup(obs)`，会阻塞到两次推理都完成：

- 第一阶段：前缀为 `None`，模型整块生成，结果不执行，只为触发 JIT 编译。
- 第二阶段：用第一阶段结果的一部分作为前缀，`inference_delay = default_delay`，结果放进队列开始执行。

每个 episode 都会重新 warmup。第一次 JIT 大约每阶段 400 ms，之后缓存命中，大约每阶段 50 ms。

第二阶段取的是第一块的最后 20 步，队列又是空的，合并按 0 步截断。冻住的那几步就成了机器人最先执行的动作。这是 H1。

#### 不开 RTC 时

`ActionQueue(rtc_enabled=False)` 走追加模式，新块直接接在剩余动作后面，不截断。示例脚本关掉 `rtc_enabled` 时不建这个 broker，而是用普通的 `ActionChunkBroker`：每次取 `action_horizon` 步执行完再要下一块，推理期间机器人停着等。

### 2.6 各示例的参数默认值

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

`default_delay` 在 BiARX5 和单臂 Flexiv 上是 2，其他示例是 4。XTac-UMI 的前缀长度是 30。

开 RTC 的命令行写法见 `inference.md`。论文真机用 50 Hz、`delay ∈ [0,10)`，最长 200 ms。本仓库 30 Hz、`max_delay = 10`，最长 9 步，约 300 ms，量级相当。

## 3. 审查范围和验证方式

范围：

- 模型：`src/openpi/models/pi0.py`、`src/openpi/models_pytorch/pi0_pytorch.py`、`pi0_config.py`
- 服务端：`src/openpi/policies/policy.py`、`src/openpi/serving/websocket_policy_server.py`、`scripts/serve_policy.py`
- 客户端：`packages/xense-client/src/xense_client/` 下的 `rtc_action_chunk_broker.py`、`action_queue.py`、`paced_broker.py`、`websocket_client_policy.py`、`runtime/runtime.py`、`runtime/decoupled_runtime.py`
- 示例：`examples/{bi_arx5_real,bi_flexiv_rizon4_rt,bi_elite_cs66_rt,bi_rebot_b601_rt,xtac_umi_bi_flexiv_rizon4_rt}/main.py`
- Gento 是否接到 RTC：`examples/gento/main.py`、`scripts/gento_serve_policy.py`（只做了静态核对，见第 7 节）

验证方式（第二轮复核后更新）：

- 第一轮写“这台机器没有 JAX、PyTorch、lerobot 环境”，这是错的。conda 里的 `lerobot-xense` 有 JAX 0.5.3、PyTorch 2.10 和 pytest，`xense-taccap` 有带 `get_logger` 的 lerobot 分支。第二轮在这两个环境里把结论实际跑了一遍。
- 仓库自带测试：`model_test.py::test_pi05_training_time_rtc_model` 和 `policy_rtc_test.py` 共 3 个通过；`paced_broker_test.py`、`decoupled_runtime_test.py`、`runtime_test.py` 共 20 个通过（这 20 个用标准 logging 代替 `get_logger`）。
- 模型和服务端：用真实的 `Pi0`、`PI0Pytorch`、`Policy` 代码，权重是 `dummy` 尺寸的随机初始化。PyTorch 的图像嵌入换成了同宽度的张量，因为 `dummy` 配置下图像塔维度对不上。
- 客户端：真实的 `RTCActionChunkBroker`、`ActionQueue`、`PacedBroker`，后面接一个假策略代替 WebSocket。H3 另外用真实的 WebSocket 服务端和客户端跑过。
- 没有做的：没有加载真实 checkpoint，没有上真机，没有比较 JAX 和 PyTorch 在同一组权重下的数值。开头那一跳有多大、隐藏延迟对成功率影响多大，没有数据。H2 的卡顿实验在 60 Hz 下跑，30 Hz 没有单独跑；机制与频率无关，见 H2。

下表“依据”一栏：实测 = 在真实代码上跑出来的；模拟 = 真实客户端代码加假策略；读代码 = 只读了代码。

## 4. 做对了的部分

这些按论文 Algorithm 1 逐项核对过，并在真实代码上跑过。权重是小尺寸的随机初始化。

| 检查 | 结果 | 依据 |
|---|---|---|
| 仓库自带的 RTC 测试（`model_test.py` 的 RTC 用例、`policy_rtc_test.py`） | 3 个通过 | 实测 |
| 采样返回的前 `inference_delay` 步与输入前缀逐位相同（JAX 和 PyTorch，π₀ 和 π₀.₅） | 全部相同 | 实测 |
| `inference_delay = 0` 时前缀被完全忽略 | 两次输出差为 0 | 实测 |
| 后段随前缀变化（π₀.₅ 需先扰动参数） | 是 | 实测 |
| RTC 损失形状 `(b, ah)`，每行为 0 的个数等于采到的 `delay` | 是 | 实测 |
| RTC 损失与标准损失的比值（同一组权重，`delay` 固定为 0） | JAX 32.7，PyTorch 31.8 | 实测 |
| 前缀端到端往返：绝对动作经 `Policy`、采样、输出变换后原样回来（Flexiv 增量、Rebot/Elite 分侧增量、XTac-UMI 相对位姿） | 最大偏差 3e-7，即 float32 舍入 | 实测 |
| JIT：`None` 前缀和数组前缀各编译一次，冻结步数变化不重编译 | 是 | 实测 |

另外核对过、没有单独做成数值实验的：

- 逐步时间条件两边都支持 `(b, ah)`，参数量不变。π₀ 走 MLP，π₀.₅ 走 adaRMSNorm。
- 采样比论文更严格：每步更新后再冻一次，返回前缀与输入逐位相同。
- 合并按真实消耗的步数截断，和论文“推理开始后第 d 步切到新块的第 d 步”一致。
- `get_left_over(fixed_length)` 截断时保留头部，补齐时补在尾部。

## 5. 上机前怎么检查

- 服务端启动日志里应有 `Using training_time_rtc_sample_actions for inference`。没有这行，说明 checkpoint 的配置没开训练时 RTC，前缀会被忽略（L7）。
- JAX 服务端每次推理会打 `RTC sampler prefix diagnostics`，`max|x0 - prefix|` 应为 0。
- 客户端日志 `RTC Prefix Freeze Check` 的 `max` 应接近 0。服务端是 0 而客户端不是 0，问题在前缀换算或输出变换。明显大于 0，说明前缀没被冻住。
- `RTC: Truncate at …, estimated=…, real=…` 里 `real` 应不大于 `estimated`。经常超过时，把 `delay_margin` 调大，或者查网络。这段日志看不到 H2 的积压。
- `RTC Actual Jump` 是衔接处的跳变大小。
- Rebot、BiFlexiv、Elite、XTac-UMI 的示例开 `dry_run` 时会把它传给 broker，每步返回 `rtc_metrics`，包括往返毫秒数、估计延迟、真实延迟和合并后的队列长度。BiARX5 也有 `dry_run`，但没传给 broker，拿不到这些指标。

## 6. 问题

### H1 每个 episode 开头跳一下

当前部署：客户端开了 `--rtc-enabled` 就一定会遇到。依据：模拟。

位置：`packages/xense-client/src/xense_client/rtc_action_chunk_broker.py:151-153`

```python
prev_chunk_left_over = self._warmup_prev_chunk[
    -self._action_queue_size_to_get_new_actions :
]
```

warmup 分两阶段。第二阶段把第一块动作的最后 20 步当作前缀，冻住其中前 `default_delay` 步。这时队列是空的，合并按队列下标算真实延迟，得到 0，于是冻住的这几步成为机器人最先执行的动作。

日志和实际行为不一致。第二阶段打印 `Using default_delay=4 for merge`，但 `ActionQueue.merge()` 不用传进去的估计值：

```
✅ WARMUP Phase 2 complete. Latency: 50ms (JIT). Using default_delay=4 for merge. Warmup done.
RTC: Truncate at 0, estimated=4, real=0
first executed actions: [1030.0, 1031.0, 1032.0, 1033.0, 2004.0, 2005.0]
```

模拟用真实的 broker 加一个假策略。第 k 块的动作值记为 `1000k + t`，`action_horizon = 50`，`default_delay = 4`。两次调用是 `(1, None, 0)` 然后 `(2, [1030, 1031, 1032, 1033], 4)`。

开机最先执行的是第一块的第 30 到 33 步。按 30 Hz 算，那是约 1 秒后才该到的位置，而机器人这时还停在原地。后面第二块的动作是以这 4 步为条件生成的，所以第 5 步起是连续的，跳变只发生在第一步，每个 episode 都会出现。

`default_delay` 在 BiARX5 和单臂 Flexiv 上是 2，其他示例是 4。XTac-UMI 的前缀长度是 30，所以它执行的是第一块的第 20 到 23 步。跳多大取决于任务开头动得多快，没有在真机上量过。底层控制器的限速能不能把它吃掉，也没有核实。

修法有两种，都在 broker 的副本上打补丁跑过，仓库本身没改：

| 改法 | 开机后执行的前 6 步 |
|---|---|
| 现状 | `1030, 1031, 1032, 1033, 2004, 2005` |
| 第二阶段的 `inference_delay` 传 0（推荐） | `2000, 2001, 2002, 2003, 2004, 2005` |
| 取头部 `self._warmup_prev_chunk[:N]` | `1000, 1001, 1002, 1003, 2004, 2005` |

推荐传 0：机器人静止时没有需要衔接的旧动作，而且 JIT 只看形状，冻结步数传 0 不影响预热效果。取头部也只改一行，执行的是第一块真正的开头。

### H2 `--action-hz` 大于 0 时的隐藏延迟

当前部署：BiFlexiv、Elite、Rebot 把 `--action-hz` 设成大于 0 时才会遇到。默认是 0，这时走同步的 `Runtime`，没有这个问题。显式写 `--action-hz 30` 也会进入拆线程模式。依据：模拟。

位置：`paced_broker.py:159-204`、`decoupled_runtime.py:205-258`

拆线程模式下，`RTCActionChunkBroker` 外面多套一层 `PacedBroker`（默认缓冲 50 步）：

```
RTC 队列 ──生产线程按 action_hz 取──▶ PacedBroker 队列（最多 50）──动作线程按 action_hz 取──▶ 机器人
```

RTC 把“生产线程取走的步”当作“机器人已执行的步”。两条线程频率相同，落后时都只重置节拍、不补步。动作线程一旦卡顿（比如 `apply_action` 慢了一下，或录制这类订阅者超过一个周期），缓冲里就积压几步，之后不会回落。延迟估计也看不到这段积压。

用真实的 RTC broker（假策略延迟 100 ms）和 `PacedBroker` 跑出来的结果。60 Hz，动作线程在第 60、180、300 步分别卡 100、150、100 ms：

| `paced_queue_size` | 每 60 步的错开量 | 480 步总用时 | 取动作等待 p99 |
|---|---|---|---|
| 50（默认） | 6, 5, 14, 13, 19, 18, 18, 18 | 8.30 s | 0.0 ms |
| 2 | 3, 2, 3, 2, 3, 2, 2, 2 | 8.30 s | 0.2 ms |
| 1 | 2, 1, 2, 1, 2, 1, 1, 1 | 8.30 s | 0.0 ms |
| 50，动作线程不卡顿 | 全程 0 | 8.00 s | 0.2 ms |

更早一轮用计数器代替 RTC broker，三次卡顿后同样停在 18 步。60 Hz 下 18 步约 300 ms。上限是 `paced_queue_size`（默认 50）。

这组数是在 60 Hz 下跑的，30 Hz 没有单独跑。机制与频率无关：每卡顿一个周期就多积压一步，所以 30 Hz 下同样的卡顿积压的步数约为一半，对应的时间相同。动作线程不卡顿时错开量是 0。真机上动作线程多久卡一次，没有测。

队列里的动作仍然连续，机器人执行的序列本身是接上的。造成的是一段看不见的延迟，以及前缀和观测对不上：模型假设前缀第一步就是观测之后紧接着要执行的动作，积压 18 步时它其实在观测之后 18 步。这段距离是训练时没见过的条件。`RTC: Truncate … real=…` 看不出来。对成功率影响多大，没有真机数据，所以级别写成“中到高”。

做法：不需要拆线程时不要设 `--action-hz`。要设的话，开 RTC 时把 `paced_queue_size` 设成 1 或 2，让生产线程被背压卡住，RTC 队列只在机器人真的执行时才前进。模拟里总用时没有变慢。长期可以改成动作线程执行完后通知 RTC，用执行计数代替取出计数。

### H3 服务端对 RTC 参数报 `TypeError`

依据：实测。两种组合表现一样，修法不同。

**`--record`，JAX 和 PyTorch 都会中。** `serve_policy.py --record` 把策略包进 `PolicyRecorder`（`serve_policy.py:109-110`）。`PolicyRecorder.infer(self, obs)`（`policy.py:195`）不接受关键字参数。客户端开了 RTC 就会抛：

```
TypeError: PolicyRecorder.infer() got an unexpected keyword argument 'prev_chunk_left_over'
```

用真实的 `WebsocketPolicyServer`、`PolicyRecorder`、`WebsocketClientPolicy` 和 RTC broker 跑了 3 秒，客户端日志是：

```
x1 : Error in RTC background thread: Error in inference server: … TypeError: PolicyRecorder.infer() got an unexpected keyword argument 'prev_chunk_left_over'
x29: Error in RTC background thread: received 1011 (internal error) Internal server error. …
```

真正的原因只出现一次。之后服务端已经断开连接，客户端每 0.1 秒重试一次，全是 1011，不会重连。`warmup()` 等满 120 秒后报的是 "Is the policy server running?"，容易误判成网络问题。

做法：开 RTC 时不要加 `--record`。要修的话，让 `PolicyRecorder.infer` 接受 `**kwargs` 并透传。

**PyTorch checkpoint。当前 JAX 部署用不到。** broker 每次请求都带 `execution_horizon`（`rtc_action_chunk_broker.py:214-218`）。`Policy.infer` 不做过滤，把所有参数原样交给采样函数（`policy.py:125-145`）。JAX 的两个采样函数都有 `**kwargs`，PyTorch 的两个都没有。在真实的 `Policy` 加 `PI0Pytorch` 上实测：

```
enable_training_time_rtc=True : TypeError: PI0Pytorch.training_time_rtc_sample_actions() got an unexpected keyword argument 'execution_horizon'
enable_training_time_rtc=False: TypeError: PI0Pytorch.sample_actions() got an unexpected keyword argument 'prev_chunk_left_over'
```

第二行是第一轮没写到的：没开训练时 RTC 的 PyTorch checkpoint 连前缀参数都不收。JAX 在同样情况下是静默忽略（L7）。

修复：`Policy.infer` 只把采样函数认识的参数传下去，或者给 PyTorch 两个采样函数加 `**kwargs`。

### M1 `reset()` 时推理在途，旧结果进入新 episode

当前部署：概率低。依据：模拟。

位置：`rtc_action_chunk_broker.py:410-424`、`264-274`

`reset()` 清空队列、把 warmup 状态改回初始，但不管后台线程正在进行的请求。这个请求回来时，`_warmup_done` 为假、`_warmup_prev_chunk` 为空，它就被当成新 episode 的 warmup 第一阶段结果存下来。

模拟：推理 300 ms，在请求进行中调用 `reset()`，再对 episode 2 做 warmup。episode 2 开头执行的 4 步是 `[1030, 1031, 1032, 1033, 2004, 2005]`，来自 episode 1 最后一次观测。这和 H1 叠加：即使修好 H1，冻住的头部也仍然来自上一个 episode。

两种 runtime 都先调 `environment.reset()` 再调 `agent.reset()`。真机回零位要几秒，进行中的请求通常已经返回。dry run 或回零很快的环境更容易碰到。

修复：给每次请求带上 episode 编号，`reset()` 时编号加一，回来的结果编号不符就丢弃。

### M2 冻结步数可能超出训练范围

当前部署：30 Hz 下要一次约 267 ms 以上的往返才会触发，正常情况下概率低。依据：读代码。实际部署的往返时间没有测过，超出之后模型表现如何也没有测。

训练时 `delay` 最大是 `max_delay - 1 = 9`。客户端估计值是最近 10 次真实延迟的最大值加 `delay_margin`（2），所以真实延迟到 8 步时估计值就是 10，超出训练范围，并且接下来 10 次推理都会用这个值。

| 取动作频率 | 超出训练范围所需的往返时间 |
|---|---|
| 30 Hz | 约 267 ms 以上 |
| 60 Hz（`action_hz = 60`） | 约 133 ms 以上 |

60 Hz 下 133 ms 就够。论文报告的端到端延迟是 108 ms，所以 60 Hz 时很可能经常超过。论文也指出训练时 RTC 需要按预期延迟选延迟分布。

修复：服务端在 metadata 里带上 `max_delay`，客户端把估计值钳到 `max_delay - 1` 以内。如果经常被钳住，说明该加大训练时的 `max_delay`。

### M3 前缀换算重跑整条输入变换

当前部署：每次带前缀的推理都会多做这一步。依据：实测（只测了缩放）。相对一次推理的时间，开销不大，级别为低。

位置：`policy.py:93-100`

真正需要的只有 `DeltaActions`、`Normalize`、补维。图像缩放和分词是多做的。在这台机器上测了图像缩放（三路相机缩到 224×224）：480×640 的图每次多 2.5 ms，720×1280 多 5.7 ms。分词没测。

### M4 测试缺口

当前部署：不影响这一次能不能跑，H1 和 H3 的 PyTorch 一半就是这么漏掉的。依据：读代码。

- `model_test.py::test_pi05_training_time_rtc_model` 只检查损失和动作的形状，没有断言返回动作的前 `delay` 步等于前缀。`policy_rtc_test.py` 检查了送进采样函数的前缀数值，但没有检查经过输出变换后能否还原。这两项第二轮手工跑过，都成立，只是没有固化成测试。
- PyTorch 的 RTC 损失和采样没有测试。
- `ActionQueue` 和 `RTCActionChunkBroker` 没有测试。H1 和 M1 用几十行假策略就能复现。
- `paced_broker_test.py` 测了生产线程限速，没测积压。

### L1 损失量级

见第 2.2 节的比值。补充一点：docstring 说“已按有效后段位置数相除”（`pi0_pytorch.py:447-450`），和代码不符。这一条不影响“前缀是否被冻住”，对训练效果的影响没测过。

### L2 取前缀和记下标之间有竞态

`action_index_before_inference` 在 `rtc_action_chunk_broker.py:129` 记下，`get_left_over()` 在第 189 行才取。如果控制循环恰好在这两行之间取走一步，前缀就从下一步开始，而截断仍按旧下标算，结果会跳过一个动作。两行之间只有几次日志调用，30 Hz 下概率很低。修复：在同一把锁里同时取下标和前缀。

同类问题：`real_delay_before_merge`（第 299 行）在锁外算，`merge()` 在锁内又算一次，两者可能差一步。前者只用于延迟估计和日志。

### L3 写死的回退值

`rtc_action_chunk_broker.py:313-322`：真实延迟为 0、时间换算超过 10 步时，下一次的延迟写死为 4，没有用 `default_delay`。

### L4 过时注释和不再使用的参数

- broker 的 `delta_state_dim` 只存下来不用（第 78-81 行），前缀换算已经全在服务端。`examples/bi_flexiv_rizon4_rt/main.py:405-412` 和 `action_queue.py:205-215` 的注释仍按旧做法写，`diff-vs-openpi.md` 第 66、101 行也是旧说法。
- `pi0.py:465-471` 说假前缀长度 20 是为了避免重编译。实际上第一次传 `None`、第二次传数组，pytree 结构不同，无论长度多少都会各编译一次。
- `pi0.py:554-558` 说“没有循环后的再冻结”，但循环里每步更新之后都会再冻一次，诊断值应当总是 0。
- `pi0_config.py:38` 注释写 330 ms，实际最大延迟是 9 步，即 300 ms。

### L5 客户端改写共享的观测

`WebsocketClientPolicy.infer` 直接往 `obs` 里加 `__rtc_kwargs__`（`websocket_client_policy.py:55-56`）。这个字典和 runtime 交给订阅者的观测是同一个对象。现在 BiARX5 的录制器只取固定字段，不受影响。以后有订阅者遍历所有键时，会录进前缀数组。修复：先拷一份浅副本再加键。

### L6 混合 6D 旋转

`blend_steps > 0` 时，`ActionQueue` 对所有维度线性混合，包括 BiFlexiv、Elite、Rebot 的 6D 旋转。线性混合出来的 6D 向量不再正交。这几个示例默认 `blend_steps = 0`，只有手动打开时才有影响。BiARX5 默认是 5。下发前有没有做正交化，没有核实。

### L7 checkpoint 没开训练时 RTC，前缀被静默忽略

当前部署：客户端开了 `--rtc-enabled`，但 checkpoint 的训练配置里 `enable_training_time_rtc` 是 `false` 时会遇到。JAX 的 `sample_actions` 收下前缀但不用。客户端照常按延迟截断，衔接处会跳，没有报错也没有警告。

判断方法见第 5 节：启动日志里要有 `Using training_time_rtc_sample_actions for inference`；客户端 `RTC Prefix Freeze Check` 的 `max` 应接近 0。

可以在服务端 metadata 里带上 `enable_training_time_rtc`，客户端开 RTC 时检查并警告。PyTorch 在同样情况下直接报错，见 H3。

### L8 队列已空时发起请求，会冻结几步与任务无关的动作

当前部署：触发条件窄。依据：模拟，服务端一侧用真实 `Policy` 实测。

位置：`rtc_action_chunk_broker.py:178-185`

```python
current_qsize = self._action_queue.qsize()
if current_qsize > 0:
    estimated_delay_steps = min(estimated_delay_steps, current_qsize)
```

注释说冻结步数不能超过队列剩余步数，否则会把补出来的值当前缀冻住。队列为 0 时这个钳制被跳过了，前缀长度是 0，冻结步数却还是“最近最大值加余量”。

模拟：第 3 次请求卡 1 秒后失败，队列在这期间耗尽，随后重试。

```
requests (k, prefix shape, delay): [(1, None, 4), (2, (20, 1), 4), (3, (20, 1), 6), (4, (0, 1), 6)]
executed 44..61: [2044, 2045, …, 2049, 0, 0, 0, 0, 0, 0, 4006, 4007, …]
```

真实的 `Policy` 和模型收到空前缀加 `inference_delay = 6` 时，返回的前 6 步是同一个值，等于“归一化空间的零点反归一化，再加当前状态”。机器人会先执行这 6 步与任务无关的动作。空前缀的形状是新的，JAX 还会在这时重编译一次（dummy 模型上约 2.6 秒）。

要有一次请求失败、失败期间队列耗尽、并且连接还能用，才会触发。现在服务端一报错就断开连接、客户端不重连（见 H3），所以服务端错误走不到这里。客户端自己抛的异常可以走到，例如 `XtacUmiPolicyAdapter` 在观测里缺腕部相机时抛 `ValueError`。以后如果加了重连，这条路径会更容易触发。

修复：队列为空时把冻结步数置 0，并且不发空前缀（传 `None` 或保持固定长度）。

## 7. Gento 客户端：RTC 目前没有启用

`examples/gento/main.py` 没有用 `RTCActionChunkBroker`。它是同步方式：每次请求一块动作，取前 6 步（`--replan-steps`），按 30 Hz 的关键帧插值到 200 Hz 下发，推理期间不衔接上一块。

`xense-openpi` 里的 `pi05_gento.yaml` 没有写 `enable_training_time_rtc`，默认是关的。本仓库的 `scripts/gento_serve_policy.py` 按配置名加载策略，把动作块截到 `chunk_size`（默认 30）步，也没有处理 RTC 参数。

所以 Gento 这条链路现在训练和推理都没有用到 RTC，第 6 节的问题都碰不到。要给 Gento 用上 RTC，需要做三件事：

1. 训练配置里打开 `enable_training_time_rtc`，重新训练。
2. Gento 客户端接上 `RTCActionChunkBroker`，或者自己实现“推理期间继续执行上一块、新块回来后按延迟衔接”。
3. `gento_serve_policy.py` 把客户端发来的 `prev_chunk_left_over` 和 `inference_delay` 传给策略。

## 8. 建议的处理顺序

1. H1：第二阶段 `inference_delay` 传 0。每个 episode 都受影响，两种改法都验证过。
2. 开 RTC 时不加 `--record`，不设 `--action-hz`。要修代码的话，`PolicyRecorder.infer` 透传参数；`action_hz > 0` 时先把 `paced_queue_size` 改成 1 或 2（验证过，不拖慢节拍），长期改成按执行计数。
3. 若还要部署 PyTorch checkpoint：`Policy.infer` 只传递采样函数认识的参数，或给 PyTorch 两个采样函数加 `**kwargs`。
4. M4：把附录里的脚本改写成测试，至少覆盖 warmup 开头的动作，以及“返回的前缀等于输入前缀”。
5. M1、M2、L2、L8：episode 编号、把估计延迟钳到 `max_delay - 1`、在同一把锁里取下标和前缀、空队列时冻结步数置 0。
6. 每次换 checkpoint，先看服务端启动日志确认训练时 RTC 真的开着。
7. 其余注释和文档顺手改（L1 的 docstring、L3、L4、L5）。L6 只在 `blend_steps > 0` 时有影响。

## 9. 没有验证的部分

- 没有加载真实 checkpoint，没有上真机。开头那一跳有多大、隐藏延迟对成功率影响多大，都没有数据。
- 客户端的问题是用真实的客户端代码加假策略跑出来的，没有接真实的机器人环境。
- 没有比较 JAX 和 PyTorch 在同一组权重下的数值。
- H2 只在 60 Hz 下跑过卡顿；30 Hz 的步数是按“每卡一个周期积压一步”推的。
- 底层控制器有没有限速、6D 混合之后下发前有没有正交化，没有核实。
- 验证脚本在 `/tmp/rtc_sim/`，不在仓库里，重启后会丢。

## 附：验证脚本

脚本都在 `/tmp/rtc_sim/`，是临时文件，没有进仓库。仓库代码没有改动。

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
