# XTac-UMI 的 Q 怎么算？从双手初始航向到头显校正

在[位姿重定向](xtac_umi_retarget_zh.md)中，令 U 表示录制世界系，B 表示机器人世界系。**Q 把同一位移在 U 系中的分量转换成 B 系中的分量**。假设两个世界系的 +Z 都竖直向上，只需求绕 Z 轴的有符号转角 θ。

$$
{}^B d = Q\,{}^U d,\qquad Q={}^B R_U=R_z(\theta)=
\begin{bmatrix}
\cos\theta&-\sin\theta&0\\
\sin\theta& \cos\theta&0\\
0&0&1
\end{bmatrix}.
$$

| 路径 | 用什么确定前方 | 实际应用的 Q |
|---|---|---|
| 直接回放 rebase，自动模式 | 对比两手在录制首帧和机器人复位时的指尖航向 | `Rz(θ)`，θ 为两手航向差的短弧中点 |
| 直接回放，指定 `--args.yaw-deg` | 使用给定的转角（度） | `Rz(θ)` |
| 离线转换，默认且含头显 | 将首帧头显 +X 的水平投影对准机器人 +X | `Rz(-h)`，h 为头显航向 |
| 离线转换，无头显或指定 `--no-yaw-from-head` | 假定世界轴已对齐 | 单位阵 |

两条自动路径独立估计 Q，不会把头显角和双手角相加。下文数字来自[正文的 Episode 4 示例](xtac_umi_retarget_zh.md#从两只夹爪的初始指向估计-q)，机器人起点采用 [forward-04 离线示例](xtac_umi_replay_zh.md#L41-L47)。

## 1. 航向是哪个角？

从 +Z 端看向原点，水平面内从 +X 转向 +Y 为正。方向向量 $v=(x,y,z)^\top$ 的航向是

$$
\psi(v)=\operatorname{atan2}(y,x).
$$

因为 $x=\rho\cos\psi$、$y=\rho\sin\psi$，其中 $\rho=\sqrt{x^2+y^2}$，所以无需先将水平投影归一化。这里取的是**方向向量**的 x、y 分量，TCP 的位置不参与计算。若投影长度为零，航向无定义。接近竖直时，微小噪声就可能大幅改变航向。

## 2. UMI 和 Flexiv 的初始航向分别从哪里来？

两边都取指向指尖的方向。[轴向约定](../examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L73-L76)决定取哪一列。左手切片为 `0:9`，右手为 `10:19`。

| 数据 | 旋转矩阵 | 指尖方向 | 初始航向 |
|---|---|---|---|
| UMI 首帧实际状态 `episode.states[0, tcp]` | `R0` | 工具 +X，即 `R0[:, 0]` | `α = atan2(R0[1,0], R0[0,0])` |
| Flexiv 复位后的实测状态 `home[tcp]` | `Rh` | 工具 +Z，即 `Rh[:, 2]` | `β = atan2(Rh[1,2], Rh[0,2])` |

**UMI** 的第一列由 `[r1,r2,r3]` 归一化得到，正的归一化因子不影响航向，因此也能直接算 `atan2(r2,r1)`。首帧取 state，首条 action 已指向下一帧。

[为什么 Flexiv 取 +Z？从工具轴约定到四元数验算](xtac_umi_flexiv_tcp_z_zh.md)

**Flexiv** 的 6D 表示只存前两列，需先[恢复旋转矩阵](xtac_umi_pose9_appendix_zh.md)，用正交化后的 X、Y 轴叉乘得到第三列。实机由[复位后读取的 home](../examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L338-L360)提供姿态。离线示例用配置模拟这个读数，先用 [home_to_matrix](../examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py#L94-L99) 将 `[x,y,z,qw,qx,qy,qz]` 转成矩阵。仅靠录制数据无法知道机器人复位航向。

以左手为例，代入保留六位小数的方向向量：

```text
u = R0[:, 0] = [0.740066, -0.462128, -0.488610]
f = Rh[:, 2] = [0.682160, -0.648904, -0.337020]

αL = atan2(-0.462128, 0.740066) ≈ -31.982°
βL = atan2(-0.648904, 0.682160) ≈ -43.569°
```

## 3. 两只手如何确定同一个 Q？

绕 Z 轴转 θ 后，水平航向从 α 变成 α + θ。希望它等于 β，所以每只手给出的估计是 $\theta_i=\operatorname{wrap}(\beta_i-\alpha_i)$。这里仅对齐水平投影，仰角可以不同。

| 手 | UMI 初始航向 α | Flexiv 初始航向 β | 转角 θᵢ |
|---|---:|---:|---:|
| 左 | −31.9823° | −43.5688° | −11.5864° |
| 右 | +59.2605° | +43.6154° | −15.6451° |

各列独立舍入，末位可能相差 0.0001°。[estimate_yaw](../examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L124-L161) 用弧度计算，令 $w(a)=((a+\pi)\bmod 2\pi)-\pi$，即把角度折回 $[-\pi,\pi)$。两手等权取短弧中点，避免把 +179° 和 −179° 平均成 0°。

$$
\theta=w\left(\theta_L+\frac{w(\theta_R-\theta_L)}{2}\right)
\approx -11.5864^\circ+\frac{-4.0587^\circ}{2}
=-13.61575^\circ.
$$

$$
Q_{\rm hands}\approx
\begin{bmatrix}
0.971896&0.235409&0\\
-0.235409&0.971896&0\\
0&0&1
\end{bmatrix}.
$$

验算第一列，录制 +X 方向的 10 cm 位移映射为机器人世界系的 `[9.719, -2.354, 0]` cm。两手估计相差约 4.06°，公共角使每手各偏约 2.03°。这个估计依赖起始抓姿对应的假设。若两手同时偏向一侧，即使分歧小也可能有系统误差。[自动回放检查](../examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L488-L516)会拒绝指尖仰角绝对值超过 60° 或两手分歧超过配置阈值的估计。

## 4. 头显位姿如何参与计算？

**离线转换默认只用首帧头显的水平航向。** 对 29 维和 41 维输入，[转换脚本](../examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py#L203-L226)将操作者开录时的水平前方对齐到机器人世界 +X。Flexiv 初始姿态仍用于第 5 节的目标计算。

![离线估计 Q 只使用首帧 Head Yaw，头显位置、俯仰、横滚、后续头部运动和 Flexiv 初始航向均不参与](assets/xtac_umi_head_pose_q.svg)

### 4.1 从原始首帧取出头显前方

[直接回放加载器](../examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L121)只保留前 20 维。复算时，从原始 Parquet 中选出当前 episode，按帧排序后取第一条 `observation.state`，记作 `first`。

| 原始切片 | 含义 | 用途 |
|---|---|---|
| `first[20:23]` | 头显位置 | 不参与计算 Q |
| `first[23:26]` | 头显 r1、r2、r3 | 归一化后为头显 +X 方向 |
| `first[26:29]` | 头显 r4、r5、r6 | 用于恢复完整姿态 |

令 H 表示头显工具系，$R_{\rm head}={}^U R_H$。在头显自身坐标系中，前方是 $e_x=[1,0,0]^\top$。变换到录制世界系后，取到旋转矩阵第一列。

$$
a=R_{\rm head}e_x
=\frac{[r_1,r_2,r_3]^\top}{\sqrt{r_1^2+r_2^2+r_3^2}}.
$$

### 4.2 为什么取负角？如何直接用 r1、r2 得到 Q？

令 $\rho=\sqrt{r_1^2+r_2^2}$。当 $\rho>0$ 时，把前方投影到 XY 平面并归一化，得到

$$
\hat a=\frac{1}{\rho}\begin{bmatrix}r_1\\r_2\\0\end{bmatrix}
=\begin{bmatrix}\cos h\\\sin h\\0\end{bmatrix},
\qquad h=\operatorname{atan2}(a_y,a_x)=\operatorname{atan2}(r_2,r_1).
$$

要让水平前方指向机器人 +X，目标航向必须是 0。绕 Z 转动 $\theta$ 后，

$$
R_z(\theta)\hat a=
\begin{bmatrix}\cos(h+\theta)\\\sin(h+\theta)\\0\end{bmatrix}
=\begin{bmatrix}1\\0\\0\end{bmatrix}.
$$

所以 $h+\theta=0\pmod{2\pi}$。代入 $\theta=-h$，得到

$$
Q_{\rm head}=R_z(-h)=
\begin{bmatrix}\cos h&\sin h&0\\-\sin h&\cos h&0\\0&0&1\end{bmatrix}
=\begin{bmatrix}r_1/\rho&r_2/\rho&0\\-r_2/\rho&r_1/\rho&0\\0&0&1\end{bmatrix}.
$$

脚本记录的 `yaw_deg` 是 h，实际应用的转角是 −h。Q 保持竖直分量不变，因此对齐的是水平投影。转换后的 state 和 action 各保留双手 20 维。

### 4.3 两个数值例子

**Episode 4** 的首帧头显 +X 约为 `[0.844151, 0, -0.536106]`。虽然头显朝下倾斜，水平投影已经指向 +X，所以 $h\approx0^\circ$，$Q\approx I_3$。

**假设首帧航向为 +30°**，水平单位向量为 $[\sqrt{3}/2,1/2,0]^\top$。代入后可以直接验算转角的符号。

$$
Q\hat a=
\begin{bmatrix}
\sqrt{3}/2&1/2&0\\
-1/2&\sqrt{3}/2&0\\
0&0&1
\end{bmatrix}
\begin{bmatrix}\sqrt{3}/2\\1/2\\0\end{bmatrix}
=\begin{bmatrix}1\\0\\0\end{bmatrix}.
$$

### 4.4 用 Python 复算

下面用两个方向验算。已有原始首帧时，运行 `Q = head_q(gf.pose9_to_matrix(first[20:29])[:3, 0])`。示例额外检查了水平投影长度，原脚本的 [heading()](../examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py#L107-L109) 直接调用 `atan2`。

```python
import numpy as np
from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame as gf

def head_q(forward):
    x, y, _ = forward
    if np.hypot(x, y) < 1e-8:
        raise ValueError("头显前方接近竖直，无法可靠估计航向")
    h = np.arctan2(y, x)
    c, s = np.cos(h), np.sin(h)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

np.testing.assert_allclose(head_q([0.844151, 0, -0.536106]), np.eye(3))
v = np.array([np.sqrt(3) / 2, 0.5, 0])
np.testing.assert_allclose(head_q(v) @ v, [1, 0, 0], atol=1e-12)
```

## 5. 为什么整段共用一个 Q？

世界轴之间的关系固定，随时间变化的是夹爪在世界系中的位姿。对每只手分别取录制起点 $(p_0,R_0)$ 和机器人起点 $(p_h,R_h)$。整段每个目标都使用同一个 Q。

$$
p_{\rm target}=p_h+Q(p_t-p_0),\qquad
R_{\rm target}=Q(R_tR_0^\top)Q^\top R_h.
$$

代入首帧就得到机器人起点，无论 Q 是多少。因此只检查首帧位置和姿态无法验证 Q，需再检查一个已知的水平运动方向。

[底层函数](../examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py#L123-L140)统一执行 `rot_z(-yaw)`。[直接回放](../examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L170-L181)传入 `-θ`，离线转换传入 `h`，分别得到上面的两个 Q。
