# 为什么 forward-04 用 Flexiv TCP 的 +Z 计算指尖航向？

**夹爪从根部指向指尖的方向，在 forward-04 的 Flexiv TCP 坐标系中约定为 +Z，在 XTac-UMI `mirrored-v1` 工具系中约定为 +X。** 所以计算初始航向时，Flexiv 取旋转矩阵第三列，UMI 取第一列。

这里的 +Z 随夹爪转动。它可以朝前、朝下或朝侧面，与世界竖直轴没有固定的夹角。它描述两根手指向前伸出的方向，和两指相互靠近的开合方向是两个不同的几何量。

## 1. 谁决定哪根轴指向指尖？

可以把坐标系想成固定在夹爪上的三根带标签的箭头。夹爪几何形状决定哪边是指尖，安装关系和控制器采用的工具坐标系决定哪根箭头沿这个方向。TCP 原点的位置本身不能决定坐标轴的方向。

设 B 为机器人世界系，L 为法兰系，F 为当前 TCP 工具系。用左上标表示向量在哪个坐标系中表达。若已知从夹爪根部指向指尖的单位向量在法兰系中为 $d_L$，工具系相对于法兰系的旋转为 $^{L}R_F$，则

$$
d_F=({}^{L}R_F)^\top d_L,\qquad
{}^B R_F={}^B R_L\,{}^L R_F.
$$

forward-04 的代码采用 $d_F=e_z=[0,0,1]^\top$。换装夹爪或改变工具坐标系的旋转配置后，应重新核对 $d_F$。仅平移 TCP 原点而保持轴向不变，不会改变这个方向。

### +Z 的约定从哪里来？

本仓库历史提交 [`1c78916` 的 gripper_frame.py 第 14–27 行](https://github.com/HengdongTech/xense-openpi-tactile-tianji/blob/1c78916ae665e75a337bc2d6bda369c9c6533f36/examples/xtac_umi_bi_flexiv_rizon4_rt/gripper_frame.py#L14-L27) 记录了开发者采用这一约定的依据。按当时的说明，UMI 采集端的 `ee_transform.py` 将末端坐标系原点设在两指中点，+X 朝前。Flexiv 一侧则依据法兰到 TCP 的安装配置，将 +Z 视为朝前。原注释也明确说明，验证这项硬件约定需要仓库之外的安装或 CAD 数据。

| 版本 | UMI +X 对应 | UMI +Y 对应 | UMI +Z 对应 |
|---|---|---|---|
| 历史提交 `1c78916` | Flexiv +Z | Flexiv −Y | Flexiv +X |
| 当前 `mirrored-v1` | Flexiv +Z | Flexiv +X | Flexiv +Y |

两个版本对指尖轴的定义一致。涉及完整姿态时，当前数据应使用下方的 `mirrored-v1` 映射矩阵 C。仅验证指尖方向，无法区分这两个版本绕指尖轴的转角。

### 当前代码如何使用这项约定？

- [回放器的指尖轴常量](../examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L73-L76)指定 `_UMI_FINGERTIP_AXIS = 0`、`_FLEXIV_FINGERTIP_AXIS = 2`。Python 从 0 数列。
- [工具轴映射](../examples/xtac_umi_bi_flexiv_rizon4_rt/gripper_frame.py#L13-L19)把 UMI 的 +X、+Y、+Z 依次表示成 Flexiv 工具系的 +Z、+X、+Y。左右手共用该映射。
- [双手轴向测试](../examples/xtac_umi_bi_flexiv_rizon4_rt/policy_adapter_test.py#L116-L130)给两手设置不同姿态，检验 UMI +X 是否分别对应各自 TCP 的 +Z。

映射矩阵 C 的每列是一根 UMI 工具轴在 Flexiv 工具系中的坐标。用第一列就能验证这条约定。

$$
C=\begin{bmatrix}0&1&0\\0&0&1\\1&0&0\end{bmatrix},
\qquad C e_x=\begin{bmatrix}0\\0\\1\end{bmatrix}=e_z.
$$

### 如何用 CAD 和实际 TCP 配置独立验证？

取同一安装状态下夹爪根部中心和指尖中点在法兰系 L 中的坐标，分别记为 $p_{\rm root}^L$ 和 $p_{\rm tip}^L$。从根部指向指尖作差并归一化，再用控制器当前启用的 TCP 相对于法兰的旋转矩阵转换方向。

$$
d_L=\frac{p_{\rm tip}^L-p_{\rm root}^L}
{\lVert p_{\rm tip}^L-p_{\rm root}^L\rVert},
\qquad d_F=({}^L R_F)^\top d_L.
$$

若 $d_F=[0,0,1]^\top$，指尖方向就与工具 +Z 完全一致。实际测量可用点积 $d_F\cdot e_z$ 判断，接近 +1 表示同向，接近 −1 表示反向，接近 0 表示近似垂直。

**验证范围**：本次核对了历史说明、当前代码和测试定义，未找到可配套复算的 forward-04 实机法兰到 TCP 标定矩阵和夹爪 CAD 点位。下文用 home 四元数复算的是工具 +Z 在世界系中的朝向。单凭这个结果无法判断哪根工具轴沿实物指尖。

## 2. 为什么取旋转矩阵第三列？

令 $R_h={}^B R_F$ 表示机器人复位时的 TCP 朝向。把工具系中的指尖单位向量变换到机器人世界系即可。

$$
f=R_h e_z=
\begin{bmatrix}
R_{11}&R_{12}&R_{13}\\
R_{21}&R_{22}&R_{23}\\
R_{31}&R_{32}&R_{33}
\end{bmatrix}
\begin{bmatrix}0\\0\\1\end{bmatrix}
=\begin{bmatrix}R_{13}\\R_{23}\\R_{33}\end{bmatrix}.
$$

数学下标从 1 开始，NumPy 从 0 开始，所以 `R_h @ [0, 0, 1]` 等于 `R_h[:, 2]`。求航向时把 f 投影到水平面，从世界 +X 朝 +Y 量角。

$$
\beta=\operatorname{atan2}(f_y,f_x)=\operatorname{atan2}(R_{23},R_{13}).
$$

若工具 +Z 恰好竖直，水平投影为零，航向无定义。接近竖直时航向对误差很敏感。

## 3. 从两种 home 格式恢复 +Z

### 实机状态为 6D 旋转

复位后读取的双手状态中，左手 TCP 用 `home[:9]`，右手用 `home[10:19]`。每只手的九维位姿为 `[px,py,pz,r1,r2,r3,r4,r5,r6]`。令 $a=(r_1,r_2,r_3)^\top$、$b=(r_4,r_5,r_6)^\top$。对有效、非共线的输入，[正交化后叉乘](xtac_umi_pose9_appendix_zh.md)得到的方向等于

$$
f=\frac{a\times b}{\lVert a\times b\rVert},\qquad
a\times b=\begin{bmatrix}r_2r_6-r_3r_5\\r_3r_4-r_1r_6\\r_1r_5-r_2r_4\end{bmatrix}.
$$

归一化对 x 和 y 除以同一个正数，不改变航向。因此可以手算

$$
\beta=\operatorname{atan2}(r_3r_4-r_1r_6,\ r_2r_6-r_3r_5).
$$

实际使用时让项目函数检查退化输入。叉乘顺序是 X × Y，交换顺序会把指尖方向反转。

```python
R_h = gf.pose9_to_matrix(home[:9])[:3, :3]
f = R_h[:, 2]
beta = np.arctan2(f[1], f[0])  # 弧度
```

### 离线配置为四元数

[forward-04 离线示例](xtac_umi_replay_zh.md#L41-L47)使用七维 `[px,py,pz,qw,qx,qy,qz]`。按[项目的转换顺序](../examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py#L83-L99)，先将四元数归一化为 $(w,x,y,z)$，再取旋转矩阵第三列。

$$
f=\begin{bmatrix}2(xz+wy)\\2(yz-wx)\\1-2(x^2+y^2)\end{bmatrix}.
$$

下面用左手示例复算，无需连接机器人。在仓库根目录运行即可。

```python
import numpy as np
from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame as gf

q = np.array([0.1771182418, -0.3903220892, 0.7184417844, -0.5478312969])
w, x, y, z = q / np.linalg.norm(q)
f = np.array([2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y)])
beta = np.degrees(np.arctan2(f[1], f[0]))
print("指尖方向", f, "航向（度）", beta)

# 用同一四元数的前两列构造 6D 输入，交叉验证第三列
a = [1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y)]
b = [2*(x*y - w*z), 1 - 2*(x*x + z*z), 2*(y*z + w*x)]
R_h = gf.pose9_to_matrix(np.r_[np.zeros(3), a, b])[:3, :3]
np.testing.assert_allclose(R_h[:, 2], f, atol=1e-12, rtol=0)
```

得到 $f\approx[0.682160,-0.648904,-0.337020]^\top$，所以 $\beta\approx-43.5688^\circ$。负的第三分量说明此刻工具 +Z 朝世界下方倾斜。

## 4. 从指尖航向到 Q

| 左手示例 | 工具系指尖方向 | 各自世界系中的指尖方向 | 水平航向 |
|---|---|---|---:|
| UMI 首帧 | +X | `R0[:, 0]` | −31.9823° |
| Flexiv 复位 | +Z | `Rh[:, 2]` | −43.5688° |

直接回放时，用 Flexiv 航向减去 UMI 航向并折回到半开区间 $[-\pi,\pi)$。左手估计约 −11.586°，右手约 −15.645°，取短弧中点得到公共角约 −13.616°。

**C 描述两个工具系的轴向对应，Q 描述两个世界系的水平对齐。** C 决定从哪一列读指尖方向，Q 由读取后的航向差估计。离线转换还可以从首帧头显估计 Q，详见[双手与头显的 Q 推导](xtac_umi_q_zh.md)。
