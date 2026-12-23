# XTac-UMI 工具坐标系与世界坐标系：从 r1～r6 读出指尖方向

在 XTac-UMI `mirrored-v1` 原始录制中，**工具 +X 轴沿夹爪指向指尖。** 因此，要知道这一帧指尖朝向哪里，取旋转矩阵的第一列 `R[:, 0]` 即可。它是 `[r1, r2, r3]` 归一化后的结果。

[回放代码](../examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L73-L76) 明确指定了两套工具轴。Python 列索引从 0 开始。

| 数据来源 | 指向指尖的工具轴 | 代码常量 | 在各自世界系中的方向 |
|---|---|---|---|
| XTac-UMI 原始录制 | +X | `_UMI_FINGERTIP_AXIS = 0` | `R_umi[:, 0]` |
| forward-04 的 Flexiv TCP | +Z | `_FLEXIV_FINGERTIP_AXIS = 2` | `R_flexiv[:, 2]` |

左右手都遵循这套[轴向映射](../examples/xtac_umi_bi_flexiv_rizon4_rt/gripper_frame.py#L13-L19)。比较两边的方向数值时，还需将它们转换到同一世界系。

## 公式里的两个 v 分别是什么？

$$
{}^W\mathbf v = {}^W R_T\,{}^T\mathbf v
$$

想象在夹爪上画一支从夹爪根部指向指尖的箭头。固定这一帧，分别沿工具轴和世界轴测量这支箭头的三个分量，就得到下面两组数。

| 符号 | 含义 |
|---|---|
| ${}^T\mathbf v$ | 箭头沿工具 X、Y、Z 轴的分量。若箭头长度为 1，指向指尖，就写成列向量 $[1,0,0]^\top$。 |
| ${}^W\mathbf v$ | 同一支箭头沿录制世界 X、Y、Z 轴的分量。夹爪转动时，这三个数通常会变化。 |
| ${}^W R_T$ | 工具系 T 相对于世界系 W 的朝向。它把工具系分量转换成世界系分量。 |

左上角的 $T$ 是工具系标签，右上角的 $\top$ 表示转置。代码中令 `R = R_umi`，则 `v_world = R @ v_tool`，反向转换为 `v_tool = R.T @ v_world`。

## 为什么第一列就是指尖方向？

把旋转矩阵的三列分别记作 $\mathbf x,\mathbf y,\mathbf z$，它们是三根工具单位轴在世界系中的坐标。矩阵乘法就是按工具系分量加权求和。

$$
R\begin{bmatrix}a\\b\\c\end{bmatrix}
= a\mathbf x+b\mathbf y+c\mathbf z
$$

代入指尖方向 $[1,0,0]^\top$，只剩第一列。若换成 Flexiv 的 $[0,0,1]^\top$，就只剩第三列。

原始位姿为 `[px, py, pz, r1, r2, r3, r4, r5, r6]`。[pose9_to_matrix()](../examples/xtac_umi_bi_flexiv_rizon4_rt/gripper_frame.py#L22-L51) 将前三个旋转分量归一化得到 X 轴，再将后面三个分量正交化、归一化得到 Y 轴，最后用 X × Y 得到 Z 轴。具体计算见[位姿附录](xtac_umi_pose9_appendix_zh.md)。

## 实例：沿指尖方向移动 1 cm

取[拾放录制示例](xtac_umi_retarget_zh.md#从原始-action-取出-p-和-r)中 Episode 4 的左手目标 `actions[499]`。在这个姿态下，假设 TCP 沿工具 +X 平移 1 cm，姿态保持不变。以下代码可在仓库根目录运行。

```python
import numpy as np
from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame as gf

pose = np.array([0.303572, 0.181356, -0.365332,
                 0.463395, -0.480947, -0.744281,
                 -0.842935, -0.498328, -0.202804])
T = gf.pose9_to_matrix(pose)
R, p = T[:3, :3], T[:3, 3]

v_tool = np.array([1., 0., 0.])  # 指向指尖的单位向量
v_world = R @ v_tool
delta_world = 0.01 * v_world     # 世界系位移，单位为米
p_new = p + delta_world          # 平移后的 TCP 位置

print("指尖方向", v_world)
print("世界系位移（毫米）", delta_world * 1000)
np.testing.assert_allclose(v_world, R[:, 0])
np.testing.assert_allclose(R.T @ v_world, v_tool, atol=1e-12)
np.testing.assert_allclose(np.linalg.norm(delta_world), 0.01)
```

世界系中的指尖方向约为 `[0.4634, -0.4809, -0.7443]`。因此这 10 mm 位移沿世界 X、Y、Z 轴的分量分别约为 **+4.63、−4.81、−7.44 mm**。这是假设的平移量，实际相邻帧的位移需要从两帧 TCP 位置相减得到。

**方向、位移和点的位置要分开。** 方向和位移只乘 `R`。若已知某个指尖点相对 TCP 原点的工具系坐标 `q_tool`，它的世界系位置为 `q_world = p + R @ q_tool`。仅知道指尖朝向还无法确定指尖点的位置。

## 和相对旋转有什么关系？

同一帧换坐标用 `R @ v_tool`。若要追踪固定在夹爪上的箭头从初始帧到目标帧如何转动，两帧共用同一个 `v_tool`。

```text
v_world_0 = R_0 @ v_tool
v_world_t = R_t @ v_tool
          = (R_t @ R_0.T) @ v_world_0
```

因此正文的 `R_t @ R_0.T` 将初始世界系方向转到目标世界系方向。若要描述目标工具系相对于初始工具系的朝向，则用 `R_0.T @ R_t`。
