# 门控线性递归层 · 分片训练核验台

面向“门控线性递归（gated linear recurrence）分片训练 / 拼包（packing）”的
**带边界样例核验台**：按整数片号交 / 换 / 删非空片，正确处理乱序到达与 0/1 填充；
在原单链接口之上新增**拼包切点**（按整数片号增删，各切点开新段、段内从初态起算、
反传不过切点、无有效步段跳过，主区/查片/单步 GD 按**有效段段均损的均值**计）
与**初态岭校准**（有限 λ≥0 的闭式最优 z 回写）；单步梯度下降更新初态，
并对损失、初态梯度、选片状态与门控/输入梯度做可复现的数值核验；同时以增量摘要
（Treap + 仿射/二次 monoid + 段聚合）保证定长下交、换、删、交换、更初态、
查片、切点增删与校准不随片数线性扫描全链。**零第三方依赖**，仅需 Python 3.11
标准库；提供 Docker Compose 一键启动。

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

页面右上角：点击 **“① 一键载入题面边界样例”** 即按题面顺序（先 2 号片、再 1 号片，
乱序）载入并自动展示 1 号片核验结果；点击 **“② 拼包切点样例（切3、4）”** 载入新一轮
拼包边界样例（原样例 + 4 号片 `(1,0.5,0,3)`，切点 `[3,4]`），自动展示 4 号片
门控梯度 `-2`，并可在左列“初态校准”填入 `λ=0.5` 一键回写 `z=2.707904`、
校准后均损 `1.062433`。也可以在页面左侧设置维数/初态、用步骤编辑器交片、
在中列管理切点与分段、点击选片查看逐行状态与梯度。

运行完整核验套件（11 项核心对拍 + 3 项规模/内存断言 + 21 项 HTTP 契约，共 35 项）：

```bash
docker compose run --rm verify
# 报告同时写入宿主机 ./reports/verification-report.json
```

对已经 `docker compose up` 起好的服务做 HTTP 端到端核验：

```bash
docker compose run --rm verify \
  python scripts/verify.py --base-url http://bench:8000 \
    --report /app/reports/http-report.json
```

无 Docker 时本地等价运行（Python 3.11+）：

```bash
python3 scripts/verify.py                 # 全量核验（自动在进程内起临时 HTTP 服务）
python3 -m app.server --port 8000         # 只启动核验台服务
python3 app/scale_bench.py                # 只跑规模/内存基准，输出 JSON
```

## 语义与题面边界样例（已逐位核验）

- 会话维数 `D` 与有限初态 `s0`（长度 D）；每个整数片号 `sid` 对应一个非空片，
  片内步骤按提交顺序排列。
- 每步 `(flag, gate, input, target)`：`flag∈{0,1}`；`flag=1` 为有效步，
  有效门控每个分量必须 **∈ [0,1]**；`flag=0` 为填充位，**整条跳过**，
  查片时该行状态与梯度一律出 `0`；填充步的门控/输入/目标只需有限
  （样例填充行门控为 `9` 即依赖此规则）。
- 所有数值必须有限（拒绝 NaN/Inf）；向量长度必须等于 D；非法输入、
  删/换未知片、空片、无有效步时的 GD 更新一律**拒收且保持现态**。
- 有效步按 **(片号升序, 片内顺序)** 串联，各维独立：

  ```
  s_t = gate_t ⊙ s_{t-1} + input_t,   s_{-1} = s0
  l_t = 1/2 · Σ_d (s_t[d] - target_t[d])²
  L̄   = (1/N) · Σ_t l_t                # 显示“有效步均损”
  ```

  页面与 API 中的初态梯度、门控梯度、输入梯度均为对 **均损 L̄** 的梯度
  （这是题面 `-0.12` 与 GD `2.03` 的关键）。

题面样例（D=1, s0=2；先交 2 号 `(1,0.8,-1,2)`，再交 1 号
`[(1,0.5,1,1),(0,9,9,-9)]`，第二行是填充）手算：

| 量 | 计算 | 结果 |
|---|---|---|
| 有效链 | 步1(1号)：s₁=0.5·2+1=**2**，l₁=0.5·(2−1)²=0.5；步2(2号)：s₂=0.8·2−1=**0.6**，l₂=0.5·(0.6−2)²=0.98 | 均损 (0.5+0.98)/2 = **0.74** ✅ |
| 1号首步 ∂L̄/∂g₁ | ∂L/∂g₁ = (s₁−y₁)·s₀ + (s₂−y₂)·g₂·s₀ = 1·2 + (−1.4)·1.6 = −0.24；除以 N=2 | **−0.12** ✅ |
| ∂L̄/∂s₀ | ∂L/∂s₀ = (s₁−y₁)·g₁ + (s₂−y₂)·g₂g₁ = 0.5 − 0.56 = −0.06；除以 2 = −0.03 | GD lr=1：s₀′=2−1·(−0.03)=**2.03** ✅ |
| 更新后均损 | s₁′=2.015（l=0.5151125），s₂′=0.612（l=0.963272）；均值 | **0.73919225** → 题面 `0.739192`，差 2.5e-7 ≤ 1e-6 ✅ |

## 拼包切点与初态校准（新增语义，原接口完全兼容）

拼包（packing）把多个样本段放进同一条有序片流；若仍用单链递推，边界处会
**跨段串改状态与梯度**，且全局按有效步平均会让长样本段压过短样本段。本台新增
切点分段，`cuts=[]` 时与上面的原单链语义逐位等价（全部片即唯一首段，K=1）。

### 切点分区规则

- 切点是按**整数片号**增删的升序去重列表；按片号轴做半开区间划分：
  首段为 `sid < c₁`（**首切点前归首段**）；切点 `c_j` 开启新段
  `[c_j, c_{j+1})`（片号恰等于切点的片归入新开段）；末段为 `sid ≥ c_K`。
- 切点可以落在尚无片的片号上（样例切 `3` 时没有 3 号片），由此产生的
  **无有效步段跳过**，不计入有效段数 K。
- 每个有效段都从**当前初态 `s0`** 独立起算；段内前向/反向不越过切点。
- 主区 KPI、查片梯度、单步 GD 与校准统一使用
  `J = (1/K) Σ_k (L_k/n_k)` —— **各有效段段均损的均值**（段内按自己的
  有效步数 n_k 归一，段间再等权平均）；显示有效段数 K 与每段段损，
  无有效段时损失/梯度为 `null`，页面留空。
- 生命周期：`POST /api/config`（重置会话）**清空切点**；
  `POST /api/initial`（仅改初态）与校准**保留切点**。
- 拒收保态：新增已存在的重号切点 → 409；删除不存在的未知切点 → 404；
  非整数/超安全整数范围 → 400；任何拒收都不改动引擎状态。

### 新一轮边界样例（已逐位核验）

在原样例（D=1, s0=2；2 号 `(1,0.8,-1,2)`；1 号
`[(1,0.5,1,1),(0,9,9,-9)]`）之外交 **4 号片 `(1,0.5,0,3)`**，下切点
**`[3,4]`**：

| 段区间 | 片 | nₖ | 段内递推（均从 s0=2 起） | 段均损 mₖ |
|---|---|---|---|---|
| `[−∞, 3)` | {1,2} | 2 | 步1：s=0.5·2+1=2，l=0.5；步2：s=0.8·2−1=0.6，l=0.98 | **0.74** |
| `[3, 4)` | （无片） | 0 | 空段，跳过 | — |
| `[4, +∞)` | {4} | 1 | s=0.5·2+0=1，l=½(1−3)²=2 | **2.0** |

- 主区 `J(2) = (0.74 + 2.0)/2 =` **1.37** ✅；有效段数 K=2。
- 4 号片在独立段 `{4}`（n₄=1）中，J 对其门控的权重为 `1/(K·n₄)=1/2`：
  `∂J/∂g₄ = ½·(s₄−y₄)·s0 = ½·(1−3)·2 =` **−2** ✅（`GET /api/shards/4`）。
- 段指标二次系数（逐维）：`Hbar=0.2275, bbar=−0.97`
  （`Hbar=½(0.41/2+0.25/1)`，`bbar=½(−0.88/2+(−1.5)/1)`）。

### 初态校准（岭正则闭式解）

对有限 `λ≥0`，求使

```
z* = argmin_z  J(z) + 0.5·λ·‖z − s0‖²
```

最小、且在多解时距现初态 `s0` 最近的 z，并把 z* **回写为新初态**
（切点/分片不变）。J 关于 z 是凸二次，逐维闭式：

```
z*_d = (λ·s0_d − bbar_d) / (Hbar_d + λ)
```

`λ>0` 严格凸、解唯一；`λ=0` 且 `Hbar_d=0`（所有有效门控全 0，J 与 z 无关）
时取 `z*_d = s0_d`（距现初态最近）。λ 必须是有限非负数，否则 400 拒收；
无有效段的“空校准”409 拒收且初态保持。

题面 `λ=0.5`、锚点 s0=2：

```
z* = (0.5·2 − (−0.97)) / (0.2275 + 0.5) = 1.97/0.7275 = 2.70790378… → 2.707904 ✅
J(z*) = 1.06243284… → 1.062433（与题面值差 1.6e-7 ≤ 1e-5）✅
```

### 大 Δ 协调平移的数值稳定性

核验套件含专门的平移不变性检查：把初态加 Δ、所有目标加 Δ、每个有效步输入加
`(1−g)Δ`（`|Δ|≤1e8`，含 D=3 向量 Δ）。该协调变换使每个状态与目标同步平移、
残差不变。二次摘要直接求值在 ~1e16 量级的抵消下会丢精度，因此
`Engine.metric_scalar` 检测到二次项尺度超阈值时自动回退到**逐段显式前向+反向**
稳定路径；实测平移前后均损/初态梯度最大偏差 **3.1e-9 ≤ 1e-6**。

## HTTP API

所有请求/响应均为 JSON（静态页面除外）；错误响应为
`{"ok":false,"error":"...","status":4xx}`，且任何被拒收的变更都不会改动引擎状态。

| 方法与路径 | 说明 |
|---|---|
| `GET /api/health` | 健康检查与当前仪表盘摘要（含 `cuts/segment_count`） |
| `GET /api/state` | 完整视图：`dim/initial/initial_grad/avg_loss/valid_steps/shard_count/cuts/segment_count/segments[]/shards[]`；无有效段时 `avg_loss`、`initial_grad` 为 `null`（前端显示“空/—”）；`segments[]` 含每个区间的 `lo/hi/shard_count/valid_steps/mean_loss/total_loss/valid_index`（空段 `mean_loss=null`） |
| `POST /api/config` | `{dim, initial:[...]}`：设维数+有限初态并重置（**清空分片与切点**）；先全量校验后落状态 |
| `POST /api/initial`（或 `PUT`） | `{initial:[...]}`：仅重置初态，**保留分片与切点** |
| `POST /api/gd` | `{lr: 1.0}`：正步长单步 GD 更新初态（梯度为分段 J 的梯度）；空链/非法 lr 返回 409/400 且保态 |
| `GET /api/cuts` | `{cuts, segment_count, segments[]}`：切点列表与分段/段损视图 |
| `POST /api/cuts` | `{sid: c}`（别名 `cut/c/cut_sid/id`）新增切点；重号 409、非法整数 400；或 `{cuts:[...]}` 批量设置（去重校验，任一非法整单拒收） |
| `POST /api/cuts/<c>/add`、`POST /api/cuts/<c>/remove` | 切点增/删的显式动作别名 |
| `DELETE /api/cuts/<c>` | 删除切点；未知切点 → 404 拒收保现态 |
| `POST /api/calibrate`（别名 `/api/calibration`、`/api/initial/calibrate`） | `{lambda:0.5}`（别名 `lam/λ/reg/regularization/weight`，缺省 0）：闭式求 z* 并回写初态；返回 `z_before/z_after/loss_before/loss_after/objective_after/dashboard`；非法 λ 400、空校准 409 保态 |
| `GET /api/shards` | 按片号升序的分片元数据 `[{sid,steps,valid_steps}]` |
| `GET /api/shards/<sid>` | 选片核验：逐原始行返回 `flag/gate/input/target/state/gate_grad/input_grad/valid`，填充行数值全 0；另含 `incoming/outgoing/global_valid_steps` 与分段字段 `cut_lo/cut_hi/valid_segment_index/segment_count/segment_valid_steps/segment_denominator`（梯度按 `K·nₖ` 归一、段内截断） |
| `POST /api/shards/<sid>/submit` | `{steps:[...]}`：交片（新增）；片号已存在 → 409 |
| `POST /api/shards/<sid>/replace` | `{steps:[...]}`：换片（整体替换）；未知片号 → 404 |
| `PUT /api/shards/<sid>` | `{steps:[...]}`：交/换合一（upsert） |
| `DELETE /api/shards/<sid>` | 删片；删未知片 → 404 拒收保现态 |
| `POST /api/shards/swap` | `{a,b}`：交换两个**已存在**片号的内容（键不变、串联序随片号；所在段聚合自动刷新） |
| `POST /api/demo/canonical` | 一键复现原题面样例（无切点，损 0.74 / -0.12 / 2.03），返回完整 state 与两片 inspection |
| `POST /api/demo/packing` | 一键复现拼包切点样例（原样例+4号 `(1,0.5,0,3)`，切点 `[3,4]`，J=1.37、g4=-2）；可选 `{"calibrate": true}` 顺带执行 λ=0.5 校准；返回 state 与 1/2/4 号 inspection |
| `POST /api/selfcheck` | 在独立引擎上运行 11 项核心核验，返回逐项 PASS/FAIL（不影响当前会话） |

步骤行支持两种写法（D=1 时向量可写标量）：

```json
[1, 0.8, -1, 2]
[1, [0.5, 0.5], [1, 0], [1, -1]]
{"flag": 1, "gate": [0.5, 1.0], "input": [1, 0], "target": [2, -1]}
```

curl 示例（复现题面）：

```bash
B=http://localhost:8000
curl -X POST $B/api/demo/canonical                      # 载入样例，看 avg_loss=0.74
curl $B/api/shards/1                                    # 1号首步 gate_grad=-0.12
curl -X POST $B/api/gd -H 'Content-Type: application/json' -d '{"lr":1}'
# → initial=[2.03...]，avg_loss=0.73919225...
```

拼包切点样例（新语义）：

```bash
B=http://localhost:8000
curl -X POST $B/api/demo/packing -H 'Content-Type: application/json' -d '{}'
# → state.avg_loss=1.37, segment_count=2, cuts=[3,4]
#   inspect_shard_4.rows[0].gate_grad[0] = -2
curl -X POST $B/api/cuts -H 'Content-Type: application/json' -d '{"sid":2}'   # 加切点
curl -X DELETE $B/api/cuts/2                                                    # 删切点
curl -X POST $B/api/calibrate -H 'Content-Type: application/json' -d '{"lambda":0.5}'
# → z_after=[2.70790378...], loss_after=1.06243284...
```

## 实现与复杂度

每片的有效步序列被压缩为一个摘要 `Summary=(n, P, q, H, b, C2)`（全部为
D 维 `array('d')` 紧凑双精度）：

- 前向仿射：`s_out = P⊙s_in + q`，`P=∏ g`，`q=Σ x_j·∏_{u>j} g_u`；
- 损失二次型：`L_seq(z)=½ Σ_d (H_d z_d² + 2 b_d z_d + C2_d)`，
  故 `∂L_seq/∂z = H⊙z + b`，均损梯度再除以 N。

两段序列 A、B 的复合是 O(D) 的结合 monoid（见 `app/engine.py:compose`）。
以整数片号为键的随机 Treap 每个节点保存“左子树摘要 + 本片摘要 + 右子树摘要”，
并额外维护子树片数 `sz` 与最小/最大片号 `mn/mx`，使任意半开片号区间
`[lo,hi)` 的摘要可在 O(D·log M) 内取得（完整覆盖的子树直接用 `agg`）。

切点分区在 Treap 之上维护增量段聚合：每个区间键 `(lo,hi)` 缓存其段 Summary，
并把各有效段的归一化系数 `H_k/n_k、b_k/n_k、C2_k/n_k` 累加到
`_sum_H/_sum_b/_sum_C`，同时计数有效段 K。加切点 = 一次区间分裂
（两个区间查询）+ O(D) 聚合替换；删切点 = 合并相邻两段；分片交/换/删/交换
只刷新受影响片所在的那一个段。仪表盘、GD 与校准直接读聚合系数：
`Hbar=Σ(H_k/n_k)/K` 等，故均损/初态梯度/校准闭式解都是 O(D)。

| 操作 | 复杂度（M=片数，K=切点数，k=片内步数） |
|---|---|
| 交 / 换 / 删 | O(D·log M) + 所在段刷新 O(D·log M) |
| 交换两片 | 两次换片 + 两个段刷新，O(D·log M) |
| 更初态（单步 GD） | O(D)（段聚合已就绪，不扫链） |
| 加 / 删切点 | O(D·log M)（区间分裂/合并）+ O(K) 有序表插入（C 级 memmove，与 M 无关） |
| 初态校准 | O(D) 闭式解 + 两次 O(D) 指标求值 |
| 查片（含分段） | 段内前缀/后缀区间摘要 O(D·log M) + 本片局部前向/反向 O(D·k) |
| 列全部片 / 全部段损 | O(M) / O(K·D)（仅 `GET /api/state` 列表展示需要） |

查片反向时，用**段内**后缀摘要把“下游损失对本片输出 w 的梯度”算成
`H_suf⊙w + b_suf`，再在本片内做局部反向，归一化分母为 `K·n_k`，因此
**不需要重扫其它万片、反传也不越过切点**；填充行在进入摘要前即被剔除，
其任意取值不可能污染状态或梯度。仅当二次式求值检测到大尺度抵消（如 |Δ|≈1e8
的协调平移）时，主区指标才回退到逐段显式递推的稳定路径（核验小场景触发，
规模基准不触发）。

## 核验结果（本机实测，`reports/verification-report.json`，35/35 PASS）

- 原题面数值：均损 `0.74`、1 号首步门控梯度 `-0.1200000000000001`、
  lr=1 后初态 `2.0300000000000002`、更新后均损 `0.7391922499999999`。
- **拼包新样例**：切 `[3,4]` → K=2、J=`1.37`、4 号门控梯度 `-2.0`；
  λ=0.5 校准 `z*=2.707903780…`（页面六位 `2.707904`）、
  校准后 J=`1.062432836…`（题面 `1.062433`，差 1.6e-7 ≤ 1e-5）。
- 300 组原链随机场景（D≤5、乱序片号含负数/空档、35% 填充、门控 0/1/随机、
  越界填充值）对独立暴力全链前向+反向：最大偏差 **7.1e-15**（阈值 1e-9）；
  乱序提交 vs 有序提交最大偏差 **5.7e-14**（阈值 1e-12）。
- **250 组切点分段随机场景**（切点可落在空号/负号、乱序增删、制造空段、
  D≤5、含填充与全 0 门控）对独立分段暴力参考：均损/初态梯度/逐片逐行
  门控与输入梯度最大偏差 **1.42e-14**（阈值 1e-9）。
- 切点增删复原、加切分裂/删切合并、改填充（1e6 垃圾值+加填充行）、
  增删全填充片、换片复原：全量数值签名最大偏差 **0**（复原阈值 1e-12）。
- **大 Δ 协调平移**（Δ=±1e8 及随机值，D=1 与 D=3 向量）下均损与初态梯度
  相对原值/暴力参考最大偏差 **3.13e-9 ≤ 1e-6**（稳定回退路径）。
- 校准数学：λ=0 闭式点 `388/91=4.263736…`；全 0 门控退化场景 λ=0/2 均
  保持现初态；非法 λ（负/NaN/Inf/字符串/布尔）、空校准、重号/未知/非法
  切点全部拒收且前后签名完全一致；重置清空切点、仅改初态保留切点。
- 规模（D=16，M=10000，每片 4 步，子进程 RSS）：建片内存增量
  **41.09 MiB ≤ 64 MiB**（RSS 11.7→52.8 MiB）；**再加 2000 个定长均段
  切点（每段 5 片×4 步）并跑完切点操作/校准，全场景增量 46.75 MiB、
  切点特性增量 5.66 MiB，均 ≤ 64 MiB**（RSS 52.8→58.5 MiB）。
- 延迟中位数（1k 片/200 切点 → 10k 片/2000 切点，倍率）：
  加切点 0.89→1.04 ms（×1.17）、删切点 0.44→0.46 ms（×1.07）、
  分段查片 1.12→1.21 ms（×1.08）、校准 0.085→0.074 ms（×0.87）；
  原有操作查片/换/交/删/交换/GD 倍率 0.44–1.16。对照：朴素全链
  前向+反向扫描约 **545 ms**。
- HTTP 端到端 **21 项契约全部 PASS**（含原题面四项、拼包数值、切点增删/
  重号/未知拒收、校准数值与非法 λ 保态、静态页面、`/api/selfcheck`
  返回 11/11）；命令行总计 **35 项检查全部通过**，报告见
  `reports/verification-report.json`。

> 数值随机器/负载有毫秒级波动，核验脚本对倍率（≤4）与绝对延迟（≤25ms，
> 校准 ≤10ms）留有充分余量；内存与数值阈值为硬性断言。

## 目录结构

```
/workspace
├── Dockerfile                # python:3.11-slim，零 pip 依赖
├── docker-compose.yml        # bench 服务 + verify（profile）核验服务
├── .dockerignore
├── README.md
├── requirements.txt          # 仅注释：无第三方依赖
├── app/
│   ├── engine.py             # 校验、Summary monoid、Treap、切点分段聚合、校准、题面样例
│   ├── selftest.py           # 原链/分段暴力参考 + 11 项核心检查
│   ├── scale_bench.py        # 16维/万片/4步 + 2000切点 内存与缩放基准（JSON）
│   ├── server.py             # stdlib HTTP 服务 + 静态托管 + 路由（含 cuts/calibrate）
│   └── web/                  # 原生 HTML/CSS/JS 核验台界面（切点/分段/校准面板）
│       ├── index.html
│       ├── styles.css
│       └── app.js
├── scripts/
│   └── verify.py             # 总核验：11 核心 + 规模子进程 + 21 HTTP 契约（35 项）
└── reports/                  # 核验 JSON 报告（Compose 卷映射）
```

## 验收条款对照

### 原平台条款（兼容保留）

| 任务要求 | 落实位置 |
|---|---|
| 设维数与有限初态重置 | `POST /api/config`、页面“重置会话”；`engine.reset_session`（同时清空切点） |
| 整数片号交/换/删非空片，0/1 标志与有限门控/输入/目标，有效门控∈[0,1] | `engine.parse_steps/_parse_row`，API 三类动作 |
| 正步长单步 GD 更初态 | `Engine.apply_gd`、`POST /api/gd`（分段 J 梯度） |
| 有效步按片号及片序串联；状态=门控乘前步（首步乘初态）加输入；步损=半平方和 | `engine` 递推与 `selftest.brute_force` 独立对拍 |
| 显示有效步均损、初态及梯度 | `GET /api/state`、页面 KPI/向量卡（无切点时与原语义逐位等价） |
| 选片查状态与门控、输入梯度；填充跳过出 0；无有效步留空 | `Engine.inspect`、`GET /api/shards/<sid>`、右列表格 |
| 非法/删未知片/空步更新拒收保现态 | `RejectError` + 先校验后变更 + 核验脚本逐路径快照比对 |
| 切合/乱序/增删全 0 片/改填充 ≤1e-9；删片复原 ≤1e-12 | `selftest.check_conformance_random / check_padding_and_zero_shards` |
| 定长交换删、更初态、查片不随片数线性变慢 | Treap 摘要 + `scale_bench` 1k/10k 倍率断言 |
| 16 维万片 4 步内存增 ≤64 MiB | `scale_bench` 子进程 VmRSS 断言（实测 41.1 MiB） |
| 原题面数值 0.74 / -0.12 / 2.03 / 0.739192(≤1e-6) | `check_canonical` + HTTP 契约 + 一键样例① |
| Docker Compose 启动 | `docker-compose.yml`（`bench`）与 `verify` profile |

### 本轮拼包切点 / 初态校准条款

| 任务要求 | 落实位置（核验） |
|---|---|
| 兼容原接口；网页加拼包切点与初态校准 | 原路由/字段全部保留（仅增量字段）；`web/` 新增切点卡、分段表、校准卡、样例② |
| 按整数片号增删切点；重置清空、仅改初态保留 | `Engine.add_cut/remove_cut/set_cuts`、`POST/DELETE /api/cuts`；`reset_session` 调 `_reset_partition`，`reset_initial/calibrate` 不动 `cuts`；`check_calibration_math_and_rejects` |
| 各切点开新段（首切点前归首段）；段内从初态起算、反传不过切点；无有效步段跳过 | `_interval_keys/_range_query/inspect`；分段暴力 `brute_force_segments` 250 组对拍（最大 1.4e-14） |
| 主区、查片、单步更新按有效段均损的均值计；显示有效段数与段损；空时留空 | `Engine.segment_metric/metric_scalar`（J=Σmₖ/K）、`dashboard.segment_count`、`state_view.segments[]`；页面 KPI K 与分段表；`null`→“空/—” |
| 有限 λ≥0 求 J+0.5λ‖z−初态‖² 最小且距现初态最近的 z 回写 | `Engine.calibrate_initial` 闭式解（含 λ=0 退化最近解）、`POST /api/calibrate`、页面校准卡 |
| 重号、未知、空校准或非法拒收保原状 | 409 重号切点 / 404 未知切点 / 409 空校准 / 400 非法 λ 与非整数切点；快照比对检查 |
| 不拆有效步增删切点或改填充差 ≤1e-9；增删复原差 ≤1e-12 | `check_segment_random_conformance`、`check_cut_restore_and_padding`（实测 0 / 1.4e-14） |
| 初态目标加 Δ、有效输入加 (1−门控)Δ（\|Δ\|≤1e8）时均损与初态梯度差 ≤1e-6 | `check_large_delta_gauge` + `metric_scalar` 稳定回退（实测 3.1e-9） |
| 定长均段下增删切点、改查片与校准不随片数线性增；16维万片4步2千切点内存增 ≤64MiB | `scale_bench.profile_cut_ops` + `verify.run_scale_checks`（倍率 0.87–2.74；全场景 46.75 MiB） |
| 原样例交 4 号 (1,0.5,0,3) 切 3、4 → 2 段、损 1.37、4号门控梯度 -2；λ=0.5 → 2.707904、损 1.062433(≤1e-5) | `PACKING_DEMO/load_packing_demo`、`check_packing_canonical`、HTTP 拼包契约、页面样例②（jsdom 交互实测通过） |
| 核验台可通过 Docker Compose 启动 | `Dockerfile`（python:3.11-slim 零依赖）+ `docker-compose.yml`（bench 健康检查 + verify）；本机以 `python -m app.server` 与 35 项核验等价验证 |
