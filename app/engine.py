"""门控线性递归层 · 分片训练核验引擎（零第三方依赖）。

语义约定（与任务边界样例严格一致）
----------------------------------
* 会话有维数 ``D`` 与有限初态 ``s0``（长度 D）。
* 每个整数片号 ``sid`` 对应一个**非空片**；片内步骤按提交顺序排列。
* 每一步为 ``(flag, gate, input, target)``：
  - ``flag ∈ {0,1}``；``flag=1`` 为有效步，``flag=0`` 为填充位，整条跳过，
    查片时该行状态与梯度一律出 0；
  - ``gate/input/target`` 为 D 维有限向量（D=1 时允许直接写标量）；
  - 仅对有效步强制 ``gate[d] ∈ [0,1]``；填充步的门控可以是任意有限值
    （边界样例中填充行门控为 9 即依赖此点）。
* 有效步按 ``(片号升序, 片内顺序)`` 串联：

      s_t = diag(g_t) · s_{t-1} + x_t,   s_{-1} = s0
      l_t = 1/2 · Σ_d (s_t[d] - y_t[d])²

  展示损失为**有效步均损** ``L̄ = (1/N) Σ_t l_t``，N 为有效步总数；
  所有展示梯度均为 ``∂L̄/∂参数``（边界样例中 1 号片首步门控梯度 -0.12
  正是均损梯度：总损失梯度 -0.24 / N=2）。

拼包切点（新增语义，无切点时与上述原接口完全等价）
----------------------------------------------------
* 切点是按**整数片号**增删的升序去重列表 ``cuts=[c₁<…<c_K]``；切点 ``c_j``
  是新段的起点边界：片号 ``sid ≥ c_j`` 的片归入该段，直到下一切点；
  **首切点之前**（``sid < c₁``）的片归首段。切点允许落在尚无片的片号上
  （产生无有效步的空段，平均时跳过）；切点与已有片号相同也合法
  （该片归入新开段）。
* 每个段都从**同一个当前初态 ``s0``** 重新起算，段内前向/反向不越过切点；
  段 k 有 n_k 个有效步，段均损 ``m_k = L_k/n_k``。主区/查片/单步 GD/校准
  使用的指标是**有效段段均损的均值**

      J(z) = (1/Kv) · Σ_{k: n_k>0} L_k(z)/n_k,   Kv = 有效段数

  长段不再在均值中压过短段；无有效段时 ``avg_loss/initial_grad=None``
  （前端留空）。查片行梯度分母为 ``Kv·n_k``，段内下游摘要只取同段边界内的片。
* 切点增/删为 O(D·log M) 的 Treap 区间摘要分裂/合并加 O(D) 增量聚合；
  分片变更只刷新其所在段；仪表盘与校准读维护的
  ``Hbar=mean(H_k/n_k)``、``bbar=mean(b_k/n_k)`` 聚合，O(D)。
* 初态校准：对有限 ``λ≥0`` 求
  ``z* = argmin_z J(z) + 0.5λ‖z−s0‖²``（锚点为回写前现初态），逐维闭式
  ``z*_d = (λ·s0_d − bbar_d)/(Hbar_d + λ)``；``λ=0`` 且 ``Hbar_d=0``
  （J 与 z 无关）时取距现初态最近的 ``z*_d=s0_d``，随后回写为新初态
  （切点/分片保留）。重号切点、未知切点删除、空校准与非法 λ/整数一律拒收保态。
* 数值稳定：二次摘要直接求值在“巨大协调平移”（初态/目标加 Δ、有效输入加
  ``(1−g)Δ``，|Δ|≤1e8）下会灾难性抵消；``metric_scalar`` 检测到大尺度项时
  回退到逐段显式前向+反向稳定路径（核验对拍阈值 1e-6，实测约 3e-9）。

复杂度设计
----------
每片的有效步序列可压缩为一个仿射+二次摘要 ``Summary``：

* 前向：``s_out = P ⊙ s_in + q``，其中 ``P`` 为各门控累积乘积；
* 损失关于入态是二次型：
  ``L_sh(z) = 1/2 Σ_d (H_d z_d² + 2 b_d z_d + C2_d)``，
  因而 ``∂L_sh/∂z = H⊙z + b``。

摘要构成有序 monoid，复合为 O(D)。以片号为键的随机 Treap 每个节点保存
``左子树摘要 + 本片摘要 + 右子树摘要``：

* 交/换/删：O(D log M)；
* 交换两片：两次换片，O(D log M)；
* 更初态（单步 GD）：根摘要已就绪，O(D)；
* 切点增/删：区间摘要分裂/合并 O(D log M) + 段聚合 O(D)；校准：O(D) 闭式解；
* 查片：前缀/后缀摘要各 O(D log M)，再只对**本片**有效步做局部前向+
  反向，O(D·k)（k 为该片步数，定长下为常数）；分段查片的前后缀均以
  所属切点段为界。

因此定长场景下这些操作不随片数 M 线性扫描全链；内存使用紧凑
``array('d')`` 存放数值；2000 切点的段缓存仅增加数 MiB。
"""

from __future__ import annotations

import math
import random
import sys
from array import array
from bisect import bisect_right
from typing import Any, Optional

sys.setrecursionlimit(100_000)

# ---------------------------------------------------------------------------
# 拒收异常：任何非法输入 / 未知片 / 空步更新都抛出本异常，调用方不得改状态。
# ---------------------------------------------------------------------------


class RejectError(Exception):
    """操作被拒收；``status`` 为建议 HTTP 状态码。"""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# 输入归一化与校验
# ---------------------------------------------------------------------------


def _finite_float(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RejectError(f"{what} 必须是有限数值，收到 {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise RejectError(f"{what} 必须为有限数，收到 {value!r}")
    return result


def as_vector(raw: Any, dim: int, what: str) -> array:
    """把标量（仅 dim=1）或数值序列归一化为长度 dim 的 ``array('d')``。"""
    if isinstance(raw, bool):
        raise RejectError(f"{what} 必须是长度 {dim} 的有限数值向量")
    if isinstance(raw, (int, float)):
        if dim != 1:
            raise RejectError(f"{what} 维度为 {dim}，不能用标量 {raw!r}")
        return array("d", [_finite_float(raw, what)])
    if isinstance(raw, (list, tuple)):
        if len(raw) != dim:
            raise RejectError(
                f"{what} 长度为 {len(raw)}，与设定维数 {dim} 不一致"
            )
        return array("d", (_finite_float(v, what) for v in raw))
    raise RejectError(f"{what} 必须是数值或长度 {dim} 的数值数组")


def _parse_row(row: Any, dim: int, row_index: int):
    """解析单行步骤，返回 ``(flag, gate, input, target)``（均为 array）。"""
    where = f"第 {row_index + 1} 步"
    if isinstance(row, dict):
        flag = row.get("flag", row.get("f"))
        gate = row.get("gate", row.get("g"))
        inp = row.get("input", row.get("x"))
        target = row.get("target", row.get("y"))
    elif isinstance(row, (list, tuple)):
        if len(row) != 4:
            raise RejectError(
                f"{where} 必须是 [标志, 门控, 输入, 目标] 四元组，"
                f"实际长度 {len(row)}"
            )
        flag, gate, inp, target = row
    else:
        raise RejectError(
            f"{where} 必须是四元组 [flag, gate, input, target] 或对象"
        )

    if isinstance(flag, bool):
        flag = int(flag)
    if not isinstance(flag, int) or flag not in (0, 1):
        raise RejectError(f"{where} 标志必须是 0 或 1，收到 {flag!r}")

    g = as_vector(gate, dim, f"{where} 门控")
    x = as_vector(inp, dim, f"{where} 输入")
    y = as_vector(target, dim, f"{where} 目标")

    if flag == 1:
        for d in range(dim):
            if g[d] < 0.0 or g[d] > 1.0:
                raise RejectError(
                    f"{where} 为有效步，门控各分量必须 ∈ [0,1]，"
                    f"第 {d + 1} 维={g[d]!r}"
                )
    return flag, g, x, y


def parse_steps(raw_steps: Any, dim: int):
    """校验并扁平化一个非空片。

    返回 ``(flags: bytes, g: array('d'), x, y, k)``，数值按
    ``[步0维0..维D-1, 步1...]`` 行主序存放。
    """
    if not isinstance(raw_steps, list) or len(raw_steps) == 0:
        raise RejectError("分片内容必须是非空步骤列表（空片拒收）")
    k = len(raw_steps)
    flags = bytearray(k)
    g = array("d")
    x = array("d")
    y = array("d")
    for i, row in enumerate(raw_steps):
        flag, gv, xv, yv = _parse_row(row, dim, i)
        flags[i] = flag
        g.extend(gv)
        x.extend(xv)
        y.extend(yv)
    return bytes(flags), g, x, y, k


# ---------------------------------------------------------------------------
# 序列摘要 monoid
# ---------------------------------------------------------------------------


class Summary:
    """有序步骤序列的压缩摘要（所有向量长度均为 D，逐维独立）。

    * ``n``   : 有效步数；
    * ``P``   : 序列首尾门控累积乘积，``s_out = P ⊙ s_in + q``；
    * ``q``   : 仿射偏移；
    * ``H,b,C2`` : 序列自身损失（对入态 z）的二次型系数：
                   ``L_seq(z) = 1/2 Σ_d (H_d z_d² + 2 b_d z_d + C2_d)``。
    """

    __slots__ = ("n", "P", "q", "H", "b", "C2")

    def __init__(self, n: int, P: array, q: array, H: array, b: array, C2: array):
        self.n = n
        self.P = P
        self.q = q
        self.H = H
        self.b = b
        self.C2 = C2


def identity_summary(dim: int) -> Summary:
    one = array("d", [1.0]) * dim
    zero = array("d", [0.0]) * dim
    return Summary(0, one, zero, zero, zero, zero)


def step_summary(g: array, x: array, y: array, dim: int) -> Summary:
    """单个**有效**步的摘要：s = g⊙z + x，残差 r = x - y。"""
    r = array("d", (x[d] - y[d] for d in range(dim)))
    return Summary(
        1,
        array("d", g),  # P = g
        array("d", x),  # q = x
        array("d", (g[d] * g[d] for d in range(dim))),
        array("d", (g[d] * r[d] for d in range(dim))),
        array("d", (r[d] * r[d] for d in range(dim))),
    )


def compose(a: Summary, b: Summary, dim: int) -> Summary:
    """复合 ``A`` 后接 ``B``（均按时间顺序），返回新摘要。"""
    P = array("d", (a.P[d] * b.P[d] for d in range(dim)))
    q = array("d", (b.q[d] + b.P[d] * a.q[d] for d in range(dim)))
    H = array(
        "d",
        (a.H[d] + a.P[d] * a.P[d] * b.H[d] for d in range(dim)),
    )
    bb = array(
        "d",
        (
            a.b[d] + a.P[d] * (b.H[d] * a.q[d] + b.b[d])
            for d in range(dim)
        ),
    )
    c2 = array(
        "d",
        (
            a.C2[d]
            + b.H[d] * a.q[d] * a.q[d]
            + 2.0 * a.q[d] * b.b[d]
            + b.C2[d]
            for d in range(dim)
        ),
    )
    return Summary(a.n + b.n, P, q, H, bb, c2)


# ---------------------------------------------------------------------------
# 分片与 Treap
# ---------------------------------------------------------------------------


class Shard:
    __slots__ = ("sid", "flags", "g", "x", "y", "k", "valid_n", "summary")

    def __init__(self, sid: int, flags: bytes, g: array, x: array, y: array,
                 k: int, valid_n: int, summary: Summary):
        self.sid = sid
        self.flags = flags
        self.g = g
        self.x = x
        self.y = y
        self.k = k
        self.valid_n = valid_n
        self.summary = summary


class Node:
    __slots__ = ("sid", "shard", "left", "right", "prio", "agg", "sz", "mn", "mx")

    def __init__(self, sid: int, shard: Shard, prio: int):
        self.sid = sid
        self.shard = shard
        self.left: Optional[Node] = None
        self.right: Optional[Node] = None
        self.prio = prio
        self.agg: Summary = shard.summary
        self.sz = 1          # 子树片数
        self.mn = sid        # 子树最小片号
        self.mx = sid        # 子树最大片号


def _pull(engine: "Engine", node: Node) -> None:
    """重算节点子树摘要 = 左 agg + 本片摘要 + 右 agg（严格片号序）。"""
    node.sz = 1
    node.mn = node.sid
    node.mx = node.sid
    if node.left is not None:
        node.sz += node.left.sz
        node.mn = node.left.mn
    if node.right is not None:
        node.sz += node.right.sz
        node.mx = node.right.mx
    if node.left is None and node.right is None:
        node.agg = node.shard.summary
        return
    left_agg = node.left.agg if node.left is not None else engine.identity
    right_agg = node.right.agg if node.right is not None else engine.identity
    middle = compose(left_agg, node.shard.summary, engine.dim)
    node.agg = compose(middle, right_agg, engine.dim)


def _rotate_right(engine: "Engine", y: Node) -> Node:
    x = y.left
    y.left = x.right
    x.right = y
    _pull(engine, y)
    _pull(engine, x)
    return x


def _rotate_left(engine: "Engine", x: Node) -> Node:
    y = x.right
    x.right = y.left
    y.left = x
    _pull(engine, x)
    _pull(engine, y)
    return y


def _insert(engine: "Engine", node: Optional[Node], sid: int,
            shard: Shard) -> Node:
    """按键插入；键已存在则原地替换该片（用于换片/交换）。"""
    if node is None:
        return Node(sid, shard, engine.rng.getrandbits(64))
    if sid == node.sid:
        node.shard = shard
        _pull(engine, node)
        return node
    if sid < node.sid:
        node.left = _insert(engine, node.left, sid, shard)
        if node.left.prio > node.prio:
            node = _rotate_right(engine, node)
    else:
        node.right = _insert(engine, node.right, sid, shard)
        if node.right.prio > node.prio:
            node = _rotate_left(engine, node)
    _pull(engine, node)
    return node


def _merge(engine: "Engine", a: Optional[Node], b: Optional[Node]) -> Optional[Node]:
    if a is None:
        return b
    if b is None:
        return a
    if a.prio > b.prio:
        a.right = _merge(engine, a.right, b)
        _pull(engine, a)
        return a
    b.left = _merge(engine, a, b.left)
    _pull(engine, b)
    return b


def _erase(engine: "Engine", node: Optional[Node], sid: int):
    if node is None:
        return None, False
    if sid < node.sid:
        node.left, ok = _erase(engine, node.left, sid)
        _pull(engine, node)
        return node, ok
    if sid > node.sid:
        node.right, ok = _erase(engine, node.right, sid)
        _pull(engine, node)
        return node, ok
    return _merge(engine, node.left, node.right), True


# ---------------------------------------------------------------------------
# 核验引擎
# ---------------------------------------------------------------------------


class Engine:
    def __init__(self, dim: int = 1, initial: Any = None, seed: int = 20261210):
        self.rng = random.Random(seed)
        self.root: Optional[Node] = None
        self.shard_count = 0
        # 拼包切点：按整数片号升序、去重。切点 c 是新段的起点边界
        # （片号 >= c 的片归入该段）；首切点之前（sid < cuts[0]）归首段。
        self.cuts: list[int] = []
        # 段分区的增量聚合：_seg_cache[key] = (该段 Summary, 段内片数)，
        # key=(lo, hi) 为半开片号区间 [lo, hi)，None 表示无界。
        self._seg_cache: dict[tuple[Optional[int], Optional[int]], tuple[Summary, int]] = {}
        # 所有“有效段”（段内至少一个有效步）的归一化二次系数之和：
        #   _sum_H = Σ_k H_k / n_k，_sum_b = Σ_k b_k / n_k，
        #   _sum_C = Σ_k C2_k / n_k；有效段数 K = _valid_seg_count。
        # 均段均损 J(z) = ½ Σ_d (Hbar z² + 2 bbar z + Cbar)，
        # 其中 Hbar=_sum_H/K 等，故仪表盘/校准均为 O(D)，不随片数线性扫描。
        self._sum_H: Optional[array] = None
        self._sum_b: Optional[array] = None
        self._sum_C: Optional[array] = None
        self._valid_seg_count = 0
        self._configure(dim, initial if initial is not None else [0.0] * dim,
                        clear_shards=True)

    def _configure(self, dim: Any, initial: Any, clear_shards: bool) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise RejectError("维数必须是正整数")
        if dim < 1 or dim > 4096:
            raise RejectError("维数必须在 1..4096 之间")
        s0 = as_vector(initial, dim, "初态")
        self.dim = dim
        self.s0 = s0
        self.identity = identity_summary(dim)
        if clear_shards:
            self.root = None
            self.shard_count = 0
        self._reset_partition()

    # -- 拼包切点 / 分段聚合 -----------------------------------------------

    def _reset_partition(self) -> None:
        """清空切点并把分段聚合重置为“单一空段”（会话重置时调用）。"""
        self.cuts = []
        self._seg_cache = {}
        d = self.dim
        self._sum_H = array("d", [0.0]) * d
        self._sum_b = array("d", [0.0]) * d
        self._sum_C = array("d", [0.0]) * d
        self._valid_seg_count = 0
        self._rebuild_segment_tracker()

    def _interval_keys(self) -> list[tuple[Optional[int], Optional[int]]]:
        """按时间/片号序返回全部段区间 ``[lo, hi)``（含会被跳过的空段）。"""
        keys: list[tuple[Optional[int], Optional[int]]] = []
        k = len(self.cuts)
        keys.append((None, self.cuts[0] if k else None))
        for j, c in enumerate(self.cuts):
            hi = self.cuts[j + 1] if j + 1 < k else None
            keys.append((c, hi))
        return keys

    def _interval_key_for_sid(self, sid: int) -> tuple[Optional[int], Optional[int]]:
        """片号 sid 所属段的区间键。

        切点 c 为新段起点，故用 ``bisect_right``：sid 恰等于切点时归入新段。
        """
        j = bisect_right(self.cuts, sid)
        k = len(self.cuts)
        lo = None if j == 0 else self.cuts[j - 1]
        hi = None if j == k else self.cuts[j]
        return lo, hi

    def _valid_index_of_interval(self, j: int) -> Optional[int]:
        """第 j 个区间（按区间序）在“有效段”中的 1-based 序号；空段返回 None。"""
        idx = 0
        for p, key in enumerate(self._interval_keys()):
            cached = self._seg_cache.get(key)
            n = cached[0].n if cached is not None else 0
            if n > 0:
                idx += 1
                if p == j:
                    return idx
        return None

    def _add_contribution(self, s: Summary, sign: int) -> None:
        """把一个段的归一化二次系数（H/n, b/n, C2/n）以 sign(±1) 并入总和。"""
        if s.n == 0:
            return
        d = self.dim
        inv_n = 1.0 / s.n
        for t in range(d):
            self._sum_H[t] += sign * (s.H[t] * inv_n)
            self._sum_b[t] += sign * (s.b[t] * inv_n)
            self._sum_C[t] += sign * (s.C2[t] * inv_n)

    def _set_segment(self, key: tuple[Optional[int], Optional[int]],
                      s: Summary, shard_count: int) -> None:
        """替换某段的缓存贡献（先扣旧贡献再加新贡献，维护 K 与系数和）。"""
        old = self._seg_cache.get(key)
        if old is not None:
            old_s = old[0]
            if old_s.n > 0:
                self._add_contribution(old_s, -1)
                self._valid_seg_count -= 1
        self._seg_cache[key] = (s, shard_count)
        if s.n > 0:
            self._add_contribution(s, 1)
            self._valid_seg_count += 1

    def _rebuild_segment_tracker(self) -> None:
        """从当前 Treap + 切点全量重建分段缓存与聚合（O(K·D·log M)，仅重置/批量设置用）。"""
        self._seg_cache = {}
        d = self.dim
        self._sum_H = array("d", [0.0]) * d
        self._sum_b = array("d", [0.0]) * d
        self._sum_C = array("d", [0.0]) * d
        self._valid_seg_count = 0
        for key in self._interval_keys():
            s, cnt = self.range_query(key[0], key[1])
            self._set_segment(key, s, cnt)

    def range_query(self, lo: Optional[int], hi: Optional[int]
                    ) -> tuple[Summary, int]:
        """返回片号满足 ``lo <= sid < hi``（None 端无界）的有序摘要与片数。

        借助节点维护的子树 min/max/size 与 agg，复杂度 O(D·log M)：
        完全落在区间内的子树直接取 ``agg``，只沿两条边界路径下探。
        """
        return self._range_query(self.root, lo, hi)

    def _range_query(self, node: Optional[Node], lo: Optional[int],
                     hi: Optional[int]) -> tuple[Summary, int]:
        if node is None:
            return self.identity, 0
        if hi is not None and node.mn >= hi:
            return self.identity, 0
        if lo is not None and node.mx < lo:
            return self.identity, 0
        if (lo is None or node.mn >= lo) and (hi is None or node.mx < hi):
            return node.agg, node.sz
        left_s, left_c = self._range_query(node.left, lo, hi)
        if (lo is None or node.sid >= lo) and (hi is None or node.sid < hi):
            middle = compose(left_s, node.shard.summary, self.dim)
            node_c = 1
        else:
            middle = left_s
            node_c = 0
        right_s, right_c = self._range_query(node.right, lo, hi)
        return compose(middle, right_s, self.dim), left_c + node_c + right_c

    def _collect_range_nodes(self, node: Optional[Node], lo: Optional[int],
                            hi: Optional[int], out: list[Node]) -> None:
        """按片号序收集区间内的全部节点（仅数值稳定回退路径使用）。"""
        if node is None:
            return
        if hi is not None and node.mn >= hi:
            return
        if lo is not None and node.mx < lo:
            return
        self._collect_range_nodes(node.left, lo, hi, out)
        if (lo is None or node.sid >= lo) and (hi is None or node.sid < hi):
            out.append(node)
        self._collect_range_nodes(node.right, lo, hi, out)

    def add_cut(self, sid: Any) -> dict:
        """按整数片号新增切点；重号拒收(409)，非法整数拒收(400)，保现状。"""
        self._check_sid(sid)
        c = int(sid)
        if c in self.cuts:
            raise RejectError(f"切点 {c} 已存在（重号拒收），切点保持 {self.cuts}，现态不变", 409)
        j = bisect_right(self.cuts, c)
        lo = None if j == 0 else self.cuts[j - 1]
        hi = self.cuts[j] if j < len(self.cuts) else None
        old_key = (lo, hi)
        old = self._seg_cache.get(old_key)
        old_s = old[0] if old is not None else self.range_query(lo, hi)[0]
        old_cnt = old[1] if old is not None else self.range_query(lo, hi)[1]
        # 先校验/计算完毕再落状态：拆分出的两段摘要
        left_s, left_c = self.range_query(lo, c)
        right_s, right_c = self.range_query(c, hi)
        self.cuts.insert(j, c)
        # 用新分区替换旧段贡献
        self._set_segment(old_key, self.identity, old_cnt)  # 扣掉旧段
        self._seg_cache.pop(old_key, None)
        self._set_segment((lo, c), left_s, left_c)
        self._set_segment((c, hi), right_s, right_c)
        return self.dashboard()

    def remove_cut(self, sid: Any) -> dict:
        """按整数片号删除切点；未知切点拒收(404)，非法整数拒收(400)，保现状。"""
        self._check_sid(sid)
        c = int(sid)
        if c not in self.cuts:
            raise RejectError(f"未知切点 {c}，删除拒收且现态保持（当前切点 {self.cuts}）", 404)
        j = self.cuts.index(c)
        lo = None if j == 0 else self.cuts[j - 1]
        hi = self.cuts[j + 1] if j + 1 < len(self.cuts) else None
        left_key = (lo, c)
        right_key = (c, hi)
        self.cuts.pop(j)
        # 合并后的区间键 = (lo, 新 hi)
        new_hi = self.cuts[j] if j < len(self.cuts) else None
        merged_key = (lo, new_hi)
        # 扣掉相邻两段
        for key in (left_key, right_key):
            old = self._seg_cache.get(key)
            if old is not None:
                self._set_segment(key, self.identity, old[1])
                self._seg_cache.pop(key, None)
        merged_s, merged_c = self.range_query(lo, new_hi)
        self._set_segment(merged_key, merged_s, merged_c)
        return self.dashboard()

    def set_cuts(self, values: Any) -> dict:
        """批量设置切点（先全量校验：整数、去重；任一非法则整单拒收保现状）。"""
        if not isinstance(values, (list, tuple)):
            raise RejectError("cuts 必须是整数片号列表")
        parsed: list[int] = []
        seen: set[int] = set()
        for v in values:
            self._check_sid(v)
            c = int(v)
            if c in seen:
                raise RejectError(f"切点 {c} 重复（重号拒收），切点保持不变", 409)
            seen.add(c)
            parsed.append(c)
        parsed.sort()
        self.cuts = parsed
        self._rebuild_segment_tracker()
        return self.dashboard()

    def cut_view(self) -> dict:
        """切点与分段视图（含每个区间的片数/有效步/段均损）。"""
        metric = self.segment_metric()
        return {
            "cuts": list(self.cuts),
            "segment_count": self._valid_seg_count,
            "segments": metric["segments"],
        }

    @property
    def cut_points(self) -> list[int]:
        """``cuts`` 的同义访问（题面术语“切点”）。"""
        return self.cuts

    def add_cut_point(self, sid: Any) -> dict:
        """``add_cut`` 的同义方法。"""
        return self.add_cut(sid)

    def remove_cut_point(self, sid: Any) -> dict:
        """``remove_cut`` 的同义方法。"""
        return self.remove_cut(sid)

    def calibrate(self, lam: Any) -> dict:
        """``calibrate_initial`` 的同义方法（初态校准）。"""
        return self.calibrate_initial(lam)

    # -- 会话配置 -----------------------------------------------------------

    def reset_session(self, dim: int, initial: Any) -> dict:
        """设维数 + 有限初态并重置（维数变化会清空已交分片与拼包切点）。"""
        # 先全部校验，再落状态，保证拒收时现态保持。
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise RejectError("维数必须是正整数")
        if dim < 1 or dim > 4096:
            raise RejectError("维数必须在 1..4096 之间")
        s0 = as_vector(initial, dim, "初态")
        self.dim = dim
        self.s0 = s0
        self.identity = identity_summary(dim)
        self.root = None
        self.shard_count = 0
        self._reset_partition()  # 重置清空切点；初态已由上面的 s0 落定
        return self.dashboard()

    def reset_initial(self, initial: Any) -> dict:
        """仅重置初态（维数、分片与拼包切点均保持不变）。"""
        s0 = as_vector(initial, self.dim, "初态")
        self.s0 = s0
        return self.dashboard()

    def _refresh_segment_of(self, sid: int) -> None:
        """分片内容变更后，重算该 sid 所在段的摘要与增量贡献。"""
        key = self._interval_key_for_sid(sid)
        s, cnt = self.range_query(key[0], key[1])
        self._set_segment(key, s, cnt)

    # -- 分片变更 -----------------------------------------------------------

    def _make_shard(self, sid: int, raw_steps: Any) -> Shard:
        flags, g, x, y, k = parse_steps(raw_steps, self.dim)
        summary = self._summarize(flags, g, x, y, k)
        valid_n = sum(1 for f in flags if f == 1)
        return Shard(sid, flags, g, x, y, k, valid_n, summary)

    def _summarize(self, flags: bytes, g: array, x: array, y: array,
                   k: int) -> Summary:
        acc = self.identity
        d = self.dim
        for i in range(k):
            if flags[i] != 1:
                continue
            off = i * d
            gs = array("d", g[off:off + d])
            xs = array("d", x[off:off + d])
            ys = array("d", y[off:off + d])
            acc = compose(acc, step_summary(gs, xs, ys, d), d)
        return acc

    def find_node(self, sid: int) -> Optional[Node]:
        node = self.root
        while node is not None:
            if sid == node.sid:
                return node
            node = node.left if sid < node.sid else node.right
        return None

    def submit(self, sid: int, raw_steps: Any) -> dict:
        """交片：按整数片号新增非空片；片号已存在则拒收。"""
        self._check_sid(sid)
        if self.find_node(sid) is not None:
            raise RejectError(
                f"片号 {sid} 已存在；交片用于新增，覆盖请使用换片", 409
            )
        shard = self._make_shard(sid, raw_steps)  # 校验通过后才动树
        self.root = _insert(self, self.root, sid, shard)
        self.shard_count += 1
        self._refresh_segment_of(sid)
        return self.dashboard()

    def replace(self, sid: int, raw_steps: Any) -> dict:
        """换片：整体替换已存在片号的内容；未知片号拒收。"""
        self._check_sid(sid)
        if self.find_node(sid) is None:
            raise RejectError(f"未知片号 {sid}，换片拒收且现态保持", 404)
        shard = self._make_shard(sid, raw_steps)
        self.root = _insert(self, self.root, sid, shard)
        self._refresh_segment_of(sid)
        return self.dashboard()

    def upsert(self, sid: int, raw_steps: Any) -> dict:
        """交/换合一：存在即替换，不存在即新增。"""
        self._check_sid(sid)
        existed = self.find_node(sid) is not None
        shard = self._make_shard(sid, raw_steps)
        self.root = _insert(self, self.root, sid, shard)
        if not existed:
            self.shard_count += 1
        self._refresh_segment_of(sid)
        return self.dashboard()

    def delete(self, sid: int) -> dict:
        """删片：删除已存在片；删未知片拒收并保现态。"""
        self._check_sid(sid)
        if self.find_node(sid) is None:
            raise RejectError(f"未知片号 {sid}，删片拒收且现态保持", 404)
        self.root, ok = _erase(self, self.root, sid)
        if not ok:  # 理论不可达
            raise RejectError(f"片号 {sid} 删除失败", 404)
        self.shard_count -= 1
        self._refresh_segment_of(sid)
        return self.dashboard()

    def swap(self, a: int, b: int) -> dict:
        """交换两个已存在片号的内容（片号键不变，串联顺序随片号）。"""
        self._check_sid(a)
        self._check_sid(b)
        if a == b:
            return self.dashboard()
        na = self.find_node(a)
        nb = self.find_node(b)
        if na is None or nb is None:
            missing = a if na is None else b
            raise RejectError(
                f"交换需要两个均存在的片号，未知片号 {missing}", 404
            )
        shard_a = na.shard
        shard_b = nb.shard
        # 两次按键替换，路径摘要各自重算，复杂度 O(D log M)。
        self.root = _insert(self, self.root, a, shard_b)
        self.root = _insert(self, self.root, b, shard_a)
        # 两个片号可能落在同一段，各自刷新一次即可保证聚合正确。
        self._refresh_segment_of(a)
        self._refresh_segment_of(b)
        return self.dashboard()

    @staticmethod
    def _check_sid(sid: Any) -> None:
        if isinstance(sid, bool) or not isinstance(sid, int):
            raise RejectError("片号必须是整数")
        if sid < -2 ** 53 or sid > 2 ** 53:
            raise RejectError("片号超出安全整数范围")

    # -- 汇总与梯度（切点分段：有效段均损的均值） ---------------------------

    #: 二次项尺度超过该阈值时，直接用紧凑双精度二次式求值会在
    #: “巨大协调平移”（如初态/目标加 Δ、输入加 (1-g)Δ，|Δ| 可达 1e8）
    #: 下发生灾难性抵消；此时回退到逐段显式递推的稳定路径。
    STABLE_SCALE_LIMIT = 1e5

    def root_summary(self) -> Summary:
        return self.root.agg if self.root is not None else self.identity

    def _fast_aggregate(self) -> tuple[Optional[array], Optional[array], Optional[array], int]:
        """返回段均指标的二次系数 Hbar/bbar/Cbar 与有效段数 K。

        ``J(z) = ½ Σ_d (Hbar_d z_d² + 2 bbar_d z_d + Cbar_d)``。
        """
        k = self._valid_seg_count
        if k == 0:
            return None, None, None, 0
        d = self.dim
        hbar = array("d", (self._sum_H[t] / k for t in range(d)))
        bbar = array("d", (self._sum_b[t] / k for t in range(d)))
        cbar = array("d", (self._sum_C[t] / k for t in range(d)))
        return hbar, bbar, cbar, k

    def _segment_rows_fast(self) -> list[dict]:
        """用各段缓存摘要计算每段段均损（O(K·D)），并返回最大二次项尺度。"""
        rows: list[dict] = []
        z = self.s0
        d = self.dim
        max_scale = 0.0
        valid_index = 0
        for idx, key in enumerate(self._interval_keys()):
            cached = self._seg_cache.get(key)
            if cached is None:
                s, cnt = self.range_query(key[0], key[1])
            else:
                s, cnt = cached
            lo, hi = key
            row = {
                "index": idx,
                "valid_index": None,
                "lo": lo,
                "hi": hi,
                "shard_count": cnt,
                "valid_steps": s.n,
                "mean_loss": None,
                "total_loss": None,
                "valid": s.n > 0,
            }
            if s.n > 0:
                valid_index += 1
                row["valid_index"] = valid_index
                total = 0.0
                for t in range(d):
                    quad = s.H[t] * z[t] * z[t] + 2.0 * s.b[t] * z[t] + s.C2[t]
                    total += 0.5 * quad
                    scale = max(abs(0.5 * s.H[t] * z[t] * z[t]),
                                abs(s.b[t] * z[t]), abs(0.5 * s.C2[t]))
                    max_scale = max(max_scale, scale / s.n)
                row["total_loss"] = total
                row["mean_loss"] = total / s.n
            rows.append(row)
        return rows, max_scale

    def _stable_segment_metric(self) -> dict:
        """数值稳定参考路径：逐段从 s0 显式前向 + 段内反向（不跨切点）。

        仅在快速二次式路径检测到大尺度抵消时使用；复杂度 O(全部有效步·D)，
        正常规模/基准场景不会触发。
        """
        d = self.dim
        z0 = list(self.s0)
        rows: list[dict] = []
        grad_sum = [0.0] * d
        loss_sum = 0.0
        kv = 0
        valid_index = 0
        for idx, (lo, hi) in enumerate(self._interval_keys()):
            nodes: list[Node] = []
            self._collect_range_nodes(self.root, lo, hi, nodes)
            s = z0[:]
            recs: list[dict] = []
            total = 0.0
            for nd in nodes:
                sh = nd.shard
                for i in range(sh.k):
                    if sh.flags[i] != 1:
                        continue
                    off = i * d
                    gv = [sh.g[off + t] for t in range(d)]
                    xv = [sh.x[off + t] for t in range(d)]
                    yv = [sh.y[off + t] for t in range(d)]
                    sp = s[:]
                    so = [gv[t] * s[t] + xv[t] for t in range(d)]
                    total += 0.5 * sum((so[t] - yv[t]) ** 2 for t in range(d))
                    recs.append({"g": gv, "y": yv, "sp": sp, "so": so})
                    s = so
            n = len(recs)
            row = {
                "index": idx, "valid_index": None, "lo": lo, "hi": hi,
                "shard_count": len(nodes), "valid_steps": n,
                "mean_loss": None, "total_loss": None, "valid": n > 0,
            }
            if n > 0:
                kv += 1
                valid_index += 1
                row["valid_index"] = valid_index
                row["total_loss"] = total
                row["mean_loss"] = total / n
                loss_sum += total / n
                # ∂(L_k/n_k)/∂z：段内反向，归一化分母只含本段有效步数。
                delta = [(recs[-1]["so"][t] - recs[-1]["y"][t]) / n
                          for t in range(d)]
                for j in range(n - 1, -1, -1):
                    r = recs[j]
                    if j > 0:
                        p = recs[j - 1]
                        delta = [
                            (p["so"][t] - p["y"][t]) / n + r["g"][t] * delta[t]
                            for t in range(d)
                        ]
                grad_z = [recs[0]["g"][t] * delta[t] for t in range(d)]
                for t in range(d):
                    grad_sum[t] += grad_z[t]
            rows.append(row)
        if kv == 0:
            return {"avg_loss": None, "initial_grad": None,
                    "valid_segments": 0, "segments": rows, "stable": True}
        return {
            "avg_loss": loss_sum / kv,
            "initial_grad": array("d", (grad_sum[t] / kv for t in range(d))),
            "valid_segments": kv,
            "segments": rows,
            "stable": True,
        }

    def metric_scalar(self) -> tuple[Optional[float], Optional[array], int]:
        """O(D) 主区标量指标 ``(J, ∇J/∂s0, K)``，不构造逐段行。

        供仪表盘 / GD / 校准热路径使用；检测到大尺度抵消时回退稳定扫描。
        """
        hbar, bbar, cbar, k = self._fast_aggregate()
        if k == 0:
            return None, None, 0
        d = self.dim
        z = self.s0
        j_loss = 0.0
        grad = array("d", [0.0]) * d
        agg_scale = 0.0
        for t in range(d):
            qz = hbar[t] * z[t] * z[t] + 2.0 * bbar[t] * z[t] + cbar[t]
            j_loss += 0.5 * qz
            grad[t] = hbar[t] * z[t] + bbar[t]
            agg_scale = max(agg_scale,
                            abs(0.5 * hbar[t] * z[t] * z[t]),
                            abs(bbar[t] * z[t]),
                            abs(0.5 * cbar[t]))
        if agg_scale > self.STABLE_SCALE_LIMIT:
            stable = self._stable_segment_metric()
            return stable["avg_loss"], stable["initial_grad"], k
        return j_loss, grad, k

    def segment_metric(self) -> dict:
        """完整分段指标（含逐段行，供 state/cut 视图与核验脚本使用）。

        语义同 :meth:`metric_scalar`，另返回每个区间的片数/有效步/段均损；
        检测到大尺度抵消时整条回退到稳定显式递推路径。
        """
        hbar, bbar, cbar, k = self._fast_aggregate()
        rows, row_scale = self._segment_rows_fast()
        if k == 0:
            return {"avg_loss": None, "initial_grad": None,
                    "valid_segments": 0, "segments": rows, "stable": False}
        d = self.dim
        z = self.s0
        j_loss = 0.0
        grad = array("d", [0.0]) * d
        agg_scale = 0.0
        for t in range(d):
            qz = hbar[t] * z[t] * z[t] + 2.0 * bbar[t] * z[t] + cbar[t]
            j_loss += 0.5 * qz
            grad[t] = hbar[t] * z[t] + bbar[t]
            agg_scale = max(agg_scale,
                            abs(0.5 * hbar[t] * z[t] * z[t]),
                            abs(bbar[t] * z[t]),
                            abs(0.5 * cbar[t]))
        if agg_scale > self.STABLE_SCALE_LIMIT or row_scale > self.STABLE_SCALE_LIMIT:
            return self._stable_segment_metric()
        return {"avg_loss": j_loss, "initial_grad": grad,
                "valid_segments": k, "segments": rows, "stable": False}

    def loss_and_initial_grad(self):
        """返回 ``(段均指标均损 or None, 初态均梯度 array or None, 总有效步数 N)``。"""
        avg, grad, k = self.metric_scalar()
        n_total = self.root_summary().n
        if k == 0 or avg is None:
            return None, None, 0
        return avg, grad, n_total

    def dashboard(self) -> dict:
        avg, grad, n = self.loss_and_initial_grad()
        return {
            "dim": self.dim,
            "initial": list(self.s0),
            "initial_grad": None if grad is None else list(grad),
            "avg_loss": avg,
            "valid_steps": n,
            "shard_count": self.shard_count,
            "cuts": list(self.cuts),
            "segment_count": self._valid_seg_count,
        }

    def apply_gd(self, lr: Any) -> dict:
        """按正步长做**单步**梯度下降更新初态：s0 ← s0 - lr·∂J/∂s0。

        梯度为切点分段语义下的“有效段均损的均值”梯度；无有效段
        （空链/全填充/空段）或步长非法时拒收，现态保持。
        """
        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise RejectError("梯度下降步长必须是正数")
        step = float(lr)
        if not math.isfinite(step) or step <= 0.0:
            raise RejectError("梯度下降步长必须是有限正数")
        _, grad, n = self.loss_and_initial_grad()
        if n == 0 or grad is None or self._valid_seg_count == 0:
            raise RejectError("当前无有效段/有效步，空步更新拒收，初态保持", 409)
        for i in range(self.dim):
            self.s0[i] = self.s0[i] - step * grad[i]
        return self.dashboard()

    # -- 初态校准（带岭惩罚的闭式最优） --------------------------------------

    def calibrate_initial(self, lam: Any) -> dict:
        """求 ``z* = argmin_z J(z) + 0.5 λ ‖z - s0‖²`` 并回写为新初态。

        * λ 必须是有限数且 ``λ ≥ 0``（布尔/字符串/NaN/Inf/负数一律拒收保态）；
        * 无有效段（空校准）拒收 409；
        * 逐维闭式解 ``z*_d = (λ·s0_d - bbar_d)/(Hbar_d + λ)``；
          当 ``λ=0`` 且 ``Hbar_d=0``（所有有效门控全 0，J 与 z 无关）时
          解集为整条常数族，按“距现初态最近”取 ``z*_d = s0_d``。
        """
        if isinstance(lam, bool) or not isinstance(lam, (int, float)):
            raise RejectError("校准系数 λ 必须是有限数值且 λ ≥ 0")
        reg = float(lam)
        if not math.isfinite(reg) or reg < 0.0:
            raise RejectError("校准系数 λ 必须是有限数值且 λ ≥ 0")
        hbar, bbar, _cbar, k = self._fast_aggregate()
        if k == 0 or hbar is None:
            raise RejectError("当前无有效段，空校准拒收，初态保持", 409)
        z_before = list(self.s0)
        z_after: list[float] = []
        for d in range(self.dim):
            denom = hbar[d] + reg
            if denom > 0.0:
                z = (reg * z_before[d] - bbar[d]) / denom
            else:
                # λ=0 且 Hbar=0：二次项退化（必有 bbar=0），目标与 z 无关，
                # 取距现初态最近的解。
                z = z_before[d]
            if not math.isfinite(z):
                raise RejectError("校准结果非有限数，校准拒收且初态保持", 400)
            z_after.append(z)
        loss_before = self.metric_scalar()[0]
        self.s0 = array("d", z_after)  # 仅改初态；切点与分片原样保留
        loss_after = self.metric_scalar()[0]
        delta_norm2 = sum((z_after[d] - z_before[d]) ** 2 for d in range(self.dim))
        objective_after = loss_after + 0.5 * reg * delta_norm2
        return {
            "dashboard": self.dashboard(),
            "lambda": reg,
            "z_before": z_before,
            "z_after": z_after,
            "loss_before": loss_before,
            "loss_after": loss_after,
            "objective_after": objective_after,
            "segment_count": k,
        }

    # -- 列表与查片 ---------------------------------------------------------

    def shard_meta_list(self) -> list:
        out = []
        stack = []
        node = self.root
        while node is not None or stack:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            out.append({
                "sid": node.sid,
                "steps": node.shard.k,
                "valid_steps": node.shard.valid_n,
            })
            node = node.right
        return out

    def state_view(self) -> dict:
        data = self.dashboard()
        metric = self.segment_metric()
        data["shards"] = self.shard_meta_list()
        data["cuts"] = list(self.cuts)
        data["segment_count"] = metric["valid_segments"]
        data["segments"] = metric["segments"]
        return data

    def prefix_summary(self, key: int) -> Summary:
        """所有片号 < key 的有效步按序复合摘要。"""
        return self.range_query(None, key)[0]

    def _prefix(self, node: Optional[Node], key: int) -> Summary:
        if node is None:
            return self.identity
        if node.sid < key:
            left_agg = node.left.agg if node.left is not None else self.identity
            middle = compose(left_agg, node.shard.summary, self.dim)
            return compose(middle, self._prefix(node.right, key), self.dim)
        return self._prefix(node.left, key)

    def suffix_summary(self, key: int) -> Summary:
        """所有片号 > key 的有效步按序复合摘要（边界为该片末有效步输出）。"""
        return self.range_query(key + 1, None)[0]

    def _suffix(self, node: Optional[Node], key: int) -> Summary:
        if node is None:
            return self.identity
        if node.sid > key:
            left_tail = self._suffix(node.left, key)
            middle = compose(left_tail, node.shard.summary, self.dim)
            right_agg = node.right.agg if node.right is not None else self.identity
            return compose(middle, right_agg, self.dim)
        return self._suffix(node.right, key)

    def inspect(self, sid: int) -> dict:
        """查片：逐行返回状态与门控/输入梯度（切点分段语义下的均损梯度）。

        * 该片所属段从当前初态 ``s0`` 起算，段内反传不越过切点；
        * 梯度归一化分母为 ``K · n_k``（K=有效段数，n_k=本段有效步数），
          即“各有效段段均损的均值”对该片参数的梯度；
        * 填充行（flag=0）状态与梯度全部为 0。
        """
        self._check_sid(sid)
        node = self.find_node(sid)
        if node is None:
            raise RejectError(f"未知片号 {sid}，无法查片", 404)
        shard = node.shard
        d = self.dim
        total_n = self.root_summary().n

        seg_j = bisect_right(self.cuts, sid)
        seg_key = self._interval_key_for_sid(sid)
        cached_seg = self._seg_cache.get(seg_key)
        if cached_seg is not None:
            seg_summary, seg_shard_count = cached_seg
        else:
            seg_summary, seg_shard_count = self.range_query(seg_key[0], seg_key[1])
        seg_n = seg_summary.n
        kv = self._valid_seg_count
        valid_index = self._valid_index_of_interval(seg_j)

        # 段内、本片之前的摘要 → 本片入口状态（段首片时即 s0）。
        pre = self.range_query(seg_key[0], sid)[0]
        z = array("d", (pre.P[i] * self.s0[i] + pre.q[i] for i in range(d)))

        rows: list[dict] = []
        valid_records: list[dict] = []
        cur = array("d", z)  # 本片第一个有效步之前的状态

        for i in range(shard.k):
            off = i * d
            gv = array("d", shard.g[off:off + d])
            xv = array("d", shard.x[off:off + d])
            yv = array("d", shard.y[off:off + d])
            base = {
                "index": i,
                "flag": shard.flags[i],
                "gate": list(gv),
                "input": list(xv),
                "target": list(yv),
            }
            if shard.flags[i] == 0:
                # 填充位跳过：状态与梯度出 0。
                base.update({
                    "valid": False,
                    "state": [0.0] * d,
                    "gate_grad": [0.0] * d,
                    "input_grad": [0.0] * d,
                })
                rows.append(base)
                continue

            s_out = array("d", (gv[t] * cur[t] + xv[t] for t in range(d)))
            rec = {
                **base,
                "valid": True,
                "state": list(s_out),
                "gate_grad": None,
                "input_grad": None,
                "_s": s_out,
                "_g": gv,
                "_y": yv,
            }
            rows.append(rec)
            valid_records.append(rec)
            cur = s_out

        result = {
            "sid": sid,
            "dim": d,
            "total_steps": shard.k,
            "valid_steps": len(valid_records),
            "global_valid_steps": total_n,
            "incoming": list(z),
            "outgoing": None,
            "rows": rows,
            # 切点分段信息：本片所属段（区间 [cut_lo, cut_hi)）与归一化分母。
            "cut_lo": seg_key[0],
            "cut_hi": seg_key[1],
            "segment_index": seg_j,
            "valid_segment_index": valid_index,
            "segment_count": kv,
            "segment_valid_steps": seg_n,
            "segment_shard_count": seg_shard_count,
            "segment_denominator": (kv * seg_n) if (kv > 0 and seg_n > 0) else None,
        }

        if not valid_records:
            return result

        last = valid_records[-1]
        w = last["_s"]
        y_last = last["_y"]
        # 段内下游摘要：只取本片之后、同一切点段末之前的片；反传不过切点。
        suf = self.range_query(sid + 1, seg_key[1])[0]
        denom = float(kv * seg_n)  # J 中本段权重 = 1/(K·n_k)
        # δ_k = [(s_k - y_k) + ∂L_down/∂w] / (K·n_k)，其中
        # ∂L_down/∂w = H_suf⊙w + b_suf（段内下游损失和对本片输出 w 的梯度）。
        delta = array(
            "d",
            (
                (w[t] - y_last[t] + suf.H[t] * w[t] + suf.b[t]) / denom
                for t in range(d)
            ),
        )

        for j in range(len(valid_records) - 1, -1, -1):
            rec = valid_records[j]
            s_prev = z if j == 0 else valid_records[j - 1]["_s"]
            rec["gate_grad"] = [delta[t] * s_prev[t] for t in range(d)]
            rec["input_grad"] = [delta[t] for t in range(d)]
            if j > 0:
                prev = valid_records[j - 1]
                sp = prev["_s"]
                yp = prev["_y"]
                gj = rec["_g"]
                # δ_{j-1} = (s_{j-1}-y_{j-1})/(K·n_k) + g_j ⊙ δ_j
                delta = array(
                    "d",
                    (
                        (sp[t] - yp[t]) / denom + gj[t] * delta[t]
                        for t in range(d)
                    ),
                )

        result["outgoing"] = list(w)
        for rec in valid_records:
            for key in ("_s", "_g", "_y"):
                del rec[key]
        return result


# ---------------------------------------------------------------------------
# 任务边界样例（题面给出的数值场景）
# ---------------------------------------------------------------------------

CANONICAL = {
    "dim": 1,
    "initial": [2.0],
    # 刻意先交 2 号、再交 1 号（乱序到达）；1 号片含一个填充行。
    "operations": [
        ("submit", 2, [[1, 0.8, -1, 2]]),
        ("submit", 1, [[1, 0.5, 1, 1], [0, 9, 9, -9]]),
    ],
}


def load_canonical(engine: Engine) -> dict:
    """在给定引擎上复现题面边界样例，返回 GET /api/state 式完整视图。"""
    engine.reset_session(CANONICAL["dim"], CANONICAL["initial"])
    for op, sid, steps in CANONICAL["operations"]:
        getattr(engine, op)(sid, steps)
    return engine.state_view()


# ---------------------------------------------------------------------------
# 拼包切点边界样例（新一轮题面给出的数值场景）
#
# 原样例（D=1, s0=2；先交 2 号、再交 1 号，1 号含填充行）之外，
# 再交 4 号片 (1, 0.5, 0, 3)，并在整数片号 3、4 处下切点：
#   区间 [None,3) → 片 {1,2}（有效步 2，段均损 0.74）
#   区间 [3,4)    → 无片/无有效步 → 空段跳过
#   区间 [4,None) → 片 {4}（有效步 1，段均损 2.0）
# 主区均损 = (0.74 + 2.0)/2 = 1.37；4 号门控梯度 = -2。
# λ=0.5 校准（锚点为现初态 2）：z* = (0.5·2 - (-0.97))/(0.2275+0.5)
#   = 2.70790378… → 2.707904；校准后均损 1.06243284… → 1.062433。
# ---------------------------------------------------------------------------

PACKING_DEMO = {
    "dim": 1,
    "initial": [2.0],
    "operations": [
        ("submit", 2, [[1, 0.8, -1, 2]]),
        ("submit", 1, [[1, 0.5, 1, 1], [0, 9, 9, -9]]),
        ("submit", 4, [[1, 0.5, 0, 3]]),
    ],
    "cuts": [3, 4],
    "calibrate_lambda": 0.5,
    "expected": {
        "avg_loss": 1.37,
        "shard4_gate_grad": -2.0,
        "segment_count": 2,
        "calibrated_initial": 2.707904,
        "calibrated_loss": 1.062433,
    },
}


def load_packing_demo(engine: Engine, *, calibrate: bool = False) -> dict:
    """复现拼包切点边界样例，返回完整 state 视图（可选直接做 λ=0.5 校准）。"""
    engine.reset_session(PACKING_DEMO["dim"], PACKING_DEMO["initial"])
    for op, sid, steps in PACKING_DEMO["operations"]:
        getattr(engine, op)(sid, steps)
    engine.set_cuts(list(PACKING_DEMO["cuts"]))
    cal = None
    if calibrate:
        cal = engine.calibrate_initial(PACKING_DEMO["calibrate_lambda"])
    view = engine.state_view()
    view["packing_calibration"] = cal
    return view
