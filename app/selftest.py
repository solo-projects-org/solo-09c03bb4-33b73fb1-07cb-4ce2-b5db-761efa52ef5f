"""核验台内置检查：用独立的显式前向/反向链作为参考，逐条验证任务约定。

被两处复用：
* ``scripts/verify.py`` 命令行全量核验（含规模/内存子进程与 HTTP 端到端）；
* HTTP ``POST /api/selfcheck``（只跑秒级核心检查，不影响会话状态）。
"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from typing import Any, Callable

from .engine import (
    CANONICAL,
    Engine,
    RejectError,
    load_canonical,
    load_packing_demo,
)

# ---------------------------------------------------------------------------
# 独立暴力参考实现：不使用任何摘要/Treap 逻辑，直接逐条展开全链
# ---------------------------------------------------------------------------


def _ref_vec(raw: Any, dim: int) -> list[float]:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        assert dim == 1
        return [float(raw)]
    return [float(v) for v in raw]


def _ref_row(row: Any, dim: int):
    if isinstance(row, dict):
        flag = row.get("flag", row.get("f"))
        g = _ref_vec(row.get("gate", row.get("g")), dim)
        x = _ref_vec(row.get("input", row.get("x")), dim)
        y = _ref_vec(row.get("target", row.get("y")), dim)
    else:
        flag, gv, xv, yv = row
        g = _ref_vec(gv, dim)
        x = _ref_vec(xv, dim)
        y = _ref_vec(yv, dim)
    return int(flag), g, x, y


def brute_force(dim: int, s0: list[float], shards: list[tuple[int, list]]):
    """显式按 (片号, 片序) 展开，返回均损、初态梯度与每有效步梯度。"""
    s = [float(v) for v in s0]
    records = []
    for sid, steps in sorted(shards, key=lambda item: item[0]):
        for row in steps:
            flag, g, x, y = _ref_row(row, dim)
            if flag == 0:
                continue  # 填充位完全不进入链
            s_prev = s[:]
            s_out = [g[d] * s[d] + x[d] for d in range(dim)]
            records.append({"sid": sid, "g": g, "x": x, "y": y,
                            "sp": s_prev, "so": s_out})
            s = s_out

    n = len(records)
    if n == 0:
        return {"avg_loss": None, "grad0": None, "steps": []}

    total = 0.0
    for r in records:
        total += 0.5 * sum((r["so"][d] - r["y"][d]) ** 2 for d in range(dim))
    avg = total / n

    delta = [(records[-1]["so"][d] - records[-1]["y"][d]) / n
             for d in range(dim)]
    step_grads = [None] * n
    for j in range(n - 1, -1, -1):
        r = records[j]
        gg = [delta[d] * r["sp"][d] for d in range(dim)]
        gx = [delta[d] for d in range(dim)]
        step_grads[j] = {"sid": r["sid"], "state": r["so"],
                         "gate_grad": gg, "input_grad": gx}
        if j > 0:
            prev = records[j - 1]
            delta = [
                (prev["so"][d] - prev["y"][d]) / n
                + r["g"][d] * delta[d]
                for d in range(dim)
            ]
    # 此时 delta 为 δ_1（第一个有效步输出对均损的梯度）
    grad0 = [records[0]["g"][d] * delta[d] for d in range(dim)]
    return {"avg_loss": avg, "grad0": grad0, "steps": step_grads}


def brute_force_segments(dim: int, s0: list[float],
                         shards: list[tuple[int, list]], cuts: list[int]):
    """切点分段的独立暴力参考（不使用任何摘要/Treap/分段聚合逻辑）。

    切点为升序整数片号 ``c``，区间划分与引擎一致：
    ``j = bisect_right(cuts, sid)``，即切点 c 是 ``[c, 下一切点)`` 段的起点；
    首切点之前归首段。每个含有效步的段都从同一个 ``s0`` 重新起算，
    段内反向不跨切点；空段（无有效步）跳过。主指标为
    ``J = (1/K) Σ_k (1/n_k) Σ_t l_t``（有效段段均损的均值），
    初态梯度与逐片逐行梯度均按 ``1/(K·n_k)`` 归一化。
    """
    cuts = sorted(set(int(c) for c in cuts))
    by_seg: dict[int, list[dict]] = {}
    for sid, steps in sorted(shards, key=lambda item: item[0]):
        j = bisect_right(cuts, sid)
        bucket = by_seg.setdefault(j, [])
        for row in steps:
            flag, g, x, y = _ref_row(row, dim)
            if flag == 0:
                continue
            bucket.append({"sid": sid, "g": g, "x": x, "y": y})

    seg_means: list[float] = []
    grad_sum = [0.0] * dim
    seg_records: list[dict] = []
    seg_meta: list[dict] = []
    for j in sorted(by_seg):
        raw = by_seg[j]
        if not raw:
            continue
        s = [float(v) for v in s0]
        recs = []
        for r in raw:
            g, x, y = r["g"], r["x"], r["y"]
            sp = s[:]
            so = [g[d] * s[d] + x[d] for d in range(dim)]
            recs.append({"sid": r["sid"], "g": g, "y": y, "sp": sp, "so": so})
            s = so
        n = len(recs)
        total = sum(0.5 * sum((r["so"][d] - r["y"][d]) ** 2 for d in range(dim))
                    for r in recs)
        seg_means.append(total / n)
        seg_meta.append({"interval": j, "n": n, "mean_loss": total / n})

        # 段均损 L_k/n_k 的段内反向（分母 n）；逐行梯度按正向顺序存放，
        # 全局 J 还含 1/K 权重，在所有段数 K 确定后统一缩放。
        gg_list: list[list[float]] = [None] * n
        gx_list: list[list[float]] = [None] * n
        delta = [(recs[-1]["so"][d] - recs[-1]["y"][d]) / n for d in range(dim)]
        for k in range(n - 1, -1, -1):
            r = recs[k]
            gg_list[k] = [delta[d] * r["sp"][d] for d in range(dim)]
            gx_list[k] = delta[:]
            if k > 0:
                p = recs[k - 1]
                delta = [
                    (p["so"][d] - p["y"][d]) / n + r["g"][d] * delta[d]
                    for d in range(dim)
                ]
        grad0_seg = [recs[0]["g"][d] * delta[d] for d in range(dim)]
        for d in range(dim):
            grad_sum[d] += grad0_seg[d]
        seg_records.append({"recs": recs, "gg": gg_list, "gx": gx_list})

    k_valid = len(seg_means)
    if k_valid == 0:
        return {"avg_loss": None, "grad0": None, "segments": [],
                "steps": {}}
    steps_by_sid: dict[int, list[dict]] = {}
    weight = 1.0 / k_valid
    for seg in seg_records:
        for k, r in enumerate(seg["recs"]):
            steps_by_sid.setdefault(r["sid"], []).append({
                "state": r["so"],
                "gate_grad": [v * weight for v in seg["gg"][k]],
                "input_grad": [v * weight for v in seg["gx"][k]],
            })
    return {
        "avg_loss": sum(seg_means) / k_valid,
        "grad0": [g / k_valid for g in grad_sum],
        "segments": seg_meta,
        "steps": steps_by_sid,
    }


# ---------------------------------------------------------------------------
# 比较工具
# ---------------------------------------------------------------------------


_MISSING = object()


def max_abs_diff(a: Any, b: Any) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a) | set(b)
        return max(
            (max_abs_diff(a.get(k, _MISSING), b.get(k, _MISSING)) for k in keys),
            default=0.0,
        )
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return math.inf
        return max((max_abs_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if a is _MISSING or b is _MISSING:
        return math.inf
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if a == b else math.inf
    if a is None or b is None:
        return 0.0 if a is b else math.inf
    return abs(float(a) - float(b))


def numeric_signature(engine: Engine, sids: list[int] | None = None) -> dict:
    """抽取用于前后比对的完整数值签名（仪表盘 + 各片查片结果）。"""
    if sids is None:
        sids = [m["sid"] for m in engine.shard_meta_list()]
    return {
        "dashboard": engine.dashboard(),
        "inspect": {str(sid): engine.inspect(sid) for sid in sids},
    }


class Check:
    def __init__(self, name: str, ok: bool, detail: str = "",
                 metrics: dict | None = None):
        self.name = name
        self.ok = ok
        self.detail = detail
        self.metrics = metrics or {}

    def as_dict(self) -> dict:
        return {"name": self.name, "ok": self.ok,
                "detail": self.detail, "metrics": self.metrics}


def _expect_reject(fn: Callable[[], Any], label: str,
                   expected_status: int | None = None) -> Check | None:
    try:
        fn()
    except RejectError as exc:
        if expected_status is not None and exc.status != expected_status:
            return Check(label, False,
                         f"拒收状态码 {exc.status} != {expected_status}: {exc}")
        return None
    except Exception as exc:  # noqa: BLE001 - 任何异常都算失败
        return Check(label, False, f"抛出了非拒收异常 {type(exc).__name__}: {exc}")
    return Check(label, False, "非法操作竟被接受")


# ---------------------------------------------------------------------------
# 各项检查
# ---------------------------------------------------------------------------


def check_canonical() -> Check:
    eng = Engine()
    view = load_canonical(eng)
    problems = []
    if abs(view["avg_loss"] - 0.74) > 1e-12:
        problems.append(f"均损 {view['avg_loss']} != 0.74")
    if abs(view["initial"][0] - 2.0) > 1e-15:
        problems.append("初态不是 2")
    ins1 = eng.inspect(1)
    first = ins1["rows"][0]
    if abs(first["gate_grad"][0] - (-0.12)) > 1e-12:
        problems.append(f"1号首步门控梯度 {first['gate_grad']} != -0.12")
    pad = ins1["rows"][1]
    if pad["valid"] or any(v != 0.0 for v in pad["state"]) or \
            any(v != 0.0 for v in pad["gate_grad"]) or \
            any(v != 0.0 for v in pad["input_grad"]):
        problems.append("填充行未按要求出 0")
    dash = eng.apply_gd(1.0)
    if abs(dash["initial"][0] - 2.03) > 1e-12:
        problems.append(f"步长1后初态 {dash['initial']} != 2.03")
    if abs(dash["avg_loss"] - 0.739192) > 1e-6:
        problems.append(f"更新后均损 {dash['avg_loss']} 与 0.739192 差>1e-6")
    return Check(
        "边界样例：损0.74 / 门控梯度-0.12 / GD→2.03 / 损0.739192",
        not problems,
        "; ".join(problems) or
        f"均损={view['avg_loss']:.9f}, g1首步∂g={first['gate_grad'][0]:.9f}, "
        f"GD后s0={dash['initial'][0]:.9f}, 均损={dash['avg_loss']:.9f}",
        {"avg_loss": view["avg_loss"], "gate_grad_shard1_step0":
         first["gate_grad"][0], "s0_after_gd": dash["initial"][0],
         "loss_after_gd": dash["avg_loss"]},
    )


def _random_scenario(rng: random.Random):
    dim = rng.randint(1, 5)
    m = rng.randint(1, 8)
    sids = rng.sample(range(-4, 12), m)
    s0 = [rng.uniform(-2.0, 2.0) for _ in range(dim)]
    submission = []
    all_shards = []
    for sid in sids:
        k = rng.randint(1, 5)
        steps = []
        for _ in range(k):
            if rng.random() < 0.35:
                flag = 0
                g = [rng.uniform(-9.0, 9.0) for _ in range(dim)]  # 越界也合法
            else:
                flag = 1
                pick = rng.random()
                if pick < 0.1:
                    g = [0.0] * dim
                elif pick < 0.2:
                    g = [1.0] * dim
                else:
                    g = [rng.random() for _ in range(dim)]
            x = [rng.uniform(-3.0, 3.0) for _ in range(dim)]
            y = [rng.uniform(-3.0, 3.0) for _ in range(dim)]
            steps.append([flag, g, x, y])
        submission.append((sid, steps))
        all_shards.append((sid, steps))
    # 保证整链至少含一个有效步（否则该组只覆盖“空链留空”分支）
    first_row = all_shards[0][1][0]
    if first_row[0] == 0:
        first_row[0] = 1
        first_row[1] = [rng.random() for _ in range(dim)]
    rng.shuffle(submission)  # 到达顺序与片号顺序无关
    return dim, s0, submission, all_shards


def check_conformance_random(trials: int = 300) -> Check:
    rng = random.Random(20261210)
    worst = 0.0
    worst_order = 0.0
    for trial in range(trials):
        dim, s0, submission, all_shards = _random_scenario(rng)

        eng = Engine(dim=dim, initial=s0, seed=1000 + trial)
        for sid, steps in submission:
            eng.submit(sid, steps)

        ref = brute_force(dim, s0, all_shards)
        view = eng.dashboard()
        worst = max(worst, max_abs_diff(view["avg_loss"], ref["avg_loss"]))
        worst = max(worst, max_abs_diff(view["initial_grad"], ref["grad0"]))

        # 乱序提交 vs 按片号序提交，结果必须一致
        eng_sorted = Engine(dim=dim, initial=s0, seed=2000 + trial)
        for sid, steps in sorted(all_shards, key=lambda t: t[0]):
            eng_sorted.submit(sid, steps)
        worst_order = max(
            worst_order,
            max_abs_diff(eng.state_view(), eng_sorted.state_view()),
        )

        # 逐片逐行比对状态与门控/输入梯度
        ref_by_sid: dict[int, list] = {}
        for st in ref["steps"]:
            ref_by_sid.setdefault(st["sid"], []).append(st)
        for sid, _ in all_shards:
            ins = eng.inspect(sid)
            ref_rows = ref_by_sid.get(sid, [])
            valid_idx = 0
            for row in ins["rows"]:
                if not row["valid"]:
                    if any(v != 0.0 for v in row["state"]) or \
                            any(v != 0.0 for v in row["gate_grad"]) or \
                            any(v != 0.0 for v in row["input_grad"]):
                        worst = math.inf
                    continue
                rr = ref_rows[valid_idx]
                valid_idx += 1
                worst = max(worst, max_abs_diff(row["state"], rr["state"]))
                worst = max(worst, max_abs_diff(row["gate_grad"], rr["gate_grad"]))
                worst = max(worst, max_abs_diff(row["input_grad"], rr["input_grad"]))
            if valid_idx != len(ref_rows):
                worst = math.inf

        # GD 单步也与参考手工更新一致
        before_avg, grad_arr, n = eng.loss_and_initial_grad()
        if n > 0 and grad_arr is not None:
            lr = 0.37
            expected_s0 = [s0[d] - lr * grad_arr[d] for d in range(dim)]
            eng.apply_gd(lr)
            worst = max(worst, max_abs_diff(list(eng.s0), expected_s0))
            ref_after = brute_force(dim, expected_s0, all_shards)
            worst = max(worst, abs(eng.dashboard()["avg_loss"] - ref_after["avg_loss"]))

    ok = worst <= 1e-9 and worst_order <= 1e-12
    return Check(
        f"随机一致性 {trials} 组（含乱序/填充/边界门控0与1/负片号）",
        ok,
        f"对暴力全链最大偏差 {worst:.3e}（阈值1e-9）；乱序-有序最大偏差 "
        f"{worst_order:.3e}（阈值1e-12）",
        {"worst_diff": worst, "worst_order_diff": worst_order, "trials": trials},
    )


def valid_projection(engine: Engine, sids: list[int] | None = None) -> dict:
    """只抽取不受填充行数量/内容影响的部分：仪表盘 + 各片有效行数值。"""
    if sids is None:
        sids = [m["sid"] for m in engine.shard_meta_list()]
    dash = engine.dashboard()
    proj = {"dashboard": {k: dash[k] for k in
                          ("dim", "initial", "initial_grad",
                           "avg_loss", "valid_steps")},
            "shards": {}}
    for sid in sids:
        ins = engine.inspect(sid)
        proj["shards"][str(sid)] = {
            "incoming": ins["incoming"],
            "outgoing": ins["outgoing"],
            "valid_rows": [
                {
                    "gate": r["gate"], "input": r["input"], "target": r["target"],
                    "state": r["state"], "gate_grad": r["gate_grad"],
                    "input_grad": r["input_grad"],
                }
                for r in ins["rows"] if r["valid"]
            ],
        }
    return proj


def check_padding_and_zero_shards() -> Check:
    eng = Engine()
    load_canonical(eng)
    original_shard1 = [[1, 0.5, 1, 1], [0, 9, 9, -9]]
    proj0 = valid_projection(eng, [1, 2])
    worst = 0.0

    # 1) 改填充行（门控/输入/目标全换成越界有限垃圾值，并多加一条填充），
    #    有效链结果必须不变（阈值 1e-9）。
    eng.replace(1, [[1, 0.5, 1, 1], [0, 12345.0, -999.0, 7.5],
                    [0, -0.0, 1e6, -1e6]])
    proj1 = valid_projection(eng, [1, 2])
    worst = max(worst, max_abs_diff(proj0, proj1))
    # 新增填充行自身必须全部出 0
    ins1 = eng.inspect(1)
    for row in ins1["rows"]:
        if not row["valid"]:
            worst = max(worst, max_abs_diff(
                row["state"], [0.0] * eng.dim))

    # 2) 增一个“全 0 标志片”（整片填充，数值任意），链结果不变。
    eng.submit(99, [[0, 999.0, 1.0, 2.0], [0, -8.0, 3.0, -4.0]])
    proj2 = valid_projection(eng, [1, 2])
    worst = max(worst, max_abs_diff(proj0, proj2))
    eng.delete(99)

    # 3) 把 1 号片填充改回原始载荷（换片复原），全量签名应回到最初（≤1e-12）。
    eng.replace(1, original_shard1)
    ref_eng = Engine()
    load_canonical(ref_eng)
    base_sig = numeric_signature(ref_eng)
    cur_sig = numeric_signature(eng)
    restore_diff = max_abs_diff(base_sig, cur_sig)
    worst = max(worst, restore_diff)

    # 4) 增一个“全 0 门控有效片”再删，原链必须复原（≤1e-12）。
    eng.submit(7, [[1, 0.0, 0.25, 0.5], [1, 0.0, -1.0, 1.0]])
    eng.delete(7)
    zero_gate_restore = max_abs_diff(base_sig, numeric_signature(eng))
    worst = max(worst, zero_gate_restore)

    ok = worst <= 1e-9 and restore_diff <= 1e-12 and zero_gate_restore <= 1e-12
    return Check(
        "改填充/增删全0片偏差≤1e-9，删片复原≤1e-12",
        ok,
        f"填充扰动/全填充片最大偏差 {max(worst, 0):.3e}；换片复原 {restore_diff:.3e}；"
        f"全0门控片增删复原 {zero_gate_restore:.3e}",
        {"max_diff": worst, "restore_diff": restore_diff,
         "zero_gate_restore_diff": zero_gate_restore},
    )


def check_delete_restore_random() -> Check:
    rng = random.Random(777)
    dim = 3
    s0 = [0.5, -0.25, 1.0]
    shards = []
    for sid in [10, -3, 5, 0, 7, 2]:  # 故意乱序片号
        steps = []
        for k in range(rng.randint(2, 5)):
            flag = 1 if rng.random() > 0.3 else 0
            g = [rng.random() for _ in range(dim)] if flag else [9.0] * dim
            steps.append([flag, g,
                          [rng.uniform(-2, 2) for _ in range(dim)],
                          [rng.uniform(-2, 2) for _ in range(dim)]])
        shards.append((sid, steps))
    eng = Engine(dim=dim, initial=s0)
    for sid, steps in shards:
        eng.submit(sid, steps)
    sig_before = numeric_signature(eng)

    target = 5
    payload = dict(shards)[target]
    eng.delete(target)
    eng.submit(target, payload)  # 同号同内容重新交回
    sig_after = numeric_signature(eng)
    diff = max_abs_diff(sig_before, sig_after)
    return Check(
        "随机链删片后同内容复原（全量签名）",
        diff <= 1e-12,
        f"复原最大偏差 {diff:.3e}（阈值 1e-12）",
        {"restore_diff": diff},
    )


def check_rejections() -> Check:
    problems: list[str] = []
    eng = Engine()
    load_canonical(eng)
    snapshot = _snapshot_jsonable(eng)

    def unchanged():
        now = _snapshot_jsonable(eng)
        if now != snapshot:
            problems.append("拒收后引擎状态发生变化")
            return False
        return True

    bad_configs = [
        (lambda: eng.reset_session(0, [0.0]), "维数0"),
        (lambda: eng.reset_session(-3, [0.0]), "负维数"),
        (lambda: eng.reset_session(1.5, [0.0]), "浮点维数"),
        (lambda: eng.reset_session("2", [0.0, 0.0]), "字符串维数"),
        (lambda: eng.reset_session(2, [0.0]), "初态长度不足"),
        (lambda: eng.reset_session(1, [float("nan")]), "NaN初态"),
        (lambda: eng.reset_session(1, [float("inf")]), "Inf初态"),
    ]
    for fn, label in bad_configs:
        err = _expect_reject(fn, label)
        if err is not None:
            problems.append(err.detail)
        unchanged()

    bad_shards = [
        (lambda: eng.submit(100, []), "空步骤片"),
        (lambda: eng.submit(100, [[1, 0.5, 1]]), "三元组行"),
        (lambda: eng.submit(100, [[2, 0.5, 1, 1]]), "标志2"),
        (lambda: eng.submit(100, [[1.0, 0.5, 1, 1]]), "浮点标志"),
        (lambda: eng.submit(100, [[1, -0.01, 1, 1]]), "门控<0"),
        (lambda: eng.submit(100, [[1, 1.0000000001, 1, 1]]), "门控>1"),
        (lambda: eng.submit(100, [[1, float("nan"), 1, 1]]), "门控NaN"),
        (lambda: eng.submit(100, [[1, [0.5, 0.5], [1, 1], [1, 1]]]), "dim1向量长度2"),
        (lambda: eng.submit(100, [[1, 0.5, float("inf"), 1]]), "输入Inf"),
        (lambda: eng.submit(100, [[0, 9, 9, float("nan")]]), "填充目标NaN仍须有限"),
    ]
    for fn, label in bad_shards:
        err = _expect_reject(fn, label)
        if err is not None:
            problems.append(err.detail)
        if eng.find_node(100) is not None or eng.shard_count != 2:
            problems.append(f"非法片 {label} 竟部分入树")
        unchanged()

    # 重复交片 / 未知换删查 / 未知交换
    for fn, label, status in [
        (lambda: eng.submit(1, [[1, 0.5, 1, 1]]), "重复交片", 409),
        (lambda: eng.replace(42, [[1, 0.5, 1, 1]]), "换未知片", 404),
        (lambda: eng.delete(42), "删未知片", 404),
        (lambda: eng.inspect(42), "查未知片", 404),
        (lambda: eng.swap(1, 42), "交换含未知片", 404),
    ]:
        err = _expect_reject(fn, label, status)
        if err is not None:
            problems.append(err.detail)
        unchanged()

    # 非法步长
    for lr, label in [(0, "步长0"), (-1.0, "负步长"), ("1", "字符串步长"),
                      (float("nan"), "NaN步长"), (float("inf"), "Inf步长")]:
        err = _expect_reject(lambda lr=lr: eng.apply_gd(lr), label)
        if err is not None:
            problems.append(err.detail)
        unchanged()

    # 空链空步更新必须拒收且初态保持
    empty = Engine(dim=2, initial=[0.2, -0.3])
    snap_empty = _snapshot_jsonable(empty)
    err = _expect_reject(lambda: empty.apply_gd(1.0), "空链GD", 409)
    if err is not None:
        problems.append(err.detail)
    if _snapshot_jsonable(empty) != snap_empty:
        problems.append("空步更新改动了初态")
    if empty.dashboard()["avg_loss"] is not None:
        problems.append("无有效步时均损应为空")

    return Check("非法输入/未知片/空步更新全部拒收且保现态",
                not problems, "; ".join(problems) or "全部拒收路径状态不变")


def check_dashboard_blank() -> Check:
    eng = Engine(dim=3, initial=[1.0, 2.0, 3.0])
    d = eng.dashboard()
    ok = d["avg_loss"] is None and d["initial_grad"] is None and \
        d["valid_steps"] == 0 and d["shard_count"] == 0
    # 全填充片（dim=1，填充门控允许越界）查片应全 0
    eng1 = Engine(dim=1, initial=[0.0])
    eng1.submit(5, [[0, 1.0, 2.0, 3.0], [0, 4.0, 5.0, 6.0]])
    ins = eng1.inspect(5)
    ok = ok and ins["valid_steps"] == 0 and ins["outgoing"] is None
    ok = ok and all(v == 0.0 for r in ins["rows"] for v in r["state"])
    return Check("无有效步留空；全填充片查片出 0", ok,
                 "avg_loss/grad=null，填充行全 0" if ok else "空态显示/填充输出错误")


def _snapshot_jsonable(engine: Engine) -> str:
    import json
    return json.dumps(numeric_signature(engine), sort_keys=True,
                      allow_nan=False, default=str)


def _snapshot_jsonable(engine: Engine) -> str:
    import json
    return json.dumps(numeric_signature(engine), sort_keys=True,
                      allow_nan=False, default=str)


# ---------------------------------------------------------------------------
# 拼包切点 + 初态校准 专项检查
# ---------------------------------------------------------------------------


def check_packing_canonical() -> Check:
    """新题面边界样例：切 3、4 → 2 有效段、损 1.37、4号门控梯度 -2；
    λ=0.5 校准 → z=2.707904、损 1.062433(≤1e-5)。"""
    eng = Engine()
    view = load_packing_demo(eng)
    problems = []
    if view["cuts"] != [3, 4]:
        problems.append(f"切点 {view['cuts']} != [3,4]")
    if view["segment_count"] != 2:
        problems.append(f"有效段数 {view['segment_count']} != 2")
    if abs(view["avg_loss"] - 1.37) > 1e-12:
        problems.append(f"分段均损 {view['avg_loss']} != 1.37")
    seg_means = [s["mean_loss"] for s in view["segments"] if s["valid"]]
    if len(seg_means) != 2 or abs(seg_means[0] - 0.74) > 1e-12 \
            or abs(seg_means[1] - 2.0) > 1e-12:
        problems.append(f"段损 {seg_means} != [0.74, 2.0]")
    ins4 = eng.inspect(4)
    g4 = ins4["rows"][0]["gate_grad"][0]
    if abs(g4 - (-2.0)) > 1e-12:
        problems.append(f"4号门控梯度 {g4} != -2")
    if ins4["segment_denominator"] != 2:
        problems.append(f"4号分段分母 {ins4['segment_denominator']} != 2")

    cal = eng.calibrate_initial(0.5)
    z = cal["z_after"][0]
    loss_after = cal["loss_after"]
    if abs(z - 2.707904) > 1e-6:
        problems.append(f"校准初态 {z!r} 与 2.707904 差>1e-6")
    if abs(z - 788 / 291) > 1e-12:
        problems.append(f"校准初态闭式解偏差 {z - 788 / 291}")
    if abs(loss_after - 1.062433) > 1e-5:
        problems.append(f"校准后损 {loss_after} 与 1.062433 差>1e-5")
    # 校准只改初态：切点与分片仍在
    if eng.cuts != [3, 4] or eng.shard_count != 3:
        problems.append("校准改动了切点/分片")
    return Check(
        "拼包样例：切3/4得2段、损1.37、4号∂g=-2；λ=.5→z=2.707904、损1.062433",
        not problems,
        "; ".join(problems) or
        f"J={view['avg_loss']:.9f}, g4={g4:.9f}, z*={z:.9f}, J(z*)={loss_after:.9f}",
        {"avg_loss": view["avg_loss"], "shard4_gate_grad": g4,
         "z_calibrated": z, "loss_after_cal": loss_after},
    )


def _random_cut_scenario(rng: random.Random):
    dim = rng.randint(1, 5)
    m = rng.randint(1, 9)
    sids = rng.sample(range(-6, 14), m)
    s0 = [rng.uniform(-2.0, 2.0) for _ in range(dim)]
    submission = []
    all_shards = []
    for sid in sids:
        k = rng.randint(1, 5)
        steps = []
        for _ in range(k):
            if rng.random() < 0.35:
                flag = 0
                g = [rng.uniform(-9.0, 9.0) for _ in range(dim)]
            else:
                flag = 1
                pick = rng.random()
                if pick < 0.1:
                    g = [0.0] * dim
                elif pick < 0.2:
                    g = [1.0] * dim
                else:
                    g = [rng.random() for _ in range(dim)]
            x = [rng.uniform(-3.0, 3.0) for _ in range(dim)]
            y = [rng.uniform(-3.0, 3.0) for _ in range(dim)]
            steps.append([flag, g, x, y])
        submission.append((sid, steps))
        all_shards.append((sid, steps))
    first_row = all_shards[0][1][0]
    if first_row[0] == 0:
        first_row[0] = 1
        first_row[1] = [rng.random() for _ in range(dim)]
    rng.shuffle(submission)
    # 切点：可落在不存在的片号、负号、越界空档；数量 0..6，唯一
    cut_pool = list(range(-8, 16))
    rng.shuffle(cut_pool)
    cuts = sorted(cut_pool[:rng.randint(0, 6)])
    rng.shuffle(cuts)  # 以乱序 add_cut，验证内部始终有序
    return dim, s0, submission, all_shards, cuts


def check_segment_random_conformance(trials: int = 250) -> Check:
    rng = random.Random(424242)
    worst = 0.0
    for trial in range(trials):
        dim, s0, submission, all_shards, cuts_add_order = _random_cut_scenario(rng)
        eng = Engine(dim=dim, initial=s0, seed=5000 + trial)
        for sid, steps in submission:
            eng.submit(sid, steps)
        for c in cuts_add_order:
            eng.add_cut(c)
        cuts_sorted = sorted(cuts_add_order)

        ref = brute_force_segments(dim, s0, all_shards, cuts_sorted)
        view = eng.dashboard()
        worst = max(worst, max_abs_diff(view["avg_loss"], ref["avg_loss"]))
        worst = max(worst, max_abs_diff(view["initial_grad"], ref["grad0"]))
        metric = eng.segment_metric()
        ref_means = [m["mean_loss"] for m in ref["segments"]]
        eng_means = [s["mean_loss"] for s in metric["segments"] if s["valid"]]
        worst = max(worst, max_abs_diff(eng_means, ref_means))
        if metric["valid_segments"] != len(ref_means):
            worst = math.inf

        # 逐片逐行比对（含分段分母与段内截断）
        for sid, _ in all_shards:
            ins = eng.inspect(sid)
            ref_rows = ref["steps"].get(sid, [])
            valid_idx = 0
            for row in ins["rows"]:
                if not row["valid"]:
                    if any(v != 0.0 for v in row["state"]) or \
                            any(v != 0.0 for v in row["gate_grad"]) or \
                            any(v != 0.0 for v in row["input_grad"]):
                        worst = math.inf
                    continue
                rr = ref_rows[valid_idx]
                valid_idx += 1
                worst = max(worst, max_abs_diff(row["state"], rr["state"]))
                worst = max(worst, max_abs_diff(row["gate_grad"], rr["gate_grad"]))
                worst = max(worst, max_abs_diff(row["input_grad"], rr["input_grad"]))
            if valid_idx != len(ref_rows):
                worst = math.inf

    ok = worst <= 1e-9
    return Check(
        f"切点分段随机一致性 {trials} 组（空段/负切点/乱序切点/填充）",
        ok,
        f"对分段暴力参考最大偏差 {worst:.3e}（阈值 1e-9）",
        {"worst_diff": worst, "trials": trials},
    )


def check_cut_restore_and_padding() -> Check:
    """增删切点复原 ≤1e-12；改填充/增删空片不影响分段结果 ≤1e-9。"""
    eng = Engine()
    load_packing_demo(eng)
    base_sig = numeric_signature(eng)
    worst = 0.0
    restore_worst = 0.0

    # 1) 在首段内部加一个切点（切在已存在的 2 号片处，片号 2 归入新开段），
    #    再删除 → 全量签名回到切前（≤1e-12）。
    eng.add_cut(2)
    # 原首段 {1,2} 被拆成 {1}（区间 (None,2)）与 {2}（区间 [2,3)），
    # 加上 {4} 段，共 3 个有效段；(3,4) 仍是空段。
    if eng.dashboard()["segment_count"] != 3:
        return Check("切点增删复原/分段", False,
                     f"加切2后有效段数 {eng.dashboard()['segment_count']} != 3")
    eng.remove_cut(2)
    restore_worst = max(restore_worst, max_abs_diff(base_sig, numeric_signature(eng)))

    # 2) 加一个落在空档的探针切点再删（产生/消除空段），复原。
    eng.add_cut(77)
    eng.remove_cut(77)
    restore_worst = max(restore_worst, max_abs_diff(base_sig, numeric_signature(eng)))

    # 3) 清空全部切点（逐个删）后，应与无切点的同款引擎全量一致。
    for c in list(eng.cuts):
        eng.remove_cut(c)
    ref = Engine()
    load_canonical(ref)  # 仅原样例两片；我们额外交过 4 号，需要补齐：
    ref.submit(4, [[1, 0.5, 0, 3]])
    no_cut_sig = numeric_signature(ref)
    # eng 此刻分片为 {1,2,4} 且无切点；与 ref 同构
    restore_worst = max(restore_worst, max_abs_diff(numeric_signature(eng), no_cut_sig))

    # 4) 改 1 号片填充行（垃圾值 + 多加填充），有效分段指标不变 ≤1e-9。
    proj0 = valid_projection(eng, [1, 2, 4])
    seg0 = eng.segment_metric()["avg_loss"]
    eng.replace(1, [[1, 0.5, 1, 1], [0, 12345.0, -999.0, 7.5],
                    [0, -0.0, 1e6, -1e6]])
    proj1 = valid_projection(eng, [1, 2, 4])
    worst = max(worst, max_abs_diff(proj0, proj1))
    worst = max(worst, abs(eng.segment_metric()["avg_loss"] - seg0))
    # 新增全填充片（任意垃圾值）不改变分段结果
    eng.submit(99, [[0, 999.0, 1.0, 2.0], [0, -8.0, 3.0, -4.0]])
    worst = max(worst, abs(eng.dashboard()["avg_loss"] - seg0))
    eng.delete(99)
    # 换片复原
    eng.replace(1, [[1, 0.5, 1, 1], [0, 9, 9, -9]])
    restore_worst = max(restore_worst,
                        max_abs_diff(no_cut_sig, numeric_signature(eng)))

    ok = worst <= 1e-9 and restore_worst <= 1e-12
    return Check(
        "切点增删复原≤1e-12；改填充/增全填充片偏差≤1e-9",
        ok,
        f"填充扰动最大偏差 {worst:.3e}；切点/换片复原最大偏差 {restore_worst:.3e}",
        {"padding_diff": worst, "restore_diff": restore_worst},
    )


def check_large_delta_gauge() -> Check:
    """协调大平移不变性：s0 加 Δ、目标加 Δ、有效输入加 (1-g)Δ（|Δ|≤1e8），
    均损与初态梯度相对原值/暴力参考差 ≤1e-6（检验大数值抵消下的稳定性）。"""
    problems: list[str] = []
    rng = random.Random(31337)
    eng = Engine()
    load_packing_demo(eng)
    j0 = eng.dashboard()["avg_loss"]
    g0 = eng.dashboard()["initial_grad"][0]
    base_payloads = {
        1: [[1, 0.5, 1.0, 1.0], [0, 9, 9, -9]],
        2: [[1, 0.8, -1.0, 2.0]],
        4: [[1, 0.5, 0.0, 3.0]],
    }

    def shifted(rows, delta):
        out = []
        for row in rows:
            flag, g, x, y = row
            if flag == 1:
                out.append([1, g, x + (1.0 - g) * delta, y + delta])
            else:
                out.append(row)
        return out

    worst = 0.0
    deltas = [1e8, -1e8, 1e7, -1e6, 12345.678,
              rng.uniform(-1e8, 1e8), rng.uniform(-1e8, 1e8)]
    for delta in deltas:
        eng.reset_initial([2.0 + delta])
        shifted_shards = []
        for sid, rows in base_payloads.items():
            new_rows = shifted(rows, delta)
            eng.replace(sid, new_rows)
            shifted_shards.append((sid, new_rows))
        dash = eng.dashboard()
        ref = brute_force_segments(1, [2.0 + delta], shifted_shards, [3, 4])
        worst = max(worst, abs(dash["avg_loss"] - j0),
                    abs(dash["initial_grad"][0] - g0),
                    abs(dash["avg_loss"] - ref["avg_loss"]),
                    abs(dash["initial_grad"][0] - ref["grad0"][0]))

    # D=3 向量 Δ
    eng3 = Engine(dim=3, initial=[0.5, -0.2, 1.0])
    rng3 = random.Random(77)
    shards3 = []
    for sid in (1, 2, 5, 7):
        rows = [[1, [rng3.random() for _ in range(3)],
                 [rng3.uniform(-2, 2) for _ in range(3)],
                 [rng3.uniform(-2, 2) for _ in range(3)]]
                for _ in range(rng3.randint(1, 3))]
        eng3.submit(sid, rows)
        shards3.append((sid, rows))
    eng3.set_cuts([2, 7])
    d0 = eng3.dashboard()
    dv = [rng3.uniform(-1e8, 1e8) for _ in range(3)]
    eng3.reset_initial([d0["initial"][t] + dv[t] for t in range(3)])
    shifted3 = []
    for sid, rows in shards3:
        new_rows = []
        for flag, g, x, y in rows:
            new_rows.append([flag, g,
                             [x[t] + (1.0 - g[t]) * dv[t] for t in range(3)],
                             [y[t] + dv[t] for t in range(3)]])
        eng3.replace(sid, new_rows)
        shifted3.append((sid, new_rows))
    d1 = eng3.dashboard()
    ref3 = brute_force_segments(3, d0["initial"][:], shards3, [2, 7])
    # 注意参考要用“平移后的数据 + 平移后的初态”
    ref3 = brute_force_segments(
        3, [d0["initial"][t] + dv[t] for t in range(3)], shifted3, [2, 7])
    worst = max(worst, abs(d1["avg_loss"] - d0["avg_loss"]),
                max(abs(d1["initial_grad"][t] - d0["initial_grad"][t])
                    for t in range(3)),
                abs(d1["avg_loss"] - ref3["avg_loss"]),
                max(abs(d1["initial_grad"][t] - ref3["grad0"][t])
                    for t in range(3)))
    if worst > 1e-6:
        problems.append(f"大 Δ 平移最大偏差 {worst:.3e} > 1e-6")
    return Check("大Δ协调平移(≤1e8)均损/初态梯度稳定 ≤1e-6",
                 not problems,
                 "; ".join(problems) or f"最大偏差 {worst:.3e}（阈值1e-6，稳定回退路径）",
                 {"worst_diff": worst})


def check_calibration_math_and_rejects() -> Check:
    """校准闭式解/λ=0 退化最近解/拒收保态/重置语义。"""
    problems: list[str] = []
    eng = Engine()
    load_packing_demo(eng)
    s0_before = list(eng.s0)

    # λ=0：无正则的 J 最小点 z=-bbar/Hbar = 388/91
    cal0 = eng.calibrate_initial(0.0)
    z0 = cal0["z_after"][0]
    if abs(z0 - 388 / 91) > 1e-12:
        problems.append(f"λ=0 解 {z0} != {388/91}")
    if cal0["loss_after"] >= cal0["loss_before"] - 1e-12:
        problems.append("λ=0 校准未降低均损到最优点")
    # 回写后切点保留
    if eng.cuts != [3, 4]:
        problems.append("校准后切点丢失")

    # 全部有效门控为 0 的场景：J 与 z 无关；λ=0 取距现初态最近（=原值），
    # λ>0 闭式解也恰为现初态。
    flat = Engine(dim=1, initial=[1.25])
    flat.submit(1, [[1, 0.0, 0.3, 0.7], [1, 0.0, -1.0, 2.0]])
    flat.add_cut(1)  # 切在 1 号片处：{1} 为新段，首段空跳过 → 1 个有效段
    snap = _snapshot_jsonable(flat)
    c_flat0 = flat.calibrate_initial(0.0)
    if abs(c_flat0["z_after"][0] - 1.25) > 1e-12:
        problems.append(f"退化 λ=0 未取现初态: {c_flat0['z_after']}")
    c_flat1 = flat.calibrate_initial(2.0)
    if abs(c_flat1["z_after"][0] - 1.25) > 1e-12:
        problems.append(f"退化 λ>0 解应为现初态: {c_flat1['z_after']}")

    # 非法 λ 全部拒收且初态/切点不变
    target = Engine()
    load_packing_demo(target)
    snap = _snapshot_jsonable(target)
    for bad, label in [(-0.1, "负λ"), (float("nan"), "NaNλ"),
                       (float("inf"), "Infλ"), ("0.5", "字符串λ"), (True, "布尔λ")]:
        try:
            target.calibrate_initial(bad)
            problems.append(f"非法 λ({label}) 竟被接受")
        except RejectError:
            pass
        if _snapshot_jsonable(target) != snap:
            problems.append(f"非法 λ({label}) 后状态变化")

    # 空校准（无有效步）拒收
    empty = Engine(dim=1, initial=[0.0])
    try:
        empty.calibrate_initial(0.5)
        problems.append("空校准竟被接受")
    except RejectError as exc:
        if exc.status != 409:
            problems.append(f"空校准状态码 {exc.status} != 409")
    if empty.dashboard()["initial"] != [0.0]:
        problems.append("空校准改动初态")

    # 切点拒收保态
    for fn, label, status in [
        (lambda: target.add_cut(3), "重号切点", 409),
        (lambda: target.remove_cut(123), "未知切点删除", 404),
        (lambda: target.add_cut(1.2), "浮点切点", 400),
        (lambda: target.add_cut("3"), "字符串切点", 400),
        (lambda: target.remove_cut(3.0), "浮点删切点", 400),
    ]:
        try:
            fn()
            problems.append(f"{label} 竟被接受")
        except RejectError as exc:
            if exc.status != status:
                problems.append(f"{label} 状态码 {exc.status} != {status}")
    if _snapshot_jsonable(target) != snap:
        problems.append("切点拒收后状态变化")

    # 重置清空切点；仅改初态保留切点
    target.reset_initial([5.0])
    if target.cuts != [3, 4] or abs(target.s0[0] - 5.0) > 1e-15:
        problems.append("仅重置初态未保留切点或初态未更新")
    target.reset_session(1, [9.0])
    if target.cuts != [] or target.shard_count != 0:
        problems.append("重置会话未清空切点/分片")
    return Check("校准闭式解/退化最近解/非法与空校准拒收/重置切点语义",
                 not problems, "; ".join(problems) or
                 f"λ=0→z={z0:.9f}；退化场景保持初态；全部拒收保态",
                 {"lambda0_z": z0})


def run_core_checks() -> list[Check]:
    return [
        check_canonical(),
        check_conformance_random(),
        check_padding_and_zero_shards(),
        check_delete_restore_random(),
        check_rejections(),
        check_dashboard_blank(),
        check_packing_canonical(),
        check_segment_random_conformance(),
        check_cut_restore_and_padding(),
        check_large_delta_gauge(),
        check_calibration_math_and_rejects(),
    ]
