# tierctl

模拟并比较本地**快/慢两层磁盘目录**的管理策略。不需要真的挂两块盘：给定一条可重放的访问序列，它把你关心的四件事算清楚并打印出来：

1. **两条温度规则**——小文件密集访问和大文件顺序读取不是同一条累加规则，工具同时实现“分层规则”和“单一规则”并可直接对比；
2. **迁移字节**——每轮提升/降级到底搬了多少字节，中途被中止的搬了多少废字节；
3. **读取等待**——调用者实际等了多少，按服务层、按“相对于迁移处于哪个阶段”拆分；
4. **迁移未完成时读者从哪里拿数据、旧副本何时释放**——双副本窗口的完整账本。

纯标准库，Python 3.10+。

```bash
python -m tierctl demo                 # 五条内置轨迹 + 两套温度规则对比
python -m tierctl selftest             # 37 项不变量自检
python -m tierctl gen mixed -o t.jsonl  # 生成确定性轨迹
python -m tierctl replay t.jsonl        # 单次回放报告
python -m tierctl compare t.jsonl       # 同一轨迹比 balanced/eager/lazy
python -m tierctl compare t.jsonl --heat  # 同一轨迹比分层的/单一的温度规则
python -m tierctl explain t.jsonl PATH  # 某个对象为什么在这个层
python -m unittest tests.test_tierctl   # 40 项回归测试（有 pytest 时也可 pytest -q）
```

## 为什么是两条温度规则

单一“每次访问 +1”的规则有两个方向的错误：

| 工作负载 | 单规则看到 | 单规则做错的判断 | 分层规则 |
|---|---|---|---|
| 24 MiB 的 ISO 被分 30 次读完 | 30 次访问 | 当成 30 个热点事件，搬 24 MiB | 按**字节**计热：`0.15 × 实际字节 / 文件大小`，一次完整顺序读 ≈ 0.15，远不到阈值 |
| 4 KiB 的配置被打开 30 次 | 30 次访问 | 和上面的 ISO 完全同级 | 按**逻辑访问**计热：`0.06 × min(small_size/size, 4)`；1 秒窗口内的连续打开合并为一次 |

因此 `heat.py` 里是两条独立的累加路径：

- **目录树对象**（`size ≤ small_size`，默认 128 KiB）按*逻辑访问*计热，小文件每字节更值钱（有上限，避免 1 字节文件无限放大）；
- **大对象**按*字节流*计热，无访问去重：重复读同一块是真实需求，而一次顺序读切成多少块都还是一次顺序读。

两条规则之上还有一个**回本闸门**（`promotion_verdict`），用秒而不是热度来判断“这次搬迁值不值”：

```
搬迁成本 = size/slow_read + size/fast_write
已观测收益 = 已读字节 × (1/slow_read − 1/fast_read) + 读次数 × (slow_lat − fast_lat)
只有 已观测收益 ≥ gate_factor × 搬迁成本 才提升
```

只看已观测需求，不做外推。单次顺序读因此既过不了热度、也过不了回本；两次完整顺序读才过。当热度说“是”而回本说“否”时，计数为 `false-hot` 事件——这正是单规则模式的代价，被明确报告而不是隐藏。

可以先在 `single-rule-trap` 轨迹上看到两套规则的差异：

```bash
python -m tierctl gen single-rule-trap -o trap.jsonl
python -m tierctl compare trap.jsonl --heat
```

## 迁移未完成时，读者从哪里拿数据

对象在迁移期间有**两份副本**：源副本仍在服务，目标副本已经写入但**尚未发布**（视为未完成、不可见）。发布是原子重命名：

```
src 副本创建（已发布）
  └─ 拷贝进行中：读 → src（报告记 src-while-copying）
  └─ 拷贝完成 → publish：dst 副本 Published，src 副本 Stale（不可再供新读者）
       ├─ 此刻没有读者持有 src → 立即 release，src 从账本移除
       └─ 有读者在 publish 之前打开了 src 且尚未读完 → src 保持到该读者结束
            （报告记 stale-src-drained，avg stale hold 给出平均持有时间）
  └─ publish 之后的新读 → dst（报告记 dst-after-publish）
```

关键不变量（自检和测试都覆盖）：

- 新读者**永远**不会被交给未发布的副本；
- 迁移**不会**让读另一个对象的读者等待整个拷贝时长，只会因为带宽争用变慢；
- 陈旧副本不会被提前释放，也不会被无故多留：`released == max(published, 最后一个跨发布读者的完成时刻)`。

## 目标层吃紧，以及“中途变热”的对象

快层准入不是“填满为止”，而是先留出 `reserve_bytes` 给双副本和下一个热点。空间不够时按顺序尝试：

1. 降级快层上真正冷的对象（热度低于 `promote_hot × demote_factor`，且空闲超过 `idle_demote_sec`）；
2. 排队中的提升**不会**因为空间失败——它留在队列里，等降级完成腾出空间后启动；
3. 装不下的超大对象单独计数 `too-large`，永不反复重试。

**中途变热**是设计核心。一个正在被降级的对象如果重新被读到、且热度回到“值得保留”，引擎立刻中止降级：丢弃未发布的慢层副本，对象留在快层。中止时已搬运的字节按时间比例记为 `wasted_bytes`。这条路径在 `selftest.property_hot_mid_demotion_is_rescued` 里有确定性复现。

```
$ python -m tierctl selftest
...
ok    property: an object that heats up mid-demotion is rescued
ok    property: a stale source copy drains instead of vanishing
```

## 报告怎么读

`python -m tierctl demo` 和 `compare` 的核心列：

| 列 | 含义 | 为什么单独看 |
|---|---|---|
| `migration bytes` | 引擎实际搬运的字节（提升+降级） | 搬迁成本，不等于收益 |
| `total read wait` | 调用者等待时间总和 | 用户感知，和搬运量可能反向 |
| `peak double copy` | 双副本同时存在的峰值字节 | 容量和写放大风险 |
| `avg stale hold` | 旧副本在 publish 之后的平均持有时间 | 数据一致性窗口 |
| `reads on src copy` | 迁移进行中仍由源副本服务的读 | “末完成时读者从哪拿数据” |
| `reads on stale src` | 因持有旧句柄而延长旧副本寿命的读 | 旧副本何时能释放 |
| `deferred` | 因目标层空间不足推迟的提升次数 | 容量压力 |

`eager` 策略在 build 轨迹上是一个典型例子：

```bash
python -m tierctl gen build -o build.jsonl
python -m tierctl compare build.jsonl
```

命中率从 49% 升到 56%，等待从 2.2 s 降到 1.7 s，代价是迁移字节从 6.5 MiB 涨到 57.7 MiB、双副本峰值从 96 KiB 涨到 48 MiB、被判定为热的对象从 160 个涨到 267 个。读确实变快了，但每省下 1 ms 等待多搬了约 0.097 MiB；`compare` 把两本账并排列出，不替你下结论。

## 轨迹格式

JSON Lines，一行一个操作，`t` 为秒、单调不减：

```json
{"op":"create","t":0.0,"path":"proj/src/main.c","size":8192}
{"op":"read","t":0.5,"path":"proj/src/main.c","bytes":4096}
{"op":"write","t":0.6,"path":"proj/out/app.o","bytes":4096}
{"op":"stat","t":0.7,"path":"proj/src/main.c"}
{"op":"list","t":0.8,"dir":"proj/src"}
{"op":"delete","t":0.9,"path":"proj/out/app.o"}
```

- 首次引用需要 `create`（带 `size`），或 `read` 自带 `size`；
- `read`/`write` 的 `bytes` 默认整文件，不允许超过文件大小；
- `list` 对目录下所有现存对象产生一次元数据访问；
- `delete` 不存在的路径会报错并给出行号——轨迹记录的是真实发生过的事，静默忽略只会掩盖轨迹本身的错误。

`gen` 的五个内置形状：`mixed`（混合工作站）、`build`（大量小目标文件+一次大输入流）、`media`（大文件顺序流主导）、`cold-start`（冷启动逐步升温）、`single-rule-trap`（专门分离两条温度规则）。

## 代码结构

```
tierctl/
  config.py    Policy（全部旋钮与取舍说明）、预设、tier 速度档位
  heat.py      两条温度规则、回本闸门
  tiers.py     Tier/Copy/ObjectState/Ledger/Migration（副本生命周期）
  trace.py     轨迹解析与确定性生成
  engine.py   确定性时间线：读/写、发布、释放、调度、救援
  metrics.py   字节账本与等待账本
  report.py    human/machine 两种报告
  selftest.py  不变量 + 行为属性检查
  cli.py       命令行
tests/test_tierctl.py
```

引擎不使用墙钟、不用随机数：同一轨迹 + 同一策略，两次回放的 `summary` 逐字段相等（`check_determinism`）。
