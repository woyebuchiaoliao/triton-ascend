# Triton-Ascend 同步点学习清单（Sync Study List）

> 目标：系统梳理 triton-ascend 中“同步点”相关能力，包括 block/core 间同步、算子后续同步、图优化中的 sync 注入与运行时同步。

## 0. 建议学习路径（先总览再深入）

1. **语言层 API（你在 kernel 里会直接写的）**
2. **IR Builder/语义层（API 如何落成 IR）**
3. **TritonAscend 自定义 op 到 HIVM SyncOp 的转换**
4. **DAG Sync 图优化（自动插入 sync + 数据搬运）**
5. **DAGScope / DAGSSBuffer（与 sync 协同的布局/拷贝/作用域处理）**
6. **编译流水线位置（什么时候跑 DAG sync）**
7. **运行时同步（sync lock、stream synchronize）**
8. **测试样例（快速验证理解）**
9. **底层模板中的 wait_flag/pipe_barrier（硬件语义映射）**

---

## 1. 语言层：显式同步 API（最先学）

### 1.1 `sync_block_set / sync_block_wait / sync_block_all`
- 入口在 `third_party/ascend/language/cann/extension/core.py`：
  - `create_sync_block(...)` 约束 sender/receiver 只能是 `cube` 或 `vector`，并校验 event id（0~15）。
  - 默认 pipe 逻辑：
    - sender=cube 时默认 `PIPE_FIX -> PIPE_MTE2`
    - sender=vector 时默认 `PIPE_MTE3 -> PIPE_MTE2`
  - 提供 `sync_block_set`、`sync_block_wait`、`sync_block_all` 三类接口。

### 1.2 `debug_barrier`
- 同文件定义 `SYNC_IN_VF` 枚举和 `debug_barrier(...)`。
- 用于调试/约束向量流水线内部同步点（如 VV_ALL 等模式），常用于“验证是否缺同步”。

### 1.3 语义层如何真正发 IR
- `third_party/ascend/language/cann/extension/semantic.py` 中：
  - `create_sync_block_set/create_sync_block_wait` 会把 int/constexpr 转成 tensor handle 后调用 builder。
  - `debug_barrier` 调用 `builder.create_debug_barrier(...)`。

---

## 2. Builder 与 IR 绑定：Python API 如何变成后端 Op

### 2.1 统一 builder 注入
- `third_party/ascend/language/cann/extension/builder.py`
- `setup_unified_builder(...)` 挂载：
  - `sync_block_set`
  - `sync_block_wait`
  - `sync_block_all`
  - `create_debug_barrier`

### 2.2 C++ 端 `ascend_ir.cc` 的构建逻辑
- `third_party/ascend/ascend_ir.cc`：
  - `GetCore(...)` 根据 sender/opName 推导同步 op 的执行 core（CUBE / VECTOR）。
  - `buildSyncBlockOp(...)` 统一创建 `hivm::SyncBlockSetOp / SyncBlockWaitOp`。
  - `sync_block_all` 会映射 mode（all_cube/all_vector/all/all_sub_vector）到 `hivm::SyncBlockOp`。

---

## 3. Dialect & 转换：自定义 op 到 HIVM 同步原语

### 3.1 TritonAscend dialect 的 custom op 入口
- `third_party/ascend/include/Dialect/TritonAscend/IR/TritonAscendOps.td`
- `ascend.custom` 文档示例直接提到了 `sync_block_wait`，说明 sync 能通过 custom op 进入 IR。

### 3.2 TritonToHIVM 同步转换
- `third_party/ascend/lib/TritonToHIVM/TritonToHIVM.cpp`
- `TritonCustomOpToHIVMSyncOpConversion` 负责将：
  - `sync_block_set` -> `hivm::SyncBlockSetOp`
  - `sync_block_wait` -> `hivm::SyncBlockWaitOp`
  - `sync_block_all` -> `hivm::SyncBlockOp`

---

## 4. 图优化重点：`dag-sync`（你最关心的“sync 图优化”核心）

### 4.1 Pass 定义
- `third_party/ascend/include/TritonAffinityOpt/Passes.td`
- `DAGSync : Pass<"dag-sync", "mlir::ModuleOp">`，摘要即 “DAG sync”。

### 4.2 实现主逻辑（必读）
- `third_party/ascend/lib/TritonAffinityOpt/DAGSync.cpp`
- 关键点：
  1. 构图后识别 producer/consumer 的 `CoreType`（CUBE_ONLY / VECTOR_ONLY / 混合）。
  2. 若出现 `CUBE <-> VECTOR` 跨核依赖，自动插入：
     - `SyncBlockSetOp`
     - `SyncBlockWaitOp`
  3. 同时插入数据搬运（如 cube->vector / vector->cube copy 流程），确保同步与数据一致性配套。
  4. 专门处理 **跨 block** 与 **scf.for iter_args** 的同步插入（`processScfForSync`）。
  5. 通过 flag（取模 14）管理 event id 复用。

### 4.3 你要重点跟的函数
- `runOnOperation`
- `insertSyncAndMovement`
- `insertSyncAndMovementForCrossBlock`
- `processScfForSync`
- `FindLastestPosition / FindEarliestPosition`（同步点插入位置策略）

---

## 5. 与 DAGSync 协同的两个 Pass

### 5.1 `dag-scope`
- `third_party/ascend/lib/TritonAffinityOpt/DAGScope.cpp`
- 文件中有针对 `sync_block_set` 邻近关系的查找逻辑（例如 fixpipe/copy 后寻找匹配 sync）。
- 你可以把它理解为：在 scope / op 排布层面为 sync 的正确落位服务。

### 5.2 `dag-ssbuf`
- `third_party/ascend/lib/TritonAffinityOpt/DAGSSBuffer.cpp`
- 在共享缓冲相关转换中显式插入 `sync_block_wait/set`，处理 CUBE / VECTOR 两侧控制同步。

---

## 6. 编译流水线：sync 图优化在什么时候跑

- `third_party/ascend/backend/compiler.py`：
  - 当 `metadata["add_auto_scheduling"]` 开启时，顺序大致为：
    1) `add_dag_sync`
    2) `add_dag_scope`
    3) CSE/Canonicalizer
    4) `add_dag_ssbuffer`
- `third_party/ascend/triton_ascend.cc` 暴露了 `add_dag_sync/add_dag_scope/add_dag_ssbuffer` 到 Python pass manager。

这说明：**sync 优化不是孤立 pass，而是与 scope / ssbuffer 联动执行**。

---

## 7. 运行时同步：算子后续同步与锁

### 7.1 Host 侧显式同步（你提到“计算 op 后续同步”）
- 教程/测试中大量使用：
  - `stream.synchronize()`
  - `torch.npu.synchronize()`
- 这属于 host 侧等待设备任务完成，常用于 benchmark、正确性校验与阶段边界。

### 7.2 sync block lock 机制（runtime stub 侧）
- `third_party/ascend/backend/compiler.py` 会从回调库推断：
  - `lock_num`
  - `lock_init_val`
- `third_party/ascend/backend/driver.py` 生成的 C++ launch stub 中：
  - 分配 `syncBlockLock` 内存
  - 初始化 lock 数据
  - 作为 kernel 参数传入
- `third_party/ascend/backend/backend_register.py` 提供 MindSpore/TorchNPU 平台化分配策略。

这部分是“图里插 sync”在 runtime 执行层的承接点。

---

## 8. 快速上手测试（建议按顺序跑）

1. `third_party/ascend/unittest/pytest_ut/test_sync_block.py`
   - 手写 set/wait，验证显式同步 API。
2. `third_party/ascend/unittest/pytest_ut/test_sync_block_all.py`
   - 验证 `all_cube/all_vector/all/all_sub_vector`。
3. `third_party/ascend/unittest/pytest_ut/test_ascend_barrier.py`
   - 验证 `debug_barrier` 能生成预期 annotation。
4. `third_party/ascend/unittest/Conversion/950PR/TritonToLinalg/*_use_analysis.mlir`
   - 观测复杂图下自动插入的大量 `hivm.hir.sync_block_set/wait` 结果。

---

## 9. 更底层（可选进阶）

- `third_party/ascend/AscendNPU-IR/bishengir/lib/Template/include/...`
- 你会看到大量 `wait_flag` / `pipe_barrier` 宏调用。
- 这层反映的是硬件流水线级同步（PIPE_V / PIPE_MTE* / PIPE_FIX 等），是上层 sync_block 语义的“更底层实现语境”。

---

## 10. 给你的“重点学习 list”（精简版）

### P0（先学）
1. `language/cann/extension/core.py` 的 `sync_block_*` 与 `debug_barrier`
2. `ascend_ir.cc` 的 `buildSyncBlockOp/GetCore`
3. `lib/TritonToHIVM/TritonToHIVM.cpp` 的同步转换
4. `lib/TritonAffinityOpt/DAGSync.cpp` 的四个核心函数（runOnOperation + 三个insert/process）

### P1（理解自动调度链路）
5. `backend/compiler.py` 中 add_auto_scheduling 的 pass 顺序
6. `lib/TritonAffinityOpt/DAGScope.cpp` 与 `DAGSSBuffer.cpp` 中 sync 配套逻辑

### P2（运行时 & 验证）
7. `backend/compiler.py` + `backend/driver.py` + `backend_register.py` 的 lock 分配与参数传递
8. 三个 pytest（sync_block / sync_block_all / ascend_barrier）
9. Conversion 的 `*_use_analysis.mlir` 观察自动插入结果

### P3（硬件语义深化）
10. BishengIR Template 中 `wait_flag/pipe_barrier` 族

---

## 11. 你后续可以做的两步（我建议）

1. 我可以下一步给你画一张“**从 Triton kernel 到 HIVM SyncOp 再到 runtime lock**”的端到端时序图（按 pass 阶段分层）。
2. 我也可以再给你做一份“**DAGSync.cpp 逐函数导读**”（逐段解释每个同步插入分支在处理什么依赖图形态）。


## 12. 你提到的 4 个问题：逐条拆解

### 12.1 Triton 层三个 block 级 sync op 到底是什么意思？（`sync_block_set / wait / all`）

> 先记一个最重要心智模型：
> - `set` = **生产者发信号**（我这边数据/阶段准备好了）
> - `wait` = **消费者等信号**（没等到就不能继续）
> - `all` = **范围栅栏**（在 cube/vector/all/all_sub_vector 范围做统一同步）

#### A) `sync_block_set(sender, receiver, event_id, sender_pipe, receiver_pipe)`
- 用法语义：在 `sender` 一侧“置位事件 event_id”。
- 典型场景：CUBE 产出结果，准备给 VECTOR 用；在 producer 侧先 set。

#### B) `sync_block_wait(sender, receiver, event_id, sender_pipe, receiver_pipe)`
- 用法语义：在 `receiver` 一侧“等待同一个 event_id”。
- 典型场景：VECTOR 在真正读取/消费 CUBE 结果前 wait。

#### C) `sync_block_all(mode, event_id)`
- 用法语义：对更大范围做统一同步：
  - `all_cube`
  - `all_vector`
  - `all`
  - `all_sub_vector`
- 其实现会映射到 `SyncBlockMode`（ALL_CUBE / ALL_VECTOR / ALL / ALL_SUB_VECTOR）。

#### D) 参数规则（容易卡住）
- sender/receiver 仅支持 `cube`/`vector`，且不允许同侧（只支持跨侧同步）。
- event_id 范围是 0~15。
- 未指定 pipe 时会走默认映射（cube: FIX->MTE2, vector: MTE3->MTE2）。

---

### 12.2 用 Flash Attention 例子拆 `set/wait/all` 怎么理解？

你给的 `tutorials/04-fused-attention.py` 这个版本里，内核本身没有手写 `al.sync_block_set/wait/all`，只有注释提到 barrier 帮助调度两段循环。也就是：**它把“显式同步”更多交给后续编译器 pass（尤其 dag-sync）去自动补。**

可以这样把 FA 的前向阶段想成（概念图，不是源码原样）：

1. **阶段 A（偏 CUBE 重计算）**
   - 做块级 QK^T、累积等计算；
   - 若结果后续要被 VECTOR 侧处理（如归一化/重排/拷贝链），则在生产点附近插：
   - `sync_block_set("cube", "vector", flag, ...)`

2. **阶段 B（偏 VECTOR 消费）**
   - 在真正消费前：
   - `sync_block_wait("cube", "vector", flag, ...)`

3. **如果是全局收敛点（例如某些 all 模式屏障）**
   - 则用 `sync_block_all(...)`。

对应到本项目实现，自动插入就是由 DAGSync 的 `insertSyncAndMovement` / `insertSyncAndMovementForCrossBlock` 识别 CUBE<->VECTOR 依赖后完成（并伴随数据搬运）。

---

### 12.3 `al.scope(core_mode="cube")` 这个 scope op 干嘛的？语义是什么？

一句话：`al.scope` 是**“核心类型约束 + 区域封装”**，它告诉编译器“这一段代码优先放到哪类 core（cube/vector）执行”，并形成独立 region，便于后续 pass 做切分、插 sync、做搬运。

关键语义点：
1. `core_mode` 只能是 `cube` 或 `vector`。
2. codegen 会把 `with al.scope(...)` 变成 `scope.scope` operation（有 region）。
3. `core_mode` 会落成 `hivm.tcore_type` 属性。
4. 可选 `disable_auto_sync=True` 会打上 `hivm.disable_auto_sync` 属性，控制自动同步行为。
5. scope 内定义的值可“逃逸”到外层（通过 scope return/result 的 SSA threading 回传）。

所以 scope 本身不是“同步指令”，但它是后续同步优化（dag-scope/dag-sync）识别边界和分区的重要结构。

---

### 12.4 `dag-sync / dag-scope / dag-ssbuf` 三个 pass 到底在干嘛？runOnOperation 做了什么？后续会转到什么 op？

#### (1) `dag-sync`
- 作用：在 DAG 上识别 CUBE<->VECTOR 依赖，自动插入 `SyncBlockSetOp/SyncBlockWaitOp`，并插入数据搬运。
- `runOnOperation` 主要做：
  1. 为每个 `triton::FuncOp` 建图；
  2. 遍历 op 与输入依赖；
  3. 命中跨核依赖就调用 `insertSyncAndMovement`；
  4. 处理跨 block 场景与 `scf.for` iter_args 的专门逻辑。
- 产出层面：IR 中出现 `hivm::SyncBlockSetOp / SyncBlockWaitOp` 以及配套 copy/reshape/trans 等搬运链。

#### (2) `dag-scope`
- 作用：按 scope/core 对代码区域做封装与切分，并为 buffer wait 场景补/调 sync。
- `runOnOperation` 主要做：
  1. 把 `memref.alloc` 提前到函数入口；
  2. 依据图管理器拿到图信息；
  3. `encapsulateWithScope` + `SplitScope` 做 region 切分；
  4. `addSyncOpsForBufferWait` 做额外同步补齐。
- 产出层面：更结构化的 `scope.scope` 区域 + 补齐后的 `sync_block_set/wait` 排布。

#### (3) `dag-ssbuf`
- 作用：围绕 shared storage buffer / 双缓冲流程改写控制流与依赖，并进一步补同步。
- `runOnOperation` 主要做：
  1. `AddIfCondition`：构建/规范控制分支；
  2. `FlowSssbuf`：推进 ssbuffer 数据流重写；
  3. `ControlSsbufV2`：插入/调整 sync 控制；
  4. `ChangeAdvanceOpForm`：规避 advance 在 if 中的问题；
  5. `WalkAIVNestedForAndProcess(...,2)`：处理嵌套 for 与双缓冲依赖。
- 产出层面：if/for 结构、双缓冲相关改写、以及更多和 ssbuffer 对齐的 sync 布局。

---

### 12.5 你问“除了这 3 个 pass，triton-ascend 层还有没有 sync 相关 op/pass？”

有，至少这几块你也该纳入：

#### A) Triton->HIVM 的 sync lowering pass
- pass: `triton-to-hivm`
- 作用：把 `ascend.custom` 里的 `sync_block_set/wait/all` 降到 `hivm::SyncBlock*Op`。

#### B) TritonToStructured 的 lock/unlock 插入
- 文件在 `TritonToStructured/MemOpConverter.cpp`
- 会插入：
  - `CreateSyncBlockLockOp`
  - `SyncBlockLockOp`
  - `SyncBlockUnlockOp`
- 作用：处理某些 mask fallback store 等场景的临界区保护。

#### C) 后端编译阶段的 HIVM 同步选项（NPU 编译器侧）
- 在 `backend/compiler.py` 里可看到一系列开关：
  - `--enable-hivm-graph-sync-solver`
  - `--enable-hivm-unit-flag-sync`
  - `--enable-hivm-inject-barrier-all-sync`
  - `--enable-hivm-inject-block-all-sync`
  - `--disable-auto-inject-block-sync`
  - debug 可打印 `--bishengir-print-ir-after=hivm-inject-sync`
- 这些是进入 Bisheng/NPU 编译器后的同步注入/求解策略，不在 Triton pass manager 内部实现。

---

## 13. “同步相关 pass 的运行顺序”给你一版清晰图

### 13.1 Triton-Ascend（Python PM 可见）
当 `add_auto_scheduling=True`：
1. `dag-sync`
2. `dag-scope`
3. `cse + canonicalizer`
4. `dag-ssbuf`
5. `cse + canonicalizer`
6. 后续再进 `triton_to_structure / ... / triton_to_hivm / triton_to_llvm ...`

### 13.2 NPU 编译器（Bisheng/HIVM，外部阶段）
- 通过 compiler options 控制 sync 注入策略（graph sync solver、inject block/barrier/all sync 等）。
- 这阶段的精确 pass 内部顺序在本仓库里没有完整源码，只能从选项与 dump 点（`hivm-inject-sync`）推断同步注入发生于 HIVM 编译阶段。

