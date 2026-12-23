# G3 右臂与 Sharpa 手的混合规划和 CPU 对照评测

生成单条轨迹用 [plan_mogen_mixed.py](plan_mogen_mixed.py)。对照评测用 [plan_mogen_cpu.py](plan_mogen_cpu.py)。两个入口的抽样、尝试次数和成功率口径不同。

在 BODex 的 `dev_lds2` 基础上，`plan_mogen_cpu.py` 为同一条成功抓取生成多条接近轨迹。适用于单个刚体、桌面场景、单帧 pregrasp 和单帧 grasp。保留原有 cuRobo 入口 `plan_mogen_dexonomy.py`，两者共用 G3 姿态采样、场景变换、起始关节角、绕路筛选和末端速度重定时。CPU 入口用 Dexonomy 的 MuJoCo 模型做正运动学和碰撞查询，用 [Mink](https://github.com/kevinzakka/mink) 解手掌差分逆运动学，用 [OMPL](https://ompl.kavrakilab.org/planners.html) 做关节空间搜索。无需 CUDA 设备或编译 cuRobo 内核。

## 在金山运行

从 BODex 仓库根目录执行。需要包含 G3 模型、物体和桌子资产的 Dexonomy，以及其 Python 环境。当前机器的 Dexonomy 环境已有 MuJoCo 3.3.3 和 qpsolvers 4.8.0，另外三个包安装在工作区的 `.moplan-deps`，版本由 `requirements-cpu.in` 固定。只读取可信来源的 NPY，文件含 pickle 对象。

```bash
DEX=/path/to/Dexonomy
P="$HOME/.conda/envs/dexonomy/bin/python"
RUN=/path/to/right_sharpa
LIB="$PWD/../.moplan-deps"
# 当前工作区已安装。新工作区在已有 Dexonomy 环境上执行下一行。
# uv pip install --python "$P" --target "$LIB" --no-deps -r example_grasp/requirements-cpu.in
export PYTHONPATH="$LIB:$PWD/src:$PWD/example_grasp:$DEX"
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

"$P" example_grasp/plan_mogen_cpu.py "$RUN/succ_grasp" \
  --target pregrasp --limit 16 --workers 2 --evaluate -o ../runs/preview
```

输出目录必须是新路径，以免覆盖已有结果或把旧的成功标记算入当前批次。目录输入按 `模板/物体/场景类型/场景名/*_grasp.npy` 取样，每个物体抽一个抓取。也可以传单个 NPY 或纯文本列表。列表每行填写一个抓取的绝对路径，支持第二列用制表符分隔的原始 cuRobo `traj_data` 文件路径。同一批次使用不同的抓取相对路径。保留原始 `succ_grasp` 路径，避免将符号链接解引用到 `grasp_data`。

固定场景对比时，第二列提供桌子、底盘、身体姿态和物体位姿。程序从原始抓取与物体的相对变换恢复三个手部目标，检查它们和参考文件一致，再独立求解手臂。启用评测时会在输出目录复制一份参考轨迹，供同一 Dexonomy 评测器复测。评测器可能向失败的轨迹追加仿真数组，原始输入始终只读。

```bash
"$P" example_grasp/plan_mogen_cpu.py ../runs/paired.txt \
  --target grasp --workers 2 --evaluate -o ../runs/replay
```

## 默认 S 联合规划

在上面的环境里恢复调度器分配的 GPU 可见性。使用与本分支 CUDA 源码匹配的 cuRobo 扩展。CPU 侧的 `sco_cpu`、`native_geo` 和 `vamp_g3` 由 [build.sh](g3_s/native/build.sh) 构建，需要 Linux x86-64、AVX2、FMA、CMake、g++、dpkg-deb、MuJoCo 3.3.3 和 pybind11。脚本使用本地第三方源码和包缓存，默认从仓库同级的 `runs` 读取。可设置 `G3_BUILD_DEPS` 指向包含以下两个目录的路径。

- `c4_cpu_2b44/build/` 下放置 `osqp.tgz`（OSQP 1.0.0）、`qdldl.tgz`（0.1.8）和 `upstream.tgz`（解压后包含 `trajopt-master/trajopt_sco` 和 `trajopt-master/trajopt_common`）。`lib/` 下放置 Ubuntu 22.04 的 libboost1.74-dev、libeigen3-dev、libjsoncpp-dev 和 libjsoncpp25 的 deb 包。
- `vamp_f2d7/` 下放置 VAMP 源码目录 `upstream/` 和依赖目录 `deps/nigh/`、`deps/pdqsort/`、`deps/cddlib/`。

```bash
PYTHON="$P" G3_NATIVE_DIR="$LIB" bash example_grasp/g3_s/native/build.sh
LIST=/path/to/inputs.txt  # 每行一个 succ_grasp 文件的绝对路径
"$P" example_grasp/plan_mogen_mixed.py "$LIST" --closure s --max-attempts 3 \
  --schedule auto --batch-size 16 --batch-wait 0.30 --seed 123 \
  -o ../runs/g3-production
```

每个输入只准备一次场景和目标。根据桌面间距将 pregrasp、grasp 和 squeeze 一起上抬，保持至少 1 mm 间隙。场景或固定目标无法通过初检时，直接记为失败，仍计入总输入数。每次规划将 α 在 [0.05, 0.30] 内重新均匀采样。29 个关节联合优化，指令到达中间目标前保持 3 mm 物体间隙，之后按二次曲线减小至 0。沿用 YAML 的路径长度与绕路阈值。

CPU 端只维护一套 TrajOpt 目标函数。普通初始化 `trajopt` 采用 88 个几何采样点，VAMP 初始化 `vamp_trajopt` 采用 30 个。两者使用相同的 13 个三次 B 样条控制点、固定的手臂和手指平滑权重、空间与时间方向引导、每类最近碰撞距离和 62 次迭代上限。几何密度只影响离散采样及相应残差归一化，指令检查和仿真验收仍为 150 Hz / 300 Hz。

同一个输入一次只派发一个候选。指令检查通过后才送入 MuJoCo。提起成功、实际接近间距合规、接近阶段物体横向位移不超过 1 mm、全程桌面间距合规才算通过。首次通过立即结束，只将该次结果写入 `traj_data` 和 `succ_traj`。调小 `--max-attempts` 到 1 或 2 可以控制计算量。输入之间异步执行，`results.jsonl` 按完成顺序记录，按 `source` 对齐不同运行。

- `--schedule auto` 在有空闲 GPU 批次位置时分配 cuRobo，队列满时先做普通初始化的 TrajOpt，再尝试 VAMP 引导的 TrajOpt。每种方法每条最多一次。有卡时第三轮补齐未试过的方法。
- `--schedule gpu-first` 固定为 cuRobo、普通初始化的 TrajOpt、VAMP 引导的 TrajOpt。`--schedule cpu-first` 固定为普通初始化的 TrajOpt、VAMP 引导的 TrajOpt、cuRobo。固定顺序便于比较不同尝试预算。无 GPU 时使用 `--gpu-workers 0`，第三轮改为用新的 α 重试普通初始化的 TrajOpt。
- 默认每张可见 GPU 一个常驻进程。按 CPU 配额的四分之一向下取整分配独立仿真进程，余下 CPU 扣除 GPU 进程后负责场景、CPU 规划和检查。29 核四卡默认使用 18 个 CPU 进程、7 个仿真进程、4 个 GPU 进程。可分别通过 `--cpu-workers`、`--eval-workers`、`--gpu-workers` 调整。

### 四卡、29 核的生产参数

同一万条不同抓取各跑一遍，自动调度下最多 1、2、3 次分别得到 488、1,985、2,206 条合格轨迹，折算每小时 3,611、5,637、5,174 条。生产吞吐优先时使用下面的两次配置。覆盖优先时可保留默认的三次上限。第三次使用 VAMP 搜索初值，再用同一 TrajOpt 求解。测试排除了初始化和预热时间，按容器 CPU 配额和全部四卡计算利用率。

```bash
"$P" example_grasp/plan_mogen_mixed.py "$LIST" --closure s --schedule auto \
  --max-attempts 2 --cpu-workers 24 --eval-workers 6 --gpu-workers 4 \
  --batch-size 16 --batch-wait 1.0 --seed 123 -o ../runs/g3-production-2
```

该实测显式配置了进程数和组批等待时间。在独立的 320 个抓取中，自动调度最多两次的产量仅领先 CPU 优先一次约 1.2%。完整清单上只比较了自动调度的三档预算。

## 旧版按概率生成轨迹

使用上面的 Python 环境和 `PYTHONPATH`。在有卡的节点上保留调度器分配的 GPU 可见性。若在当前终端运行过上面的 CPU 命令，请先恢复原有的 `CUDA_VISIBLE_DEVICES`。cuRobo 需要与 PyTorch 和 CUDA 匹配的 BODex 扩展。本工作区复用了 Dexonomy 同版本 BODex 的五个 curobolib 扩展，混合入口按 Dexonomy 的轨迹模式设置 `DISABLE_GRASP_SYN=true`。

```bash
"$P" example_grasp/plan_mogen_mixed.py ../runs/fresh.txt \
  --config example_grasp/mixed_planning.yaml --seed 123 --target pregrasp \
  -o ../runs/mixed/my-pregrasp
```

输入支持原始 `succ_grasp` 目录、单个 NPY 或每行一个抓取路径的列表。可将上面的列表替换为 `"$RUN/succ_grasp" --limit 64`。每个输入只保留一条通过的轨迹。不要向混合入口提供含参考轨迹的双列列表。它会直接调用对应规划器，cuRobo 从原始目标重新求解。

### 混合规划的并发设置

默认使用 `--mode parallel`。下面两条命令用同一份清单、相同的种子和阈值按顺序对照，分别写入新目录。清单包含 192 个不同物体的抓取。

```bash
LIST=../runs/parallel/inputs.txt
"$P" example_grasp/plan_mogen_mixed.py "$LIST" --closure profile --target grasp --seed 123 \
  --mode serial --evaluate -o ../runs/parallel/replay-serial
"$P" example_grasp/plan_mogen_mixed.py "$LIST" --closure profile --target grasp --seed 123 \
  --mode parallel --gpu-workers 1 --cpu-workers 3 --eval-workers 3 \
  --evaluate -o ../runs/parallel/replay-parallel
```

- `--gpu-workers` 默认为 1。指定整个任务的常驻 cuRobo 进程总数，按 `CUDA_VISIBLE_DEVICES` 顺序循环分配。4 卡用 4 个进程时每卡一个，用 8 个进程时每卡两个，共享显存。可在日志中按 `gpu_device` 核对分配。将配置中的 cuRobo 权重设为 0 后，不启动 GPU 进程。
- `--cpu-workers` 默认为 3，这组进程负责所有方法的场景准备、路径质量检查，以及 Mink 和 OMPL 规划。即使只用 cuRobo，也需要 CPU worker。`--eval-workers` 默认为 3，单独运行 MuJoCo 抬升评测。已启用的阶段至少需要 1 个进程。`--no-evaluate` 跳过评测池，成功仅表示通过规划和质量筛选。
- `--mode serial` 在一个进程中依次处理规划和评测，忽略 worker 数量。并行模式中，每个输入只同时提交一个阶段，评测中的候选不会阻塞其他输入的规划。每个输入由同一个 CPU 进程保存初始场景，切换方法重试时直接复用。CPU 和 GPU 之间传场景数据、候选轨迹和尝试记录。MuJoCo 模型与 CUDA 上下文留在各自的进程内。
- `results.jsonl` 按清单原顺序写出。每次尝试的 `seconds` 含排队和写盘时间。`plan_start`、`eval_start` 为相对主函数启动的秒数。`plan_seconds` 包含准备场景、规划、筛选和候选写盘。`eval_seconds` 为评测耗时。并行模式的 `planner_pid`、`gpu_pid` 和 `eval_pid` 分别对应持有场景的 CPU 进程、cuRobo 进程和评测进程。cuRobo 的 `plan_seconds` 包括组批和等待进程的时间。`batch_seconds` 记录一次 GPU worker 调用的完整耗时，统计时按 `batch_id` 去重。
- `timing.json` 的 `wall_seconds` 从主函数入口计至进程池关闭、汇总落盘，包含子进程初始化，不含主进程启动时导入模块的时间。`accepted_per_hour` 用实际通过数乘 3600 除以整批秒数。比较完整命令时可在进程外计时。并行任务在时间上有重叠，不能把每条记录的秒数相加用作整批时长。

在金山 4 张 RTX 5090、29 核 CPU 的容器上，以下命令采用调参批次选出的配置。进程数按整台机器填写。保留调度器的 GPU 可见性设置，确认当前进程能看到分配的 4 张卡。保留 `PYTHONPATH` 中的 `example_grasp` 目录，便于 Linux 的 forkserver 预加载 CPU 依赖。cuRobo 使用各自独立启动的 Python 进程。

```bash
"$P" example_grasp/plan_mogen_mixed.py ../runs/four-gpu/inputs.txt \
  --mode parallel --closure profile --target grasp --seed 123 --evaluate \
  --gpu-workers 8 --cpu-workers 12 --eval-workers 8 \
  -o ../runs/four-gpu/replay
```

### 原生多场景批量规划

在上述并行命令中添加以下选项。默认 `--batch-size 1` 仍用单条 cuRobo 接口，保留并行模式的 CPU 优化。

```bash
--batch-size 8 --batch-wait 2 --table-cache ../runs/private-g3-tables
```

- 每个 cuRobo 进程单次最多处理 `--batch-size` 个独立场景。从收到首条记录起最多等待 `--batch-wait` 秒。剩余槽位用最后一条有效记录填满，保持 CUDA Graph 形状固定。输出只包含真实记录。`batch_fill` 统计提交到 GPU worker 的真实记录数，包含可能被初始净空检查淘汰的记录。
- 逐条进行姿态采样、可达性和初始净空检查。通过后，使用 cuRobo 的 `IKSolver.solve_batch_env` 和 `MotionGen.js_trajopt_solver.solve_batch_env`。保持从抓取位置反向规划到初始关节位置，再翻转、重定时、闭指和评测的流程。每个槽位单独加载物体、桌面与固定关节变换，沿用原来的抓取附近两帧碰撞掩码。需要启用预抓手型碰撞覆盖或关闭掩码时用 `--batch-size 1`。
- 批量模式第一次运行需要 PyTorch、CUDA 编译器和 Ninja。扩展 `g3_env_kinematics` 在 PyTorch 扩展缓存中单独编译。可通过 `TORCH_EXTENSIONS_DIR` 选择目录。设置 `BODEX_VERIFY_BATCH=1` 会对比每批和逐条的末端位置与全身碰撞球，用于调试。
- 并行模式只读桌面碰撞几何，跳过桌面渲染材质。规划用原本合并后的网格，评测保留全部凸块。默认缓存位于输出目录下的 `.table-cache`。`--table-cache` 可指定跨运行复用的私有目录。缓存由 pickle 序列化，只使用自己创建且可信的目录。更换几何处理依赖后请使用新缓存目录。

[mixed_planning.yaml](mixed_planning.yaml) 可复制修改，运行时通过 `--config` 传入。

- `weights` 按相对权重抽样。默认 cuRobo、Mink、OMPL 各占 1/3。设为 0 会从首轮和重试中同时排除该方法。至少启用一种。若 cuRobo 权重大于零但没有可用 GPU，程序会报错退出。纯 CPU 运行时设置 `curobo: 0`。
- `ompl_planner` 选择 OMPL 内部的规划器。默认 `ompl_rrt_connect`，可切换到 `ompl_prm`。两者均使用 Mink 解目标关节角。
- 默认规划到 `pregrasp`，也可指定 `--target grasp`。混合模式让 cuRobo 保留逆向规划的末端点，保证 pregrasp 也到达所选目标。grasp 模式下 CPU 与 cuRobo 共用 BODex 手指闭合函数，保留所有手指的统一闭合进度。
- `max_lengths` 分别限制规划接近段的手腕累计位移、手掌累计位移、手掌累计旋转和 7 维手臂累计关节路径。计算方法见下文。任意一项严格超过上限就拒绝。默认依次为 400 mm、450 mm、180° 和 3.2 rad，取自已有对照批次的高分位附近，供调试使用。单项写 `null` 可关闭该项。另按 `detour` 对原始及重定时后的手腕路径做绕路检查，长度比和最大偏离量须同时超过阈值才拒绝。
- 首次失败后最多再试一次，含 IK、规划、几何复检、路径质量和抬升失败。成功立即结束。默认在原场景内排除首次方法，按剩余正权重重新抽选。仅启用一种方法时，重试改用新姿态种子。若场景准备失败，重试也会换姿态种子。每次最多调用一次 OMPL 求解或一次 cuRobo MotionGen 尝试。准备阶段最多检查 `--draws` 组摆放，IK 可用多种子。意外运行错误会中断批次，避免把环境问题计入规划失败。
- 默认进行 Dexonomy 抬升评测。`--no-evaluate` 只验证规划和路径长度。顶层 `traj_data` 保存最终接受的计划，`succ_traj` 只保存通过仿真的状态。`attempts/1` 和 `attempts/2` 分别保留通过路径筛选、送入评测的候选。`results.jsonl` 按输入记录调度、超限项和失败原因。`summary.json` 分开统计两轮，重试只包含首轮失败的子集。
- 方法选择由输入绝对路径和 `--seed` 确定。OMPL 进程随机数、cuRobo 求解和限时搜索也受输入顺序与设备影响。复跑请使用同一清单和新的输出目录。

```bash
"$P" -m unittest discover -s tests -p motion_policy_test.py -v
BODEX_MIXED_RESULTS=../runs/mixed/my-pregrasp "$P" tests/mixed_results_test.py
```

## 混合入口的 29 关节联合规划

用 `--target grasp --closure joint` 选择方案 C。保留原有的概率、换算法重试、各空间路径阈值和仿真评测。未指定 `--closure` 时沿用 `profile`，两个模式都不做逐指修正。以下命令沿用上面的环境配置，需在可见 GPU 的节点运行。

```bash
"$P" example_grasp/plan_mogen_mixed.py ../runs/fresh.txt \
  --target grasp --closure joint --table-clearance-mm 1 --seed 123 \
  --config example_grasp/mixed_planning.yaml -o ../runs/mixed/joint-grasp
```

三种方法都把完整的 pregrasp 作为中间目标。参数 `--table-clearance-mm` 指定从起点到抓取终点的桌面最小间隙，单位为 mm，默认值为 1。设成 0 仍然禁止穿桌。此参数只用于 `--target grasp --closure joint`。唯一允许手部接触的外物是抓取目标，接触区为手掌距目标位置不超过 12 mm 且延伸至最后一帧的区间。相机、手腕和手臂没有这项豁免。原始抓取目标和物理仿真模型保持不变。

- OMPL 在 29 维空间中搜索，终点、搜索、原生简化和平滑都使用带桌面间隙的 MuJoCo 状态检查。
- Mink 同时使用手掌 FrameTask、手指 PostureTask 和 CollisionAvoidanceLimit。每一步 QP 求解都保留桌面约束。固定物体自由度，并对每个迭代状态使用完整接触检测，避免 MuJoCo 3.3.3 的单对网格距离在重叠时出现符号错误。
- cuRobo 用两次逆向关节空间优化，禁用 TrajOpt 粒子优化。桌面和目标物体分开查询，只有桌面查询膨胀碰撞球。优化代价与可行性约束都保留桌面。抓取段在靠近抓取终点时仅对物体查询关闭右手碰撞球。

三者共用 [check_joint_path](g3_joint.py) 对 150 Hz 插值后的关节指令进行复核。关节限位、自碰撞和路径长度阈值保持原设置。各规划器使用离散检查，不能保证任意两个采样点之间的连续间隙。抬升、握紧和接触力造成的跟踪偏差需另外在物理仿真中评测。

`results.jsonl` 中的 `*_table` 和 `*_table_clearance` 分别表示检测到桌面接触、仍有正距离但不足指定间隙。按原有策略处理重试。通过规划的 NPY 保存 `pregrasp_index`、`finger_close_profile` 和 `table_clearance_mm`。CPU 单方法入口和以下的 7 维搜索说明仍对应原有模式。

## CPU 对照评测的目标和算法

- `--target grasp` 是 CPU 对照入口的默认模式。先规划到 pregrasp 的手掌位姿，再由 Mink 跟踪至 grasp，两个阶段在预抓取位置交接时速度降为零。手指按下文的 BODex 时序单独闭合。
- `--target pregrasp` 只规划无接触接近段。Dexonomy 评测时用自己的末端控制器从 pregrasp 过渡到 grasp，再执行 squeeze、抬升和保持。该阶段的物理接触由仿真处理。比较两种模式时应分别统计，避免把闭合控制差异算成搜索算法的效果。
- `--planners mink ompl_rrt_connect ompl_prm` 默认运行全部三种方法。可以只传其中一种。每种方法使用相同的场景、起点、终点和碰撞复检。
- `mink` 直接使用 Mink 从原始起点跟踪手掌目标的关节序列。`FrameTask` 指定目标位姿，`ConfigurationLimit` 和 `VelocityLimit` 限制关节，`solve_ik` 通过 DAQP 解二次规划。Mink 只做局部跟踪，随后用 MuJoCo 检查碰撞。若只有从其他初始值重启 IK 才能解出端点，会标记 `mink_restart_required`，不将重启产生的序列作为真实接近轨迹。
- `ompl_rrt_connect` 与 `ompl_prm` 都以 Mink 的解为终点，分别调用 `ompl.geometric.RRTConnect` 和 `ompl.geometric.PRM`。前者从起点和终点双向扩展，后者通过随机采样和连接近邻建立路线图。此处为标准 PRM。只接收 `haveExactSolutionPath()` 通过的结果。对过长路线调用 OMPL 的 `partialShortcutPath`，再用 `smoothBSpline` 和 `PathGeometric.check` 做平滑与检查。
- `--seed 123` 按输入派生随机种子。每个样本在新进程中初始化 OMPL 的全局随机数发生器。规划器运行顺序、PRM 的并发搜索和 0.5 秒的单次求解时限可能影响复现结果。`--draws 3` 限制无参考场景的重新放置次数。`--attempts 5` 限制每个 OMPL 规划器对同一组端点的搜索次数。固定场景不会重抽。
- `--evaluate` 额外执行完整 Dexonomy 物理评测。默认只做几何规划，便于快速排查。规划和评测都依赖 Dexonomy 的 G3 模型与代码。

## 检查与输出

OMPL 在 7 维臂关节空间搜索。pregrasp 模式沿用按投影进度估计手型、按关节路径长度插值手指的做法。初始活动臂手与场景至少相距 25 mm。重定时后每帧插值 5 个控制点，检查关节限位、手指自碰、活动臂与躯干及对侧、相隔至少三个关节的臂段、手部与近端臂段，以及场景碰撞。相邻壳体和肩部装配处排除。最终输出为 30 Hz，限制手掌速度 0.125 m/s、角速度 45°/s、臂关节速度 2 rad/s。

### grasp 末段的碰撞处理

1. 默认使用 `mogen_init` 的张开手型检查场景，含两个 IK 端点和 OMPL 搜索。cuRobo 逆向规划，跳过起始抓取姿态的场景检查，屏蔽前两个优化节点。CPU 正向规划，按相同的向上取整方式把末尾 2/32 映射到稠密采样点，仅在这个窗口免除手部与环境的检查。CPU 始终检查腕部相机、手臂与环境的碰撞。
2. [g3_fingers.py](g3_fingers.py) 默认在靠近终点的 4 到 8 个节点内按 smoothstep 闭合。CPU 将节点范围映射到重定时帧，cuRobo 使用自身优化节点的进度。闭合窗口前保持初始手型，窗口内的 22 个关节共享进度 `3s² − 2s³`，各自从初始角度过渡到抓取角度。可用 `BODEX_FINGER_CLOSE_KNOTS` 调整窗口，`BODEX_CLOSE_PREGRASP_COLLISION` 只影响碰撞检查中的代理手型。已移除逐指时序修正，旧环境变量 `BODEX_COLLISION_FINGER_CLOSE` 不再生效。
3. 复查最终手型的限位、自碰、手臂及腕部相机与场景的碰撞。手部闭合时的桌面接触单独记录，交由 Dexonomy 物理评测。CPU 的 `max_hand_table_mm` 和 `hand_table_link` 记录**规划指令**的最大手部桌面穿透深度和对应连杆。仿真实际状态须从 `traj_state_qpos` 单独计算。抬升通过仍可能存在桌面接触，不能据此判断真机可直接执行。
4. CPU 仍使用 MuJoCo 碰撞几何，cuRobo 使用球体近似，两种后端的碰撞结果可能不同。设置 `BODEX_IGNORE_NEAR_GRASP_COLLISION=0` 可用旧的严格 CPU 模式复查，此时按实际手型检查桌面，距目标 12 mm 内允许手部接触目标物体，模型穿透上限为 5 mm。关闭手指后处理（`BODEX_FINGER_CLOSE_FRAC=0`）也会回到此模式。`options.json` 的 `open_hand_grasp` 标记 CPU 是否采用张手规划。

### 输出文件

- `traj_data/<算法>/...` 保存计划。主字段 `robot_pose` 为 [T, 29]，顺序为臂 7 维再加手指 22 维。原始抓取中的前 7 维为手掌位置与 wxyz 四元数。两者含义不同。
- `succ_traj/<算法>/...` 仅在物理评测通过后生成，含实测状态和控制序列。抬升按 Dexonomy 的 `op/eval.yaml` 判断，不应用额外的接近方向配额。
- `inputs.txt`、`options.json`、`results.jsonl`、`summary.json` 分别记录输入、参数、逐例结果和汇总。`options.json` 记录实际库版本。`setup_s` 包含准备工作和共享的 Mink 求解。`seconds` 只包括各自额外的规划、重定时和复查，不包括共享 IK 和抬升仿真，不能直接作为整套系统耗时。
- `lifted_pairs` 只统计相同规划目标且两条都抬升成功的样本。沿各自手腕路径的累计弧长等分取 101 点，计算对应点平均距离，再对样本取中位数。该值以毫米计，不受单纯播放速度变化影响。

```bash
"$P" -m unittest discover -s tests -p cpu_paths_test.py -v
BODEX_CPU_RESULTS=../runs/preview "$P" tests/cpu_results_test.py
```

## 对比轨迹

在上面的环境中，可以一次读取多批可信的规划输出。命令只做可视化和统计，不调用规划器或重跑物理仿真。

```bash
R=../runs/mink-ompl
MPLBACKEND=Agg "$P" example_grasp/plot_cpu_paths.py \
  "$R/paired-grasp" "$R/fresh-pregrasp" "$R/fresh-grasp" "$R/paired-pregrasp" \
  -o "$R/visualizations"
```

每页对应一个批次中至少两种方法有规划轨迹的样本。脚本检查场景变换、起始关节角和手掌目标，仅在参考轨迹目标相同且已复评时纳入 cuRobo。保留抬升未通过的轨迹。这个子集适合看路径差异，批次成功率请看各批次的 `summary.json`。

- `paths.pdf` 和第一页预览 `preview.png` 给出世界坐标下右手腕的 XY 与 XZ 投影。同一页四图等比例。上排取 `robot_pose`，下排取 MuJoCo 的 `traj_state_qpos`，包括接近后的闭合及抬升尝试。未记录仿真状态时下排无曲线。
- `lengths.csv` 按页码、方法、规划或仿真分行，记录全帧累加的手腕位移长度（right_arm_link7）、手掌位移长度（right_hand_C_MC）、手掌相邻姿态相对旋转角之和，以及 7 维臂关节相邻帧差向量的欧氏范数之和。手指不计入臂关节长度。位置以 mm 计，转角以度计，臂关节长度以 rad 计。各列独立统计，未加权合成。

逐方法对比入口 `plan_mogen_cpu.py` 固定使用手腕弧长与首尾直线距离之比大于 1.5 **且** 最大偏离超过 120 mm 的绕路检查。OMPL 关节路径超过首尾关节距离的 1.6 倍时尝试简化。此入口的多空间指标仅供分析。Mink 直接路径检查一次，每个 OMPL 方法默认最多尝试 5 次，评测失败后不自动重试整条流程。
