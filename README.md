# 全国工创赛智能救援小车（STM32H7 + 树莓派 5 + Hailo-8L）

本仓库包含全国大学生工程实践与创新能力大赛智能救援小车的**全套嵌入式固件与树莓派端视觉/控制代码**，整理为可直接交由下一位工程师或 AI 代理快速接手迭代的结构。

---

## 1. 系统总览与目录结构

```text
.
├── BSP/                      # STM32H7 板级驱动与 Stage-1/Stage-2 底层运动控制（固件基线 v=ref8b）
│   ├── Stage1Vision.h/.c     # 115200 8N1 串口二进制协议收发（0xAA 0x55 + CRC8-SMBUS）
│   ├── Stage1Nav.h/.c        # Stage-1 自主离区与 Stage-2 接管状态机（STAGE2_PILOT）
│   ├── Stage1Motion.h/.c     # 160ms 起步斜坡、偏航闭环、原地转向脉冲控制
│   ├── Stage1Log.h/.c        # [S1] 串口遥测日志输出（yaw10/tgt10/dps10/r10/p10 等）
│   ├── IMU.h/.c              # IMU 姿态采集与诊断
│   ├── Motor.h/.c            # 四驱电机 PWM 控制（上限 ±16800）
│   └── Servo.h/.c            # U7（摄像头俯仰）与 U8（灰框舵机）PWM 输出
├── Core/                     # STM32CubeMX 生成工程与 FreeRTOS 入口
├── MDK-ARM/GC.uvprojx        # Keil MDK 工程文件
├── pi_stage2/                # 重构后的树莓派 5 + Hailo-8L 视觉与 Stage-2 控制包（无历史橙框残留）
│   ├── camera_hailo.py       # 独立 V4L2 双缓冲采集线程（BUFFERSIZE=2）+ Hailo-8L INT8 推理封装
│   ├── vision_pipeline.py    # 高位 105° 紫边融合/中隔板约束/出发区拦截/OpenCV大堆 + 低位 160° 纯YOLO灰框
│   ├── uart_mcu.py           # STM32 双向协议打包、[S1] 无损解析（含 roll/pitch/dps）与日志落盘
│   ├── stage2_controller.py  # 直接拥有完整 5 态 FSM（SCAN/RAM/APPROACH/GRAB/DELIVER/RECOVER）
│   ├── web_server.py         # 实时标注 MJPEG 流、Web 调试台、急停/阵营/舵机标定与日志 API
│   └── main.py               # 主协调入口、180s 赛程定时、推坡/撞堆硬刹车定时器与 --manual-only
├── tests/                    # 主机侧单元测试
│   ├── stage2_host/          # pi_stage2 全链路 pytest 回归测试（14 项）
│   ├── stage1_host/          # STM32 Stage-1 导航主机测试
│   ├── vision_host/          # STM32 串口视觉协议主机测试
│   ├── imu_host/             # IMU 解析主机测试
│   ├── motor_host/           # 电机驱动主机测试
│   └── chassis_host/         # 底盘测试
└── docs/                     # 硬件迁移、双舵机与底盘实测记录
```

---

## 2. 硬件与比赛规则基线（不可破坏）

### 2.1 模型与类别（树莓派本地）
- **模型路径**：`~/gc_v3_20261222_hailo8l.hef` + `~/classes.txt`（Hailo-8L INT8，640×640 字母框输入）
- **类别定义**：
  | CID | 类别名 | 颜色/形态 | 比赛放置规则 |
  |---:|---|---|---|
  | `0` | `ordinary_supply` | 绿色正方体 | 己方**左舱（物资放置区）**；**硬规：必须先视觉确认送入 ≥1 个绿块后才允许抓黑/橙** |
  | `1` | `core_supply` | 黑色四面体 | 己方**左舱（物资放置区）**，可与绿块同舱运送，禁与橙混装 |
  | `2` | `casualty` | 橙色 2:1 长方体 | 己方**右舱（伤员放置区）**，**必须单块独立运送** |
  | `3` | `hazard` | 浅蓝色危险物 | **严禁抓入或推入任何安全区**；低位框内见蓝立刻保持 `63°` 开框退避 |
  | `4` | `red_safe_zone` | 红安全区（紫边 20mm 斜坡 + 黑中隔板） | 红方己方区（图北侧） |
  | `5` | `blue_safe_zone` | 蓝安全区（紫边 20mm 斜坡 + 黑中隔板） | 蓝方己方区（图南侧） |

### 2.2 场地对称性与左右舱方向
- 3000×3000mm 赛场红蓝严格 180° 中心旋转对称：
  - **红方**面朝北进入红区时：画面**左舱 = 物资放置区（绿+黑）**，**右舱 = 伤员放置区（橙）**；
  - **蓝方**面朝南进入蓝区时：画面**左舱（图东侧）= 物资放置区（绿+黑）**，**右舱（图西侧）= 伤员放置区（橙）**。
- 出发区初始朝向（`compute_home_zone_yaw`）：
  - **1/2 号出发区**上电面朝南：红区 `180°`、蓝区 `0°`；
  - **3/4 号出发区**上电面朝北：红区 `0°`、蓝区 `180°`。

### 2.3 摄像头与灰框舵机几何
- **摄像头**：`/dev/video0`，`1280×720 MJPG @ 60fps` + `ROTATE_180`，启动前通过 `v4l2-ctl` 设 `exposure_dynamic_framerate=0, power_line_frequency=1`。
  - **严禁将 `CAP_PROP_BUFFERSIZE` 改为 1**（必须为 `2`，设为 1 会导致 V4L2 单缓冲 DMA 饿死，帧率从 60fps 腰斩至 29fps）。
- **U7 摄像头俯仰**：`105°` 高位巡航、`160°` 低位俯拍框内。
- **U8 灰框五档（已彻底删除旧橙框逻辑）**：
  - `63°`：全开（兜块 / 卸货 / 退避防倒拖物块）
  - `75°`：越坡预抬（逼近紫边与 `RAMP_PUSH` 推坡）
  - `84°`：巡航不挡高位视野（`SCAN` / `APPROACH`）
  - `92°`：合框锁货 / 撞堆
  - `108°`：卡死脱困短暂下压撑地（`PLOW_PROP_DEG`，仅在长时间卡死不动时触发）

### 2.4 STM32H7 串口协议与底盘特性（兼容固件 `v=ref8b`）
- **链路**：115200 8N1 全双工，12 字节定长帧：`[0xAA, 0x55, payload(9B), CRC8-SMBUS(poly=0x07, init=0x00)]`。
  - `type=0x01`（Stage-1 视觉帧）：`<BBBHHh` -> `(type, seq, flags, width_px, ybot_px, cx_err_px)`
  - `type=0x02`（Stage-2 控制帧）：`<BBBhhBB` -> `(type, seq, mode, speed_pwm, target_yaw10, plow_deg, cam_deg)`
    - `mode`：`0=STOP`, `1=DRIVE_YAW`, `2=TURN_YAW`, `3=SERVO_ONLY`
    - `speed_pwm`：`[-16800, 16800]`；`target_yaw10`：单位 `0.1°`（`+yaw` 为逆时针左转 CCW）；舵机 `255 = SERVO_KEEP`
  - **固件特性**：`ARRIVED_STOP` 状态下仅 `SERVO_ONLY` 更新舵机角度（`uart_mcu.py` 已自动提升）。
- **底盘物理基线**：
  - 起步加速斜坡 **160ms**（静止起步推坡必须补足斜坡耗时）；
  - 直行略微右偏，需 **`+2.5°` 左偏补偿**（`LEFT_BIAS_DEG = 2.5`）；
  - 原地转向死区约 **5~7°**，因此所有转向到位容差固定为 **`8.0°`**（不可小于 `7~8°`）。

---

## 3. `pi_stage2/` 核心架构与实车调优说明

### 3.1 视觉流水线（`vision_pipeline.py`）
- **高位 105°**：
  - 灰框版紫边几何融合（紫边色相收紧到 `H∈[118,152]`，纯红 `H≤7 | H≥173`）+ `is_valid_safe_zone()` 真红/真蓝内芯与白底/品红拦截（彻底解决角落白底品红出发区被误判成红区）。
  - 中隔板 `div_xy` 严格约束在安全区水平 **`[0.35, 0.65]`** 内，防止漂移到左右紫边；入区确认 `item_in_target_bay()` 在 `div_xy` 偶发丢失且安全区未截断时自动回退几何中心 `(x1+x2)/2`。
  - **大堆检测 `detect_pile_blobs_cv()`**：采用纯 OpenCV 透视归一化区域面积/宽度判断（绿+橙+蓝+紧贴的黑四面体），同时要求区域内至少重叠 1 个 YOLO 非蓝物块作为锚点并封顶尺寸（`bw<900, area<180000`），避免把场外实验室地板误判为大堆。
- **低位 160°**：
  - **以 v3 YOLO 为主，彻底关闭 `low_cv` 黑色/橙色合成检测**（杜绝绿块阴影误报黑块）。
  - 仅保留灰框开合多边形（`GRAY_OPEN` / `GRAY_CLOSED`），并对 `cid=3` 蓝块采用更宽的安全包络与更低置信度门限（`0.25`）。

### 3.2 五态主控制器（`stage2_controller.py`）
直接拥有完整状态机（零外部 `DeliverStepController` 套壳）：
- **`SCAN`**：只要 OpenCV 看到大堆就优先继续撞散不抓单块；无大堆时优先挑选孤立单块一个一个运输（避开蓝块 `85px` 走廊与 `175px` 近邻）。
- **`RAM`**：开局正中撞散 `13200 PWM × 0.72s`，中场续撞 `11500 PWM × 0.48s`；仅在视觉确认己方区远在背景（`y2<270`，运行中滞回 `<315`）且大堆贴脸时允许短促轻撞（`10800 × 0.38s`）；仅顶透完成才累加 `ram_count`（上限 `20`），若被安全区拦停则主动偏转 `+45°` 换侧面角度。
- **`APPROACH`**：巡航框角 `84°`，`+2.5°` 左偏补偿 + `0.08°/px` 视觉纠偏；大偏角原地转向（容差 `8°`）。
- **`GRAB(SETTLE / PUSH / CHECK)`**：低头 `160°` 等 `0.25s` 稳像后 `63°` 开框慢推；单块合法进框即合框 `92°` 验证 2 帧；框内见蓝立刻保持 `63°` 进 `RECOVER`。
- **`DELIVER(TURN_HOME / APPROACH_ZONE / RAMP_PUSH / UNLOAD / RETREAT / UTURN)`**：
  - 边缘见到己方安全区立即刷新 `home_zone_yaw`（限幅 `±28°` 防角落拉偏）；
  - 物资（绿/黑）带速推坡 `8800 × 0.39s` / 起步 `0.52s`；伤员（橙）柔和推坡 `7800 × 0.36s` / 起步 `0.48s`；`reached_rim` 提前停推严格锁死 `≥0.34s` 下限；
  - 卸货开框 `63°` 静停 `0.28s`，以 `-11200 PWM` 倒车防紫边卡轮并同步做真实入区确认。
- **`RECOVER`**：任何重试耗尽、空合、非法混装、框内见蓝均走 `RECOVER` 开框退避，**180s 内绝不永久 `STOPPED`**；仅当原地转向真正长时间卡死（`≥2.2s` 转动 `<3°`）或撤退后仍骑在 `y2≥690` 紫边上时触发 `PROP_PUSH (U8=108°) -> PROP_BACK (-12500) -> BACK (63°)` 撑地脱困（冷却 `8.0s`）。

---

## 4. 关键踩坑备忘录（给接手 AI 的重要提示）

1. **不要使用绝对 IMU `roll/pitch` 判断卡车**：实测底盘平地静态/动态读数在 `roll∈[-11.8°, 0°]、pitch∈[-15.6°, 1.4°]`，绝对倾角阈值会导致平地高频误撑地。
2. **不要在开局要求外圈先看见绿块才允许撞堆**：开局中心堆绿块被包在最里层，镜头只能看见外圈橙/蓝块，必须允许含非蓝块的 3+ 堆直接开撞。
3. **不要删除 OpenCV 大堆的 YOLO 锚点校验**：白场地外围是深色/蓝灰色实验室地板，没有 YOLO 物块锚点时会把整个房间地板连成 `1280px` 假大堆导致车往场外空冲。
4. **不要放宽 `home_zone_yaw` 偏角限幅超过 `±30°` 或删除 `is_valid_safe_zone()`**：场地四角出发区位于 `±38°~50°`，放宽后容易把出发区当红安全区推坡卸货。
5. **不要在未完成 `ram_charge_done` 时累加 `ram_count`**，否则红区边缘抖动会瞬间耗尽撞散次数。

---

## 5. 测试、部署与现场调试命令

### 本机运行单元测试
```powershell
python -m pytest tests/stage2_host/test_stage2_refactor.py -v
```

### 上传到树莓派 5（默认 `wcb@172.20.10.12`，需交互输 SSH 密码）
```powershell
# 完整上传整个重构包到 /home/wcb/pi_stage2/
scp -r D:\STM32CUBE\GC\pi_stage2 wcb@172.20.10.12:/home/wcb/
```

### 树莓派端启动
```bash
cd /home/wcb

# 1. 手动调试/舵机标定/抓拍原图模式（Web 控制台 http://172.20.10.12:8765）
python3 -m pi_stage2.main --alliance red --manual-only

# 2. 比赛正式自动模式（红方 / 蓝方）
python3 -m pi_stage2.main --alliance red
python3 -m pi_stage2.main --alliance blue
```

### Windows 本机直连状态与日志拉取（绕过本机代理）
```powershell
curl.exe -sS --max-time 6 --noproxy "*" http://172.20.10.12:8765/api/status
curl.exe -sS --max-time 6 --noproxy "*" "http://172.20.10.12:8765/api/logs?limit=15"
curl.exe -sS --max-time 6 --noproxy "*" "http://172.20.10.12:8765/api/logs?file=<日志文件名>&n=500"
```
