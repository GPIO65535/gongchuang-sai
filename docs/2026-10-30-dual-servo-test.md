# 双舵机测试（2026-10-30）

工程：D:/STM32CUBE/GC。
依据 SCH_Schematic1_2026-10-08.pdf 第 2 页舵机1、舵机2电路确认接线。

| 通道 | 接口 | 信号 | PWM | 接口脚位 |
|---|---|---|---|---|
| 舵机1 | U7 | PB8 | TIM16_CH1 | 1 信号、2 +5V、3 GND |
| 舵机2 | U8 | PB9 | TIM17_CH1 | 1 信号、2 +5V、3 GND |

两路 PWM 均为 50Hz，计数分辨率 1us，沿用 0..180 度对应 500..2500us 的映射。
第3页将 PB9 标为预留，但第2页明确接到了第二路舵机 TIM17CH1，应按具体电路接线。

## 接口

- Servo_Start() / Servo_Control(angle)：舵机1，保留原调用方式。
- Servo2_Start() / Servo2_Control(angle)：舵机2。
- 角度限制在 0..180 度；NaN 和负角度按0度处理。
- PWM启动失败调用 Error_Handler()。

## 主循环

初始化 TIM16、TIM17，先设两路90度，再启动两路PWM。
舵机1执行45、90、135、90度，舵机2保持90度；随后舵机2执行相同序列，舵机1保持90度。
各位置停留 SERVO_TEST_HOLD_MS（当前1000ms），循环运行。
两路可独立控制，未启动电机、串口测试和FreeRTOS调度器。

## 验证

板级配置检查和双路驱动主机测试覆盖映射、角度限幅、无效输入、通道互不干扰和PWM启动失败。
Keil编译日志：MDK-ARM/servo2-test-build.log。未烧录、未实测舵机动作。
备份：D:/STM32CUBE/backups/GC_before_servo2_2026-10-30_191056。
