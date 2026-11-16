# Board migration verification

Updated GC.ioc, TIM1/TIM2/TIM4/TIM17, SPI4, UART4, GPIO, handles/prototypes/main calls, UART5 interrupt ownership and BSP Motor2 mapping for the 2026-10-08 core-board carrier. CPU/timer clock and existing FreeRTOS task behavior retained.

## Evidence

- Actual Motor.c host regression: before migration 234 checks, 17 failures associated with old M2 startup/mapping; after migration 234 checks, 0 failures.
- Host build: `D:/mingw64/bin/gcc.exe -std=c11 -Wall -Wextra -Werror -I tests/motor_host -I BSP BSP/Motor.c tests/motor_host/test_motor.c -o tests/motor_host/test_motor.exe` then run the executable.
- `python tests/check_board_config.py`: 150 checks, 0 failures; uses the local ST MCU database and IOC/C cross-checks.
- Keil full rebuild: board-migration-build.log, 0 errors, 2 existing missing-newline warnings in Servo.c/Servo.h. Those newlines were repaired. Final affected-file rebuild/relink: MDK-ARM/board-migration-final-build.log, 0 errors, 0 warnings; Code=26048, RO-data=792, RW-data=152, ZI-data=19344, HEX generated.
- CubeMX6.15.0: tests/cubemx-check-final.log confirms IOC load, get pinout and Clock Configuration Error=false / Pinout & Configuration Error=false. Attempted parameter inspection commands returned usage errors (KO); they are not counted as checks. No CubeMX code-generation verification was performed.
- Diff against backup: tests/board-migration.diff. No flashing or hardware tests.

## Details and limits

- M2 is TIM4_CH3/PD14, direction PD15. Zero CCR0/DIR0, reverse DIR1 and inverted effective duty required by DRV8870; no old TIM1_CH2N inversion.
- Encoder3 is TIM1 PE9/PE11; motor startup does not touch TIM1. Encoders initialized; no new encoder sampling/closed-loop task.
- SPI4 D2PCLK1=120MHz, divider4=30MHz, PE12/13/14 AF5, PA4 CS high at boot. Adjust speed for the actual device.
- UART4 PD1 TX/PD0 RX. UART5 PB13 TX/PB12 RX unchanged; IRQ represented in IOC, generated ISR area and MSP priority5, compatible with FreeRTOS max-syscall threshold5. Removed redundant BSP priority6 override.
- Old PD14 LED removed; core Flash/SD/LED pins unconfigured.
- Both servo peripherals initialized; neither automatically started by main. Existing Servo API remains servo1 only; newline repairs do not change behavior.
- Before connecting motors, measure startup/reset/zero/positive/negative IN1/IN2 and actual PWM frequency. Verify encoder direction and UART receipt. Host mocks do not prove physical pin timing, safe direction transitions or power integrity.

Backup: C:/Users/weichengbing/Desktop/工创赛/backups/GC_before_ioc_2026-10-10 (IOC, Core, BSP, Keil project and .mxproject). Local Git repository initialized without committing or staging existing files.
