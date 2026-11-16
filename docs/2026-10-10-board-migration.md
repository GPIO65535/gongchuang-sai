# 2026-10-08 PCB firmware migration

User-authorized scope: migrate GC.ioc and matching initialization/BSP code to the reviewed 2026-10-08 schematic, then check the result. Preserve 480MHz CPU / 240MHz timer clocks, 10kHz motor PWM, 50Hz servo PWM, IMU UART5 and FreeRTOS.

1. Back up IOC, Core, BSP and Keil project before edits.
2. Test the actual Motor.c on the host against the new ordinary M2 PWM channel and safe startup, signed commands, clipping and invalid inputs. Confirm failure before fixing M2.
3. Migrate TIM1 to PE9/PE11 encoder, TIM2 to PA0/PB3 encoder, TIM4 to PD14 PWM CH3, M2 direction to PD15; SPI4 on PE12/13/14 and PA4 CS; UART4 on PD1/PD0; configure TIM17 on PB9 at 50Hz without automatically starting a servo.
4. Remove old LED/unused peripheral pin assignments. Keep unused core-board Flash/SD/LED pins unconfigured. Preserve user code and existing TIM6 timebase.
5. Cross-check IOC, GPIO alternate functions, peripheral clocks, init/deinit, handle declarations, main init calls and Motor.c. Validate IOC with the local CubeMX database/tool if possible; rebuild with Keil and rerun motor host checks.
6. Update pin documentation and progress with actual verification results. No flashing or claim of hardware validation.

Backup: C:/Users/weichengbing/Desktop/工创赛/backups/GC_before_ioc_2026-10-10.
