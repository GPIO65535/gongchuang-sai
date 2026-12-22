"""Check schematic pin contract, IOC and generated C against local ST database."""
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[1]
checks = 0
failures = []
def check(ok, message):
    global checks
    checks += 1
    if not ok:
        failures.append(message)

def text(rel):
    return (root / rel).read_text(encoding='utf-8')

def function(src, name):
    m = re.search(r'void '+name+r'\([^)]*\)\s*\{', src)
    if not m:
        return ''
    i, depth = m.end(), 1
    while depth:
        depth += (src[i] == '{') - (src[i] == '}')
        i += 1
    return src[m.start():i]

lines = [x for x in text('GC.ioc').splitlines() if '=' in x]
ioc = dict(x.split('=', 1) for x in lines)
check(len(lines) == len(ioc), 'IOC duplicate keys')
expected = {'PA0':'TIM2_CH1', 'PB3 (JTDO/TRACESWO)':'TIM2_CH2', 'PA6':'TIM3_CH1', 'PA7':'TIM3_CH2',
            'PE9':'TIM1_CH1', 'PE11':'TIM1_CH2', 'PC6':'TIM8_CH1', 'PC7':'TIM8_CH2',
            'PA2':'TIM5_CH3', 'PD14':'TIM4_CH3', 'PE5':'TIM15_CH1', 'PB14':'TIM12_CH1',
            'PB8':'TIM16_CH1', 'PB9':'TIM17_CH1', 'PE12':'SPI4_SCK', 'PE13':'SPI4_MISO', 'PE14':'SPI4_MOSI',
            'PD1':'UART4_TX', 'PD0':'UART4_RX', 'PB13':'UART5_TX', 'PB12':'UART5_RX',
            'PA9':'USART1_TX', 'PA10':'USART1_RX', 'PB10':'I2C2_SCL', 'PB11':'I2C2_SDA'}
db = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('D:/32cube/db/mcu/STM32H743VITx.xml')
tree = ET.parse(db).getroot()
pins = {p.attrib['Name']:{s.attrib.get('Name') for s in p if s.tag.endswith('Signal')} for p in tree if p.tag.endswith('Pin')}
for pin, signal in expected.items():
    key = pin.replace(' ', '\\ ') + '.Signal'
    actual = ioc.get(key, '')
    if actual.startswith('S_'):
        actual = ioc.get('SH.'+actual+'.0', '').split(',')[0]
    check(actual == signal, f'{pin}: expected {signal}, IOC {actual}')
    check(signal in pins.get(pin, set()), f'{pin}/{signal}: not supported by ST MCU database')
for pin, label in [('PA3','MOTOR1_DIR'),('PD15','MOTOR2_DIR'),('PE6','MOTOR3_DIR'),('PB15','MOTOR4_DIR'),('PA4','SPI4_CS')]:
    check(ioc.get(pin+'.Signal') == 'GPIO_Output' and ioc.get(pin+'.GPIO_Label') == label, pin+' GPIO contract')
for pin in ['PA1','PB0','PB1','PB4\\ (NJTRST)','PB5','PB6','PB7','PC10','PC11']:
    check(pin+'.Signal' not in ioc, 'reserved core pin configured: '+pin)
for prefix, count in [('Mcu.Pin','Mcu.PinsNb'), ('Mcu.IP','Mcu.IPNb')]:
    values = [ioc.get(prefix+str(n)) for n in range(int(ioc[count]))]
    check(None not in values and len(values)==len(set(values)), prefix+' enumeration')
    if prefix == 'Mcu.Pin':
        signals = {k[:-7].replace('\\ ', ' ') for k in ioc if k.endswith('.Signal')}
        check(set(values) == signals, 'pin enumeration and signal assignments differ')

tim = text('Core/Src/tim.c')
for number in [1,2,3,8]:
    body = function(tim, f'MX_TIM{number}_Init')
    check(f'HAL_TIM_Encoder_Init(&htim{number}' in body and 'HAL_TIM_PWM_Init' not in body, f'TIM{number} encoder role')
    check(f'htim{number}.Init.Period = 65535;' in body and ioc.get(f'TIM{number}.Period') == '65535', f'TIM{number} ARR')
for number,ch in [(4,3),(5,3),(12,1),(15,1),(16,1),(17,1)]:
    body = function(tim, f'MX_TIM{number}_Init')
    check(f'HAL_TIM_PWM_Init(&htim{number}' in body and f'&sConfigOC, TIM_CHANNEL_{ch})' in body, f'TIM{number} PWM role/channel')
    psc = int(re.search(fr'htim{number}.Init.Prescaler = (\d+);',body)[1])
    arr = int(re.search(fr'htim{number}.Init.Period = (\d+);',body)[1])
    expected_hz = 50 if number in [16,17] else 10000
    check(240000000 / (psc+1)/(arr+1) == expected_hz, f'TIM{number} waveform frequency')
    check(int(ioc.get(f'TIM{number}.Prescaler','0')) == psc and int(ioc[f'TIM{number}.Period']) == arr, f'TIM{number} IOC/C timing')

def branch(src, name, instance):
    body = function(src,name)
    m = re.search(r'(?:else )?if\([^\n]*Instance=='+instance+r'\)\n  \{(.*?)\n  \}', body, re.S)
    return m[1] if m else ''

def gpio_routes(body):
    result = []
    pin = af = None
    for line in body.splitlines():
        if 'GPIO_InitStruct.Pin =' in line: pin = line.split('=',1)[1].strip(' ;')
        if 'GPIO_InitStruct.Alternate =' in line: af = line.split('=',1)[1].strip(' ;')
        m = re.search(r'HAL_GPIO_Init\((GPIO\w),',line)
        if m: result.extend((m[1], int(n), af) for n in re.findall(r'GPIO_PIN_(\d+)',pin))
    return set(result)

route_contracts = [
 ('Core/Src/tim.c','HAL_TIM_Encoder_MspInit','TIM1',{('GPIOE',9,'GPIO_AF1_TIM1'),('GPIOE',11,'GPIO_AF1_TIM1')}),
 ('Core/Src/tim.c','HAL_TIM_Encoder_MspInit','TIM2',{('GPIOA',0,'GPIO_AF1_TIM2'),('GPIOB',3,'GPIO_AF1_TIM2')}),
 ('Core/Src/tim.c','HAL_TIM_Encoder_MspInit','TIM3',{('GPIOA',6,'GPIO_AF2_TIM3'),('GPIOA',7,'GPIO_AF2_TIM3')}),
 ('Core/Src/tim.c','HAL_TIM_Encoder_MspInit','TIM8',{('GPIOC',6,'GPIO_AF3_TIM8'),('GPIOC',7,'GPIO_AF3_TIM8')}),
 ('Core/Src/tim.c','HAL_TIM_MspPostInit','TIM4',{('GPIOD',14,'GPIO_AF2_TIM4')}),
 ('Core/Src/tim.c','HAL_TIM_MspPostInit','TIM17',{('GPIOB',9,'GPIO_AF1_TIM17')}),
 ('Core/Src/spi.c','HAL_SPI_MspInit','SPI4',{('GPIOE',12,'GPIO_AF5_SPI4'),('GPIOE',13,'GPIO_AF5_SPI4'),('GPIOE',14,'GPIO_AF5_SPI4')}),
 ('Core/Src/usart.c','HAL_UART_MspInit','UART4',{('GPIOD',0,'GPIO_AF8_UART4'),('GPIOD',1,'GPIO_AF8_UART4')})]
for rel,name,instance,routes in route_contracts:
    check(gpio_routes(branch(text(rel),name,instance)) == routes, instance+' C GPIO routing')
for number in [1,2,3,8]:
    body = branch(tim,'HAL_TIM_Encoder_MspInit',f'TIM{number}')
    check(f'__HAL_RCC_TIM{number}_CLK_ENABLE();' in body, f'TIM{number} encoder clock')
    check('GPIO_PULLUP' in body and 'GPIO_NOPULL' not in body, f'TIM{number} encoder pull-up')
    deinit = branch(tim,'HAL_TIM_Encoder_MspDeInit',f'TIM{number}')
    check(f'__HAL_RCC_TIM{number}_CLK_DISABLE();' in deinit, f'TIM{number} encoder deinit clock')
    routes = gpio_routes(body)
    destroyed = set()
    for port, args in re.findall(r'HAL_GPIO_DeInit\((GPIO\w),\s*([^)]*)\)', deinit):
        destroyed.update((port,int(n)) for n in re.findall(r'GPIO_PIN_(\d+)',args))
    check(destroyed == {(p,n) for p,n,a in routes}, f'TIM{number} encoder deinit pins')
for number in [4,5,12,15,16,17]:
    check(f'__HAL_RCC_TIM{number}_CLK_ENABLE();' in branch(tim,'HAL_TIM_Base_MspInit',f'TIM{number}'), f'TIM{number} PWM clock')
    check(f'__HAL_RCC_TIM{number}_CLK_DISABLE();' in branch(tim,'HAL_TIM_Base_MspDeInit',f'TIM{number}'), f'TIM{number} PWM deinit clock')

def strip_c_comments(src):
    return re.sub(r'/\*.*?\*/|//[^\n]*', lambda m: '\n' * m.group(0).count('\n'), src, flags=re.S)

def c_function(src, name):
    clean = strip_c_comments(src)
    m = re.search(r'(?:^|\n)[ \t]*(?:static[ \t]+)?(?:void|int|bool|float|uint32_t|HAL_StatusTypeDef)[ \t]+' + re.escape(name) + r'\([^)]*\)\s*\{', clean)
    if not m:
        return ''
    i, depth = m.end(), 1
    while depth and i < len(clean):
        depth += (clean[i] == '{') - (clean[i] == '}')
        i += 1
    return clean[m.start():i]

def pp_eval(expr, macros):
    expr = re.sub(r'\b(\d+)[uUlL]+\b', r'\1', expr.strip())
    expr = expr.replace('&&', ' and ').replace('||', ' or ').replace('!', ' not ')
    return bool(eval(expr, {'__builtins__': {}}, macros))

def preprocess_pp(src, macros):
    out, stack = [], []
    for line in src.splitlines():
        s = line.strip()
        if s.startswith('#if '):
            parent = all(a for a, _ in stack)
            cond = parent and pp_eval(s[4:], macros)
            stack.append([cond, cond])
        elif s.startswith('#elif '):
            parent = all(a for a, _ in stack[:-1])
            active, taken = stack[-1]
            cond = parent and (not taken) and pp_eval(s[6:], macros)
            stack[-1] = [cond, taken or cond]
        elif s == '#else':
            parent = all(a for a, _ in stack[:-1])
            _, taken = stack[-1]
            stack[-1] = [parent and (not taken), True]
        elif s == '#endif':
            stack.pop()
        elif all(a for a, _ in stack):
            out.append(line)
    return '\n'.join(out)

def switch_case(body, case_name):
    m = re.search(r'\bcase\s+' + re.escape(case_name) + r'\s*:', body)
    if not m:
        return ''
    rest = body[m.end():]
    nxt = re.search(r'\n[ \t]*(?:case\s+\w+\s*:|default\s*:)', rest)
    return rest[:nxt.start()] if nxt else rest

def macro_value(src, name):
    m = re.search(r'^\s*#define\s+' + re.escape(name) + r'\s+([^\r\n/]+)', strip_c_comments(src), re.M)
    return m.group(1).strip() if m else ''

def macro_number(src, name):
    raw = macro_value(src, name).strip('() ')
    raw = re.sub(r'[uUlLfF]+$', '', raw)
    if not raw:
        return None
    return float(raw) if '.' in raw else int(raw)

main = text('Core/Src/main.c')
main_code = strip_c_comments(main)
stage1_h = text('BSP/Stage1Nav.h')
stage1_c = text('BSP/Stage1Nav.c')
motor_c = text('BSP/Motor.c')
gpio_c = text('Core/Src/gpio.c')

check(macro_value(main, 'GC_APP_MODE_DIR_CALIB') == '1' and
      macro_value(main, 'GC_APP_MODE_STAGE1_NAV') == '2' and
      macro_value(main, 'GC_APP_MODE') == 'GC_APP_MODE_STAGE1_NAV',
      'default GC_APP_MODE selects GC_APP_MODE_STAGE1_NAV')

stage1_macros = {
    'GC_APP_MODE_DIR_CALIB': int(macro_number(main, 'GC_APP_MODE_DIR_CALIB')),
    'GC_APP_MODE_STAGE1_NAV': int(macro_number(main, 'GC_APP_MODE_STAGE1_NAV')),
    'STAGE1_USE_IMU': int(macro_number(stage1_h, 'STAGE1_USE_IMU')),
    'STAGE1_USE_VISION': int(macro_number(stage1_h, 'STAGE1_USE_VISION')),
    'STAGE1_USE_PLOW_SERVO': int(macro_number(stage1_h, 'STAGE1_USE_PLOW_SERVO')),
    'STAGE1_USE_CAM_SERVO': int(macro_number(stage1_h, 'STAGE1_USE_CAM_SERVO')),
    'STAGE1_CAM_INIT_DEG': int(macro_number(stage1_h, 'STAGE1_CAM_INIT_DEG')),
    'STAGE1_USE_DEBUG_UART': int(macro_number(stage1_h, 'STAGE1_USE_DEBUG_UART')),
}
main_nav_fn = preprocess_pp(c_function(main, 'main'), {**stage1_macros, 'GC_APP_MODE': stage1_macros['GC_APP_MODE_STAGE1_NAV']})
main_calib_fn = preprocess_pp(c_function(main, 'main'), {**stage1_macros, 'GC_APP_MODE': stage1_macros['GC_APP_MODE_DIR_CALIB']})
err_fn = c_function(main, 'Error_Handler')

for ip in ['GPIO', 'TIM4', 'TIM5', 'TIM12', 'TIM15', 'TIM16', 'TIM17', 'UART4', 'USART1_UART']:
    call = 'MX_' + ip + '_Init();'
    check(main_nav_fn.count(call) == 1 and main_nav_fn.index(call) < main_nav_fn.index('Motor_Start();'),
          ip + ' initialized once before Motor_Start in Stage1Nav mode')
for ip in ['TIM1', 'TIM2', 'TIM3', 'TIM8', 'SPI4', 'I2C2', 'UART5', 'FREERTOS']:
    check('MX_' + ip + '_Init();' not in main_nav_fn, ip + ' inactive in Stage1Nav mode')
check('Servo2_Start();' in main_nav_fn and 'Servo2_Control(' in main_nav_fn,
      'Stage1Nav starts U8 plow servo (TIM17) at initial angle')
check('Servo_Start();' not in main_nav_fn,
      'U7 camera servo (TIM16) stays lazy-idle at boot until first valid cam_deg command')
check('osKernelStart' not in main_code, 'Stage1 firmware does not start the scheduler')

check('Motor_Start();' in main_nav_fn and 's_motors_ready = 1U;' in main_nav_fn and
      main_nav_fn.index('Motor_Start();') < main_nav_fn.index('s_motors_ready = 1U;') <
      main_nav_fn.index('IMU_Init(&huart4)') < main_nav_fn.index('Stage1Vision_Init(&huart1)') <
      main_nav_fn.index('Stage1_Init(NULL);'),
      'Stage1Nav startup initializes motors, IMU and USART1 vision before Stage1_Init')
check(main_nav_fn.index('MX_UART4_Init();') < main_nav_fn.index('IMU_Init(&huart4)'),
      'UART4 initialized before starting IMU reception')
check(main_nav_fn.index('MX_USART1_UART_Init();') < main_nav_fn.index('Stage1Vision_Init(&huart1)'),
      'USART1 initialized before starting vision reception')
check(bool(re.search(r'if\s*\(\s*IMU_Init\(&huart4\)\s*!=\s*HAL_OK\s*\)\s*\{\s*Error_Handler\(\);', main_nav_fn, re.S)),
      'IMU_Init failure triggers Error_Handler')
check(bool(re.search(r'if\s*\(\s*Stage1Vision_Init\(&huart1\)\s*!=\s*HAL_OK\s*\)\s*\{\s*Error_Handler\(\);', main_nav_fn, re.S)),
      'Stage1Vision_Init failure triggers Error_Handler')
loop_m = re.search(r'while\s*\(\s*1\s*\)\s*\{(.*)\}', main_nav_fn, re.S)
check(bool(loop_m) and main_nav_fn.index('Stage1_Init(NULL);') < loop_m.start() and
      'Stage1_Step(HAL_GetTick());' in (loop_m.group(1) if loop_m else ''),
      'main loop steps Stage1_Step after Stage1_Init')
check('Stage1_RunDirCalibrationOnce();' in main_calib_fn and
      main_calib_fn.index('Motor_Start();') < main_calib_fn.index('Stage1_RunDirCalibrationOnce();') and
      'Stage1_Step(' not in main_calib_fn,
      'DIR_CALIB mode runs single-shot calibration without Stage1_Step')
check('if (s_motors_ready != 0U)' in err_fn and 'Stage1_StopAllMotors();' in err_fn and
      err_fn.index('Stage1_StopAllMotors();') < err_fn.index('__disable_irq();'),
      'Error_Handler stops all motors when initialized before disabling IRQs')

motor_start_fn = c_function(motor_c, 'Motor_Start')
for ch_expr in ['&htim4, TIM_CHANNEL_3, 0U', '&htim5, TIM_CHANNEL_3, 0U',
                '&htim15, TIM_CHANNEL_1, 0U', '&htim12, TIM_CHANNEL_1, 0U']:
    check(f'__HAL_TIM_SET_COMPARE({ch_expr})' in motor_start_fn, f'Motor_Start zeros {ch_expr}')
for m_idx in range(1, 5):
    check(f'HAL_GPIO_WritePin(MOTOR{m_idx}_DIR_GPIO_Port, MOTOR{m_idx}_DIR_Pin, GPIO_PIN_RESET);' in motor_start_fn,
          f'Motor_Start clears MOTOR{m_idx}_DIR')
check(motor_start_fn.rindex('__HAL_TIM_SET_COMPARE(') < motor_start_fn.index('HAL_TIM_PWM_Start(') and
      'Error_Handler();' in motor_start_fn,
      'Motor_Start clears PWM compares before starting timers and checks HAL status')

stop_all_fn = c_function(stage1_c, 'Stage1_StopAllMotors')
check('Motor_CoastAll();' in stop_all_fn, 'Stage1 error stop clears both inputs of every bridge')
init_fn = c_function(stage1_c, 'Stage1_Init')
check(init_fn.index('Stage1_StopAllMotors();') < init_fn.index('ApplyMotorPwmPrescaler(STAGE1_PWM_PSC);') <
      init_fn.index('Motor_EnableSymmetricPwm()'),
      'Stage1 only enables symmetric drive after clearing outputs and applying the PWM prescaler')
check('IsValidConfig()' in init_fn and 'STAGE1_FAULT_MOTOR_INIT' in init_fn,
      'Stage1 validates configuration and fails closed on drive initialization failure')
check('Motor_EnableSymmetricPwm()' not in c_function(stage1_c, 'Stage1_RunDirCalibrationOnce'),
      'Legacy direction calibration does not switch DIR pins to PWM')

psc_fn = c_function(stage1_c, 'ApplyMotorPwmPrescaler')
runtime_psc = int(macro_number(stage1_h, 'STAGE1_PWM_PSC'))
for t_num in [4, 5, 12, 15]:
    check(f'__HAL_TIM_SET_PRESCALER(&htim{t_num}, psc);' in psc_fn and
          f'htim{t_num}.Instance->EGR = TIM_EGR_UG;' in psc_fn,
          f'ApplyMotorPwmPrescaler updates TIM{t_num} PSC and UG')
    arr = int(re.search(fr'htim{t_num}\.Init\.Period = (\d+);', tim)[1])
    check(240000000 / (runtime_psc + 1) / (arr + 1) == 2000,
          f'TIM{t_num} Stage1 PWM frequency is 2 kHz')

side_drive_fn = c_function(stage1_c, 'ApplyMotion')
for idx, timer, ch1, ch2, af, side, expected_sign in [
    (1, 5, 3, 4, 2, 'right', 1.0), (2, 4, 3, 4, 2, 'right', 1.0),
    (3, 15, 1, 2, 4, 'left', -1.0), (4, 12, 1, 2, 2, 'left', -1.0),
]:
    check(macro_number(stage1_h, f'STAGE1_SIGN_M{idx}') == expected_sign,
          f'STAGE1_SIGN_M{idx} forward sign')
    check(macro_value(stage1_h, f'STAGE1_CALIB_M{idx}') == f'STAGE1_SIGN_M{idx}',
          f'STAGE1_CALIB_M{idx} uses forward sign')
    check(f'Motor{idx}_Control(s_cfg.sign_m{idx} * command.{side});' in side_drive_fn,
          f'Stage1 maps {side} command to M{idx}')
    wiring = (f'&htim{timer}, TIM_CHANNEL_{ch1}, TIM_CHANNEL_{ch2}, '
              f'MOTOR{idx}_DIR_GPIO_Port, MOTOR{idx}_DIR_Pin, GPIO_AF{af}_TIM{timer}')
    check(wiring in motor_c, f'M{idx} IN1 and IN2 use TIM{timer} CH{ch1}/CH{ch2}')
pair_write = c_function(motor_c, 'SetInputs')
check(pair_write.index('SET_BIT(timer->Instance->CR1, TIM_CR1_UDIS)') <
      pair_write.index('__HAL_TIM_SET_COMPARE(timer, output->in1_channel, in1)') <
      pair_write.index('__HAL_TIM_SET_COMPARE(timer, output->in2_channel, in2)') <
      pair_write.index('CLEAR_BIT(timer->Instance->CR1, TIM_CR1_UDIS)'),
      'Both preloaded PWM values arm together for the next update')
dual_init = c_function(motor_c, 'Motor_EnableSymmetricPwm')
check(dual_init.index('HAL_TIM_PWM_Start(') < dual_init.index('HAL_GPIO_Init(') and
      'HAL_TIM_PWM_Stop(' in dual_init,
      'IN2 PWM starts at zero before any pin remux and can roll back')
check('SetInputs(&s_outputs[i], period, period);' in c_function(motor_c, 'Motor_BrakeAll'),
      'Brake drives both bridge inputs high')

for pin in ('PE3', 'PC5'):
    check(ioc.get(pin + '.Signal') == 'GPIO_Input' and
          ioc.get(pin + '.GPIO_PuPd') == 'GPIO_PULLUP', pin + ' active-low input with pull-up')
gpio_init_fn = c_function(gpio_c, 'MX_GPIO_Init')
check('GPIO_PIN_3' in gpio_init_fn and 'GPIO_MODE_INPUT' in gpio_init_fn and 'GPIO_PULLUP' in gpio_init_fn and
      'HAL_GPIO_Init(GPIOE, &GPIO_InitStruct);' in gpio_init_fn and
      'GPIO_PIN_5' in gpio_init_fn and 'HAL_GPIO_Init(GPIOC, &GPIO_InitStruct);' in gpio_init_fn,
      'MX_GPIO_Init configures PE3 (K1) and PC5 (K2) as pull-up inputs')

step_fn = c_function(stage1_c, 'Stage1_Step')
check('HAL_GPIO_ReadPin(GPIOE, GPIO_PIN_3)' in step_fn and
      'HAL_GPIO_ReadPin(GPIOC, GPIO_PIN_5)' in step_fn, 'Stage1 reads K1 and K2')
check(step_fn.index('Stop(STAGE1_FAULT_MANUAL_STOP') < step_fn.index('if (now_ms == s_last_poll_ms)'),
      'Raw K2 stops the armed vehicle before the sampling or control gate')
check('STAGE1_FAULT_IMU_STALE' in step_fn and 'STAGE1_FAULT_TILT' in step_fn,
      'Stage1 checks IMU age and tilt before motion')
check('sample.frame_count == s_imu.angles.frame_count' in c_function(stage1_c, 'UpdateImu'),
      'Stage1 ages cached IMU frames')
log_c = text('BSP/Stage1Log.c')
check('[S1] BOOT v=ref8b' in log_c and '[S1] SUM' in log_c and '[S1] CFG' in log_c and '[S1] VIS' in log_c,
      'First-stage serial output includes versioned boot, configuration, vision and run summary')
tx_service = c_function(log_c, 'Stage1Log_Service')
check('UART_FLAG_TXE' in tx_service and 'huart1.Instance->TDR' in tx_service and
      not re.search(r'\bHAL_UART_Transmit\w*\s*\(', log_c),
      'Stage1 drains at most one debug byte when USART1 is ready')

expected_stage1_macros = {
    'STAGE1_USE_IMU': 1,
    'STAGE1_USE_VISION': 1,
    'STAGE1_USE_DEBUG_UART': 1,
    'STAGE1_TURN_FIRST': 1,
    'STAGE1_START_ON_K1': 1,
    'STAGE1_IMU_YAW_LEFT_POS': 1,
    'STAGE1_PRE_MOVE_DELAY_MS': 500,
    'STAGE1_CTRL_PERIOD_MS': 20,
    'STAGE1_IMU_STALE_MS': 120,
    'STAGE1_VISION_STALE_MS': 200,
    'STAGE1_VISION_MIN_LEG1_MS': 200,
    'STAGE1_VISION_MAX_LEG1_MS': 1600,
    'STAGE1_VISION_TURN_WIDTH_PX': 165,
    'STAGE1_VISION_STOP_YBOT_PX': 460,
    'STAGE1_VISION_CONSEC_FRAMES': 3,
    'STAGE1_VISION_STEER_GAIN': 0.02,
    'STAGE1_VISION_STEER_MAX_DEG': 8.0,
    'STAGE1_MAX_PWM': 16800,
    'STAGE1_LEAVE_START_MS': 800,
    'STAGE1_LEG1_MS': 450,
    'STAGE1_ZONE3_LEG1_MS': 1000,
    'STAGE1_RIGHT_FWD_TRIM_PWM': -1500,
    'STAGE1_EDGE_INWARD_DEG': 2.5,
    'STAGE1_LEG2_MS': 750,
    'STAGE1_ZONE3_LEG2_MS': 750,
    'STAGE1_ZONE1_TURN_DEG': 45,
    'STAGE1_ZONE2_TURN_DEG': -45,
    'STAGE1_ZONE3_TURN_DEG': -45,
    'STAGE1_ZONE4_TURN_DEG': 45,
}
for name, expected in expected_stage1_macros.items():
    check(macro_number(stage1_h, name) == expected, f'{name} expected {expected}')
check(macro_value(stage1_h, 'STAGE1_DEFAULT_ZONE') == 'STAGE1_ZONE_1', 'Stage1 defaults to Zone 1')
limit = macro_number(stage1_h, 'STAGE1_MAX_PWM')
trim = abs(macro_number(stage1_h, 'STAGE1_RIGHT_FWD_TRIM_PWM')) / 2
for name in ('STAGE1_LEAVE_START_PWM', 'STAGE1_CRUISE_PWM'):
    pwm = macro_number(stage1_h, name)
    check(trim < pwm <= limit - trim, f'{name} plus either side trim stays inside Stage1 PWM limit')
check(0 < macro_number(stage1_h, 'STAGE1_TURN_MIN_PWM') <= macro_number(stage1_h, 'STAGE1_TURN_PWM') <= limit,
      'Turn PWM fits within Stage1 PWM limit')
check(macro_number(stage1_h, 'STAGE1_LAUNCH_RAMP_MS') < macro_number(stage1_h, 'STAGE1_LEAVE_START_MS'),
      'Launch ramp ends during the first drive segment')

uart4 = function(text('Core/Src/usart.c'), 'MX_UART4_Init')
for setting in ['BaudRate = 115200', 'WordLength = UART_WORDLENGTH_8B',
                'StopBits = UART_STOPBITS_1', 'Parity = UART_PARITY_NONE',
                'Mode = UART_MODE_TX_RX', 'HwFlowCtl = UART_HWCONTROL_NONE']:
    check('huart4.Init.'+setting+';' in uart4, 'UART4 '+setting)
check(ioc.get('NVIC.UART4_IRQn', '').startswith('true'), 'UART4 enabled in IOC')
check('HAL_NVIC_EnableIRQ(UART4_IRQn)' in text('Core/Src/usart.c'), 'UART4 NVIC enable')
check('HAL_UART_IRQHandler(&huart4)' in function(text('Core/Src/stm32h7xx_it.c'), 'UART4_IRQHandler'),
      'UART4 interrupt dispatches to its HAL handle')
check(ioc.get('PD0.GPIO_PuPd') == 'GPIO_PULLUP', 'UART4 RX pull-up survives IOC regeneration')
uart4_msp = branch(text('Core/Src/usart.c'), 'HAL_UART_MspInit', 'UART4')
check(bool(re.search(r'GPIO_InitStruct.Pin = GPIO_PIN_0;\s*GPIO_InitStruct.Pull = GPIO_PULLUP;\s*HAL_GPIO_Init\(GPIOD, &GPIO_InitStruct\);', uart4_msp)),
      'UART4 RX alone receives an idle-high pull-up')
uart4_irq = function(text('Core/Src/stm32h7xx_it.c'), 'UART4_IRQHandler')
check('IMU_RecordUartIrq(&huart4)' in uart4_irq and
      uart4_irq.index('IMU_RecordUartIrq(&huart4)') < uart4_irq.index('HAL_UART_IRQHandler(&huart4)'),
      'UART4 errors are observed before HAL clears them')
uart5 = function(text('Core/Src/usart.c'), 'MX_UART5_Init')
for setting in ['BaudRate = 115200', 'WordLength = UART_WORDLENGTH_8B',
                'StopBits = UART_STOPBITS_1', 'Parity = UART_PARITY_NONE',
                'Mode = UART_MODE_TX_RX', 'HwFlowCtl = UART_HWCONTROL_NONE']:
    check('huart5.Init.'+setting+';' in uart5, 'UART5 '+setting)
check(ioc.get('PB12.GPIO_PuPd') == 'GPIO_PULLUP', 'UART5 RX pull-up survives IOC regeneration')
uart5_msp = branch(text('Core/Src/usart.c'), 'HAL_UART_MspInit', 'UART5')
check(bool(re.search(r'GPIO_InitStruct.Pin = GPIO_PIN_12;\s*GPIO_InitStruct.Pull = GPIO_PULLUP;\s*HAL_GPIO_Init\(GPIOB, &GPIO_InitStruct\);', uart5_msp)),
      'UART5 RX alone receives an idle-high pull-up')
uart5_irq = function(text('Core/Src/stm32h7xx_it.c'), 'UART5_IRQHandler')
check('Stage1Vision_RecordUartIrq(&huart5)' in uart5_irq and
      uart5_irq.index('Stage1Vision_RecordUartIrq(&huart5)') < uart5_irq.index('HAL_UART_IRQHandler(&huart5)'),
      'UART5 vision errors are observed before HAL clears them')
check(ioc.get('PA10.GPIO_PuPd') == 'GPIO_PULLUP', 'USART1 RX pull-up survives IOC regeneration')
check('NVIC.USART1_IRQn' in ioc and 'true\\:5\\:0' in ioc['NVIC.USART1_IRQn'], 'USART1 IOC IRQ priority')
usart1_msp = branch(text('Core/Src/usart.c'), 'HAL_UART_MspInit', 'USART1')
check(bool(re.search(r'GPIO_InitStruct.Pin = GPIO_PIN_10;\s*GPIO_InitStruct.Pull = GPIO_PULLUP;\s*HAL_GPIO_Init\(GPIOA, &GPIO_InitStruct\);', usart1_msp)),
      'USART1 RX alone receives an idle-high pull-up')
check('HAL_NVIC_SetPriority(USART1_IRQn, 5, 0)' in usart1_msp and 'HAL_NVIC_EnableIRQ(USART1_IRQn)' in usart1_msp,
      'USART1 NVIC enabled at priority 5')
usart1_irq = function(text('Core/Src/stm32h7xx_it.c'), 'USART1_IRQHandler')
check('Stage1Vision_RecordUartIrq(&huart1)' in usart1_irq and
      usart1_irq.index('Stage1Vision_RecordUartIrq(&huart1)') < usart1_irq.index('HAL_UART_IRQHandler(&huart1)'),
      'USART1 vision errors are observed before HAL clears them')
check(gpio_routes(branch(tim,'HAL_TIM_MspPostInit','TIM16')) ==
      {('GPIOB',8,'GPIO_AF1_TIM16')}, 'servo PWM routes to PB8/TIM16_CH1')

uvprojx_path = root / 'MDK-ARM/GC.uvprojx'
uv_root = ET.parse(uvprojx_path).getroot()
bsp_groups = [g for g in uv_root.findall('.//Group') if g.findtext('GroupName') == 'BSP']
check(len(bsp_groups) == 1, 'Keil project has exactly one BSP group')
bsp_files = {}
if bsp_groups:
    for f_elem in bsp_groups[0].findall('./Files/File'):
        f_name = f_elem.findtext('FileName', '')
        f_type = f_elem.findtext('FileType', '')
        f_rel = f_elem.findtext('FilePath', '')
        check(f_name not in bsp_files, f'Keil BSP duplicate entry: {f_name}')
        bsp_files[f_name] = (f_type, f_rel)
        resolved = (uvprojx_path.parent / f_rel.replace('\\', '/')).resolve()
        check(resolved.is_file(), f'Keil BSP file exists on disk: {f_rel}')
for req_name, req_type in [('Stage1Nav.c', '1'), ('Stage1Nav.h', '5'),
                           ('Stage1Motion.c', '1'), ('Stage1Motion.h', '5'),
                           ('Stage1Log.c', '1'), ('Stage1Log.h', '5'),
                           ('Stage1Vision.c', '1'), ('Stage1Vision.h', '5'),
                           ('Motor.c', '1'), ('Motor.h', '5'),
                           ('IMU.c', '1'), ('IMU.h', '5'),
                           ('ChassisTest.c', '1'), ('Servo.c', '1'), ('Servo.h', '5')]:
    check(req_name in bsp_files and bsp_files[req_name][0] == req_type,
          f'Keil BSP includes {req_name} (FileType={req_type})')
inc_paths = [p.strip().replace('\\', '/') for p in uv_root.findtext('.//Cads/VariousControls/IncludePath', '').split(';') if p.strip()]
check('../BSP' in inc_paths and (uvprojx_path.parent / '../BSP').is_dir(), 'Keil C include paths contain ../BSP')
check(gpio_routes(branch(text('Core/Src/usart.c'),'HAL_UART_MspInit','USART1')) ==
      {('GPIOA',9,'GPIO_AF7_USART1'),('GPIOA',10,'GPIO_AF7_USART1')}, 'USART1 PA9/PA10 GPIO routing')
uart1 = function(text('Core/Src/usart.c'), 'MX_USART1_UART_Init')
for setting in ['BaudRate = 115200', 'WordLength = UART_WORDLENGTH_8B',
                'StopBits = UART_STOPBITS_1', 'Parity = UART_PARITY_NONE',
                'Mode = UART_MODE_TX_RX', 'HwFlowCtl = UART_HWCONTROL_NONE']:
    check('huart1.Init.'+setting+';' in uart1, 'USART1 '+setting)
check('StartDefaultTask' not in text('Core/Src/freertos.c'), 'old motor task removed')
check(text('Core/Src/stm32h7xx_it.c').count('void UART5_IRQHandler(void)') == 1, 'UART5 duplicate IRQ')
check('NVIC.UART5_IRQn' in ioc and 'true\\:5\\:0' in ioc['NVIC.UART5_IRQn'], 'UART5 IOC IRQ priority')
check('HAL_NVIC_SetPriority(UART5_IRQn, 5, 0)' in text('Core/Src/usart.c'), 'UART5 C IRQ priority')
check('HAL_NVIC_SetPriority' not in text('BSP/IMU.c'), 'IMU does not override generated IRQ priority')
check('Spi45ClockSelection = RCC_SPI45CLKSOURCE_D2PCLK1' in text('Core/Src/spi.c'), 'SPI4 kernel clock')
check('SPI_BAUDRATEPRESCALER_4' in text('Core/Src/spi.c'), 'SPI4 divider')
check('HAL_GPIO_WritePin(SPI4_CS_GPIO_Port, SPI4_CS_Pin, GPIO_PIN_SET)' in text('Core/Src/gpio.c'), 'CS inactive on startup')
all_code = '\n'.join(p.read_text(encoding='utf-8',errors='replace') for folder in ['Core','BSP'] for p in (root/folder).rglob('*') if p.suffix in ['.c','.h'])
check(not re.search(r'\bSPI3\b|\bhspi3\b|SPI3_CS|MX_SPI3_Init|USER_LED|TIM1_CH2N|HAL_TIMEx_PWMN_Start',all_code), 'old peripheral references')
for f in failures: print('FAIL:',f)
print(f'Board configuration checks: {checks}, failures: {len(failures)}')
sys.exit(bool(failures))
