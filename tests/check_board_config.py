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

main = text('Core/Src/main.c')
for ip in ['GPIO','TIM16','TIM17']:
    check(main.count('MX_'+ip+'_Init();') == 1, ip+' main initialization count')
for ip in ['TIM1','TIM2','TIM3','TIM4','TIM5','TIM8','TIM12','TIM15','SPI4','I2C2','UART4','UART5','USART1_UART','FREERTOS']:
    check('MX_'+ip+'_Init();' not in main, ip+' inactive during standalone servo test')
check('osKernelStart' not in main and 'IMU_Init' not in main, 'standalone servo test has no scheduler or IMU startup')
check('HAL_UART_Transmit' not in main and 'HAL_UART_Receive' not in main and 'UART_TEST_' not in main, 'old UART test removed')
check(gpio_routes(branch(tim,'HAL_TIM_MspPostInit','TIM16')) ==
      {('GPIOB',8,'GPIO_AF1_TIM16')}, 'servo PWM routes to PB8/TIM16_CH1')
check('Servo_Start();' in main and main.index('Servo_Control(90.0f);') < main.index('Servo_Start();'), 'servo initial target set before PWM starts')
check('Servo2_Start();' in main and main.index('Servo2_Control(90.0f);') < main.index('Servo2_Start();'), 'servo2 initial target set before PWM starts')
check(not re.search(r'Motor_Start\(|Motor[1-4]_Control\(', main), 'motor test is no longer active')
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
