/* Application tasks cleared: motor tests run only in main.c.
 * This allocation hook is retained for the FreeRTOS library still in the project.
 * No FreeRTOS task or scheduler is started.
 */
#include "FreeRTOS.h"
#include "task.h"

/* USER CODE BEGIN GET_IDLE_TASK_MEMORY */
static StaticTask_t xIdleTaskTCBBuffer;
static StackType_t xIdleStack[configMINIMAL_STACK_SIZE];

void vApplicationGetIdleTaskMemory( StaticTask_t **ppxIdleTaskTCBBuffer, StackType_t **ppxIdleTaskStackBuffer, uint32_t *pulIdleTaskStackSize )
{
  *ppxIdleTaskTCBBuffer = &xIdleTaskTCBBuffer;
  *ppxIdleTaskStackBuffer = &xIdleStack[0];
  *pulIdleTaskStackSize = configMINIMAL_STACK_SIZE;
}
/* USER CODE END GET_IDLE_TASK_MEMORY */

#define SPORT_PRIORITY 4
#define SPORT_STACK_SIZE 128
#define SERVO_PRIORITY 3
#define SERVO_STACK_SIZE 128
void SPORT_Task(void*parameter);
void SERVO_Task(void*parameter);
void MX_FREERTOS_Init(void)
{
  /* USER CODE BEGIN Init */
  xTaskCreate(SPORT_Task,"SPORT",SPORT_STACK_SIZE,NULL,SPORT_PRIORITY,NULL);
  xTaskCreate(SERVO_Task,"SERVO",SERVO_STACK_SIZE,NULL,SERVO_PRIORITY,NULL);
  /* USER CODE END Init */
}
void SPORT_Task(void*parameter)
{

}
void SERVO_Task(void*parameter)
{
    
}
