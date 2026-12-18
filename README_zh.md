# 基于视觉的自动驾驶小车

**第 26 届中国机器人及人工智能大赛（2024）城市与道路识别赛项 · 全国二等奖**

3 人团队，本人担任队长 · 部署平台：NVIDIA Jetson

小车用 CNN 回归模型根据车道图像输出转向角，同时用 YOLOv5 识别交通标志和红绿灯，按规则调整车速。车道跟随和标志识别分别在两个独立进程中运行，标志检测再慢也不会阻塞转向控制。

## 系统结构

```mermaid
flowchart LR
    LC[车道摄像头] --> HSV[HSV 车道掩膜<br/>缩放到 120×120] --> CNN[CNN 转向回归<br/>PaddlePaddle]
    SC[标志摄像头] --> YOLO[YOLOv5 检测<br/>置信度 ≥ 0.80] --> RULES[规则逻辑<br/>限速 / 停车 / 红绿灯]
    RULES -- multiprocessing.Queue --> CTRL
    CNN --> CTRL[车辆控制<br/>转向 + 速度]
    CTRL -- 串口 --> CHASSIS[底盘控制器]
```

## 工作流程

| 步骤 | 脚本 | 内容 |
| --- | --- | --- |
| 1. 采集数据 | `Data_Coll.py` | 用手柄（`/dev/input/js0`）遥控小车行驶，把每帧车道图像和当时的转向值成对保存 |
| 2. 划分数据集 | `Create_Data_Liet.py` | 按 9:1 生成 `train.list` / `test.list` |
| 3. 标注 | （外部工具 [labelImg](https://github.com/HumanSignal/labelImg)） | 为 YOLOv5 标注交通标志的边界框 |
| 4. 训练 | `Train_Model.py` | PaddlePaddle CNN 转向回归：输入 3×120×120，MSE 损失，Adam（lr 1e-3），batch 32，训练 60 轮，保存测试损失最低的模型 |
| 5. 推理 | `Auto_Driver.py` | 车道跟随和标志识别两个进程并行，通过串口向底盘发送速度和转向指令 |

## 关键实现

- **车道预处理**：HSV 阈值提取车道颜色，生成二值掩膜后缩放到 120×120 输入 CNN，降低光照和背景对模型的干扰。
- **转向输出**：模型直接回归舵机 PWM 值，限幅在 1100–1900（1500 为直行）。
- **标志逻辑**：只采纳置信度 ≥ 0.80 的检测结果，并用检测框面积判断距离，标志足够近时才触发动作（例如限速牌面积 ≥ 1350 像素）。
- **人行横道**：识别到斑马线后先停车约 1.2 秒，再以较低速度通过，一段时间后恢复正常车速。
- **进程间通信**：标志进程把目标车速写入 `multiprocessing.Queue`，车道进程每帧读取并合成最终指令。
- **事件日志**：每次有效检测记录标签、置信度和面积，并附带 MD5 校验值，写入 `event_log.json`。

## 识别的元素

限速 / 解除限速、人行横道、红灯 / 绿灯、警告标志、变道、左转、右转。

## 已知局限

回头看这份比赛代码，有几处如果重做会改进：

- **推理跑在 CPU 上**：YOLOv5 用的是 `select_device('cpu')`，车道 CNN 用的是 `fluid.CPUPlace()`，没有用到 Jetson 的 GPU。改用 CUDA 或者 TensorRT 应该能明显提高帧率。
- **控制循环里有阻塞**：人行横道的停车用的是 `time.sleep(1.2)`，这段时间转向不更新，摄像头缓冲区也会积压旧帧。更好的做法是用时间戳实现非阻塞的状态机。
- **日志 I/O 越来越慢**：每次检测都把整个 `event_log.json` 读出来再完整写回，文件越大越慢。改成逐行追加（JSON Lines）可以把开销降到常数。
- **规则依赖手调阈值**：距离判断用的是固定的像素面积阈值，换了摄像头或安装高度就要重新标定。
- 使用的是 PaddlePaddle 旧版的 `fluid` 静态图 API。

## 说明

本仓库存档的是比赛时的主要源代码。部分辅助模块（`car_drive`、`hex_change`、`Img_Handle`、`cnn_model`、`reader` 以及 YOLOv5 的 `models/`、`utils/`）、训练数据和模型权重没有包含在内，所以不能直接运行。英文说明见 [README.md](README.md)。

技术栈：Python · PaddlePaddle · PyTorch / YOLOv5 · OpenCV · multiprocessing · Linux · NVIDIA Jetson · 串口通信
