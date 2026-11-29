# 机械臂上位机开发

六轴机械臂的 PC 端上位机。**主站是 STM32H743（EtherCAT 1kHz），这台电脑只负责算和画。**

纯 Python + matplotlib，不依赖 Qt、ROS、C++。

---

## 现在已经做到哪一步

| 阶段 | 内容 | 状态 |
|---|---|---|
| 第一阶段 V0.1 | 6 个滑块拖动 · 3D 骨架跟着动（全假数据） | ✅ 已完成 |
| **第二阶段 V0.2** | **逆解（位姿→6 角，8 组解）· 梯形速度 · 直线插补** | ✅ 已完成 |
| **第三阶段 V0.3** | **通信层：协议打包/解包 · CRC-16/CCITT-FALSE · 拆包状态机 · 假主站 · 1000 帧回环** | ✅ 已完成（真串口待硬件） |
| **第四阶段 V0.4** | **界面 + 通信接起来：蓝=目标 / 橙=实际，200 Hz 收发，实时统计** | ✅ 已完成（假主站） |
| 真机联调 | 接 ESP32 / 真 H743 | ⬜ 等硬件 |
| 第五阶段 V0.5 | 状态机 · 软限位 · 心跳 · 看门狗 | ⬜ 待做 |
| 第六阶段 V1.0 | 界面 · PyInstaller 打包 · Inno Setup | ⬜ 待做 |

---

## 目录

```
上位机开发（实战）/
├── 00_六阶段开发计划与AI边界.md    # 总体计划、验收标准、AI 能/不能做什么
├── 第一阶段/                       # V0.1 正解 + 3D 骨架
│   ├── config.py                   # DH 参数表（唯一数据源）
│   ├── kinematics.py               # 正运动学
│   ├── robot_app.py                # 界面
│   └── README.md
└── 第二阶段/                       # V0.2 逆解 + 轨迹
    ├── config.py                   # 同上
    ├── kinematics.py               # 正运动学（含 fkine_frames）
    ├── ik.py                       # 逆运动学：8 组解析解
    ├── traj.py                     # 梯形速度 + 笛卡尔直线
    ├── selftest.py                 # 闭环自检（四项）
    ├── app.py                      # 界面：给位姿，自动解算
    └── README.md

└── 第三阶段/                       # V0.3 通信层
    ├── protocol.py                 # 帧结构 + CRC + 打包/解包（含完整协议表）
    ├── test_protocol.py            # 40 项协议自检
    ├── link.py                     # 串口 / 内存管道
    ├── fake_master.py              # 假主站（可注入故障）
    ├── transport.py                # 收帧线程 + 掉线判定
    ├── test_link.py                # 22 项端到端自检
    ├── demo_loopback.py            # 看得见的 200 Hz 回环
    └── README.md

└── 第四阶段/                       # V0.4 界面 + 通信
    ├── _paths.py                   # 把第二、第三阶段加进 sys.path
    ├── session.py                  # 一次连接（真串口 / 假主站）+ 200 Hz 发送线程
    ├── app.py                      # 界面：蓝=目标 / 橙=实际
    └── README.md
```

---

## 怎么跑

依赖：Python 3.9+、`numpy`、`matplotlib`；接真串口时才需要 `pyserial`

```bash
pip install numpy matplotlib
pip install pyserial      # 只有接真串口才要
```

**第一阶段**（看正解：给角度，看机械臂去哪）

```bash
cd 第一阶段
python kinematics.py    # 自检：q=0 应到 (220, 0, 400) mm
python robot_app.py     # 打开界面
```

**第二阶段**（看逆解：给位置，算角度）

```bash
cd 第二阶段
python selftest.py      # 自检：四项全过才算数
python traj.py          # 看轨迹规划输出
python app.py           # 打开界面
```

**第三阶段**（看通信：不需要硬件，用假主站顶着）

```bash
cd 第三阶段
python test_protocol.py                    # 40 项协议自检
python test_link.py                        # 22 项端到端自检
python demo_loopback.py --seconds 5        # 200 Hz 回环，实时统计
python demo_loopback.py --seconds 5 --corrupt 50 --garbage 30 --drop 20   # 带故障注入
```

**第四阶段**（界面里连着跑：拖滑块 → 发出去 → 收回来 → 两条臂一起画）

```bash
cd 第四阶段
python app.py
# 点"端口：假主站" → 点"连 接"
```

---

## 机械臂参数

无偏置球腕 6R · 标准 DH（distal）· 单位 mm

| 关节 | alpha (°) | a (mm) | d (mm) | 说明 |
|---|---|---|---|---|
| 1 | +90 | 0 | 120 | 腰部回转 |
| 2 | 0 | 220 | 0 | 大臂 |
| 3 | −90 | 0 | 0 | 小臂（球腕起始） |
| 4 | +90 | 0 | 200 | 腕偏置 |
| 5 | −90 | 0 | 0 | 腕 |
| 6 | 0 | 0 | 80 | 腕转（+ 夹爪约 150） |

- 自重 q=0 时末端在 **(220, 0, 400) mm**，工具朝 **+Z（朝上）**
- 腕心到肩关节最大伸展 **420 mm**（θ3 = −90° 时）
- 负载 1kg，重复定位 ±0.5mm

> 注意：`02_六轴正解模板.py` 里的 `0.4521 / -0.15005 / 0.4318` 是 **PUMA560** 的数，
> 不是这台机械臂的。别拿它对答案。

---

## 一句话讲清这套系统

1. 机械臂不会"想"，它只会照着一张时间表走。
2. 电脑负责算表（规划 + 逆解），主站负责报时（每 1 毫秒喊一拍）。
3. 球腕之所以是标准解，是因为手腕三轴交于一点，数学上能拆成"手在哪、手朝哪"两道独立小题。
