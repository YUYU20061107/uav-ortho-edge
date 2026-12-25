# 基于边缘计算的无人机正射影像实时生成：位姿投影增量镶嵌方法与算力预算分析

**饶黄宇**（中山大学遥感科学与技术学院）

> 预印本初稿，2026-12-26。代码与实验脚本随文开源（AGPL-3.0）。

**AI 协助披露**：本文的研究设计、方法取舍、实验判读与结论由作者本人负责；
AI 工具被用于代码实现辅助、合成实验脚本编写、文献检索整理与文字润色。
全部实验数字均由随文开源脚本实际运行产生并留存日志，未由 AI 生成或估算；
边缘设备算力预算为解析估计，文中已明确标注、未冒充实测。AI 不列为作者，
作者对全文内容与数据真实性承担全部责任。

## 摘要

无人机正射影像通常在飞行结束后由地面站批量拼接（特征匹配—光束法平差—镶嵌），
延迟以小时计，无法支撑应急测绘、农业巡田等需要「边飞边出图」的场景。本文提出
一种面向机载边缘计算的增量式正射镶嵌方法：每帧影像到达后，立即依据其 GNSS/IMU
报告位姿逆投影到持久化镶嵌画布，并以羽化权重增量融合，使飞行全程任意时刻都
存在一幅可用的正射影像；系统状态仅为两幅画布尺寸的数组，内存与帧数无关。
为在无真值条件下可复现地评估质量，本文构建了带精确真值的合成航测流（程序化
正射场景、割草机航线、航向抖动、光照漂移、传感器噪声与报告位姿误差），并以
覆盖率、接缝误差、重投影误差与真值 PSNR 为指标实测。参考配置（40 帧 320×240、
画布 1024×768、航向重叠 65%、旁向重叠 45%、位姿误差 σ=1.5 px）下，覆盖率
99.72%，PSNR 25.73 dB，接缝 MAE 均值 8.88 灰度级，单帧延迟 24.4 ms
（numpy CPU 实现，约 40.9 fps）。位姿误差扫描表明位姿质量是主导误差源：
σ 由 0 增至 6 px 时 PSNR 由 29.52 dB 降至 22.84 dB。本文同时给出 Jetson
Nano/Orin Nano/Orin NX 与树莓派 5 四档边缘设备的解析算力预算模型，并明确
标注其估计性质与适用边界。

**关键词**：无人机；正射影像；边缘计算；增量镶嵌；位姿投影；实时测绘

## 1 引言

消费级与行业级无人机已能以厘米级 GSD 采集影像，但正射产品仍依赖事后处理：
Pix4D、Metashape、OpenDroneMap 等管线以特征提取与匹配、SfM 稀疏重建、稠密
匹配、DSM 生成与正射纠正为序，单架次处理耗时通常为飞行时长的数倍。应急场景
（洪涝、滑坡、火灾）与时效农业场景需要的是飞行中即可读的图，而非落地后的
精修图。机载边缘算力（Jetson Orin 系列等）的普及使「边飞边镶嵌」成为可能，
但完整 SfM 管线在功耗与延迟上均不适配机载部署。

本文的取舍是：放弃特征匹配与平差，信任 GNSS/IMU 报告位姿，以增量逆投影
换取确定性延迟与有界内存，代价是绝对精度受位姿误差上限约束。我们量化这一
代价，并给出何时该引入视觉位姿精化（visual refinement）的判据。

贡献：（1）一种 O(画布) 内存、单帧确定性延迟的增量正射镶嵌方法及开源实现；
（2）带精确真值的合成航测评估协议（覆盖率/接缝/重投影/PSNR 四指标）；
（3）位姿误差—质量敏感性实测与四档边缘设备解析算力预算。

## 2 相关工作

无人机摄影测量已形成成熟的事后处理范式：Colomina 与 Molina [1]、Nex 与
Remondino [2] 的综述系统梳理了平台、导航定向与数据处理链，正射影像与 DSM
为其标准产品，处理耗时在整条作业链中占主导。影像拼接的经典路线为特征驱动：
SIFT [3]、ORB [4] 等局部特征匹配估计帧间变换，Brown 与 Lowe [5] 将其系统化
为全自动全景拼接，Szeliski [6] 给出了对齐与融合的完整教程式综述；融合端
自 Burt 与 Adelson [7] 的多分辨率样条以来，羽化、多频带与接缝优化是消除
曝光差与错位痕迹的主要手段。航测软件在此基础上加入光束法平差与 DEM 纠正，
以 COLMAP 为代表的增量式 SfM 管线 [8] 是开源侧的精度标杆，但其计算图是
批处理式的：特征提取、匹配图构建、增量重建与全局平差均以全集影像为输入，
天然不适配飞行中的逐帧到达模式。

实时增量镶嵌已有探索：Avola 等 [9] 以 A-KAZE 特征、ROI 加速与刚体变换
实现小型无人机视频的实时地理参考镶嵌；Portakal [10] 进一步去掉相机参数与
GPS 依赖，纯以特征匹配增量拼接；Hwang 等 [11] 以固定关键点预算的经典
特征配准在 CPU 上实现无人机视频的实时二维正射式制图，并明确指出弱纹理、
运动模糊、强视差下的失效模式与长序列漂移。这条路线的共同代价是：帧间变换
靠视觉估计，误差沿序列累积，且单帧耗时随纹理丰富程度波动，延迟上界难以
事先保证。

位姿驱动路线（direct georeferencing，直接地理参考）则信任机载 GNSS/IMU
给出的外方位元素。Eling 等 [12] 表明 RTK GPS+战术级 IMU+相机时间同步可达
厘米级地面单点精度；Hugenholtz 等 [13] 对比发现 RTK 直接地理参考的水平
精度可与地面控制点（GCP）方案相当，但 DSM 高程误差仍为 GCP 方案的 2–3 倍；
低成本 GNSS/IMU 在弱纹理地形上的直接地理参考误差与倾斜校正收益亦有实测
报告 [14]。这说明位姿质量（而非融合策略）决定该路线的精度上限，与本文
扫描实验的结论一致。

边缘计算的出发点是把计算放到数据源近旁以换取响应性 [15]。机载场景下
这一取舍更极端：功耗、散热与链路带宽同时受限，确定性延迟与有界内存
往往比峰值精度更重要。本文定位为位姿驱动的极简增量方案：不做特征匹配、
不累积视觉漂移、单帧成本只与足迹像素数有关，并以带真值的合成实验标定
其精度天花板，为后续视觉精化模块提供基线与收益预期。

## 3 方法

### 3.1 合成航测流

真值画布为程序化正射场景：地块镶嵌、道路网、对角道路、建筑块与细粒度
斑点纹理（使配准误差可测）。飞行按割草机航线采样，帧足迹带小角度航向
抖动（σ=1.2°），逐帧施加光照增益漂移（0.92–1.08）与高斯传感器噪声
（σ=2.5 灰度级）；报告位姿在真值上叠加 σ 可调的平移误差与航向误差
（σ=0.4°）。该协议的目的是可复现与可证伪，而非模拟真实地物分布。

### 3.2 增量逆投影镶嵌

对每帧计算旋转足迹在画布上的包围盒，将盒内画布像素逆映射回帧坐标双线性
采样，以距足迹边缘距离的平方羽化权重累积进画布累加器与权重图；输出为
二者之商。接缝误差定义为融合前新帧与已有镶嵌在重叠区像素的平均绝对差，
逐帧记录。状态内存为画布像素数 × 32 B（float64 累加器+权重），float32
部署减半，与帧数无关。

### 3.3 边缘算力预算模型

单帧成本以足迹像素数计：逆投影+羽化+累积约 60 flop/px、访存约 40 B/px，
有效算力利用率取 25%，另加 1.5 ms/帧固定开销（解码、位姿读取、核启动）。
该模型为解析估计，假设 GPU 核实现；小帧尺寸下固定开销主导，模型帧率不应
被解读为实测性能，须上机验证。

## 4 实验

环境：Python 3.12、numpy 1.26，CPU 单机实测；参考配置见摘要。

| 指标 | 数值 |
|---|---|
| 帧数 / 帧尺寸 / 画布 | 40 / 320×240 / 1024×768 |
| 覆盖率 | 99.72 % |
| PSNR（覆盖区，对真值） | 25.73 dB |
| 接缝 MAE 均值 / p95 | 8.88 / 11.54 灰度级 |
| 重投影误差均值 / p95 | 2.21 / 3.70 px |
| 单帧延迟均值 / p95 | 24.4 / 30.0 ms |
| 吞吐 | 40.9 fps |

覆盖率随帧数单调增长（第 10/20/30/40 帧分别为 42.0%/63.8%/85.9%/99.7%），
即飞行中任意时刻的中间产品均可读。

位姿误差扫描（其余配置不变，数据自 results/sweep.json）：

| σ (px) | 覆盖率 % | PSNR dB | PSNR 损失 dB | 接缝 MAE 均值/p95 | 重投影误差均值/p95 (px) | 单帧延迟均值 (ms) |
|---|---|---|---|---|---|---|
| 0 | 99.84 | 29.52 | 0 | 6.57 / 10.27 | 0.00 / 0.00 | 24.92 |
| 1.5 | 99.72 | 25.73 | 3.79 | 8.88 / 11.54 | 2.21 / 3.70 | 22.93 |
| 3.0 | 99.53 | 24.42 | 5.10 | 10.46 / 14.31 | 4.41 / 7.41 | 23.21 |
| 6.0 | 99.11 | 22.84 | 6.68 | 12.95 / 18.75 | 8.82 / 14.81 | 22.77 |

四档边缘设备解析预算（估计值，非实测；320×240 预览帧、1024×768 画布）：

| 设备档位 | 估计单帧延迟 (ms) | 估计帧率 (fps) | 镶嵌状态内存 float32/float64 (MB) |
|---|---|---|---|
| Jetson Nano 级（0.47 TFLOPS FP16，4 GB） | 1.62 | 617.3 | 12.6 / 25.2 |
| Jetson Orin Nano 级（20 TOPS，8 GB） | 1.55 | 647.2 | 12.6 / 25.2 |
| Jetson Orin NX 级（100 TOPS，16 GB） | 1.53 | 653.6 | 12.6 / 25.2 |
| 树莓派 5 级（CPU，8 GB） | 1.87 | 535.1 | 12.6 / 25.2 |

四档估计延迟几乎无差别，说明在预览分辨率下 1.5 ms/帧的固定开销假设
主导总延迟，投影 FLOPs 不是瓶颈；该结论依赖模型假设，须上机验证后
才能作为部署依据。

即使位姿完美，PSNR 上限约 29.5 dB，由光照漂移与传感器噪声决定；σ=1.5 px
（约对应 RTK 固定解+云台稳定量级）时损失约 3.8 dB。结论：本方案的精度
投资应优先投向位姿（RTK、云台、时间同步），其次才是融合策略。

分辨率探针：1920×1080 帧在未优化 numpy 下单帧约 1.10 s，说明全分辨率
机载部署必须使用 GPU 核或先降采样至预览分辨率、落地后再全分辨率重镶嵌
的双层策略。解析预算模型（估计值）给出四档设备在 320×240 预览帧下的
延迟量级与镶嵌状态内存（1024×768 画布 float32 约 12.6 MB），均远低于
各档内存上限；瓶颈在固定开销与 I/O 而非投影 FLOPs。

## 5 讨论

### 5.1 位姿误差为何主导：机理

扫描结果呈现清晰的剂量—反应关系：σ 从 0 增至 1.5 px，PSNR 已损失
3.79 dB；再增至 6 px，总损失 6.68 dB，而覆盖率仅从 99.84% 微降至
99.11%。机理上，位姿平移误差把同一地物在不同帧中投影到画布的不同位置，
羽化融合只能把错位平均成模糊与重影，无法恢复真值；误差量级与场景纹理
尺度可比时（本合成场景含细粒度斑点纹理），像素级 PSNR 对错位极敏感。
接缝 MAE 随 σ 单调上升（6.57→12.95）是同一机理在帧间一致性上的投影：
新帧与已有镶嵌在重叠区的差异，本质就是两帧位姿误差之差在影像上的显影。
反之，光照漂移与传感器噪声决定 σ=0 时的上限（29.52 dB），属于辐射
误差，可由增益补偿与多帧平均压低；几何错位则不能靠融合策略消除。
这与直接地理参考的实测文献一致：RTK 级位姿的水平精度可比肩 GCP 方案，
低成本 GNSS/IMU 则误差陡增 [12–14]。工程含义是预算排序明确——先投
RTK、云台稳定与相机—GNSS 时间同步，再考虑融合改进；当 σ 被压到
1 px 量级以下后，视觉位姿精化（以镶嵌图为参考做帧间配准修正）的
边际收益才值得其延迟与复杂度代价，本文的扫描表即为该决策的量化基线。

### 5.2 全分辨率双层策略

1920×1080 帧在未优化 numpy 下单帧约 1.10 s，是 320×240 参考帧
24.4 ms 的约 45 倍，与像素数比（27 倍）同量级并叠加内存带宽效应。
机载全分辨率逐帧镶嵌因此需要 GPU 核实现（逆投影是 embarrassingly
parallel 的逐像素映射，天然适配），或采用双层策略：飞行中以预览
分辨率（320×240 量级）增量镶嵌供实时判读，原始全分辨率影像与位姿
日志落盘，落地后以同一增量算法（或完整 SfM 管线）重镶嵌出精修图。
双层策略的关键优势是两层共用位姿与画布坐标系，预览图上标注的目标
位置可无损映射到精修图；代价是预览层 GSD 粗糙，小目标判读受限。
解析预算显示预览层在四档设备上均远离算力瓶颈（估计延迟 1.5–1.9 ms，
固定开销主导），真正的部署风险在 I/O、解码与散热，而非投影计算本身。

### 5.3 与 SfM 全流程的对比定位

与 Pix4D/Metashape/OpenDroneMap 及 COLMAP [8] 代表的 SfM 全流程相比，
本方案在精度维度全面让步：无特征匹配意味着无相对定向精化，无光束法
平差意味着位姿误差不被多视约束摊薄，无 DSM 意味着地形起伏位移不纠正。
换得的是三项 SfM 批处理管线结构上给不了的性质：（1）任意时刻可读的
中间产品（覆盖率随帧单调增长，飞行中即可判读）；（2）与帧数无关的
O(画布) 内存与只依赖足迹像素数的确定性单帧延迟；（3）无视觉漂移累积，
绝对定位误差被位姿误差本身封顶而非随序列增长——这正是特征驱动增量
镶嵌 [9–11] 的已知软肋。两者并非替代关系：合理的系统形态是本文方案
作飞行中的实时层，SfM 全流程作落地后的精修层，实时层的位姿日志与
覆盖图同时为精修层提供初值与完整性检查。适用边界亦须明言：GNSS
拒止、高差大、弱位姿（消费级 GPS 单点定位）场景下本方案精度不可接受，
应改走视觉路线。

## 6 局限

（1）平地正射假设：无 DEM 起伏位移纠正，高差大区域将产生系统性错位；
（2）无镜头畸变与卷帘快门模型；（3）位姿被信任，无视觉精化，GNSS 拒止
环境不适用；（4）评估基于合成场景，真实地物纹理、阴影与植被摆动未建模，
结论外推须以真实架次验证；（5）边缘预算为解析估计，未上机实测。

## 7 结论

位姿投影增量镶嵌以可量化的精度代价换取飞行中实时可读的正射影像：
确定性单帧延迟、O(画布) 内存、覆盖率单调增长。位姿质量是主导误差源，
这一标定为后续引入轻量视觉位姿精化提供了明确基线与收益预期。代码、合成
评估协议与全部实测日志随文开源（AGPL-3.0）。

## 参考文献

[1] Colomina, I., Molina, P. Unmanned aerial systems for photogrammetry and
remote sensing: A review. ISPRS Journal of Photogrammetry and Remote
Sensing, 2014, 92: 79–97. DOI: 10.1016/j.isprsjprs.2014.02.013.

[2] Nex, F., Remondino, F. UAV for 3D mapping applications: A review.
Applied Geomatics, 2014, 6(1): 1–15. DOI: 10.1007/s12518-013-0120-x.

[3] Lowe, D. G. Distinctive image features from scale-invariant keypoints.
International Journal of Computer Vision, 2004, 60(2): 91–110.
DOI: 10.1023/B:VISI.0000029664.99615.94.

[4] Rublee, E., Rabaud, V., Konolige, K., Bradski, G. ORB: An efficient
alternative to SIFT or SURF. Proc. IEEE International Conference on
Computer Vision (ICCV), 2011: 2564–2571.

[5] Brown, M., Lowe, D. G. Automatic panoramic image stitching using
invariant features. International Journal of Computer Vision, 2007,
74(1): 59–73. DOI: 10.1007/s11263-006-0002-3.

[6] Szeliski, R. Image alignment and stitching: A tutorial. Foundations
and Trends in Computer Graphics and Vision, 2006, 2(1): 1–104.
DOI: 10.1561/0600000009.

[7] Burt, P. J., Adelson, E. H. A multiresolution spline with application
to image mosaics. ACM Transactions on Graphics, 1983, 2(4): 217–236.
DOI: 10.1145/245.247.

[8] Schönberger, J. L., Frahm, J.-M. Structure-from-motion revisited.
Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR),
2016: 4104–4113. DOI: 10.1109/CVPR.2016.445.

[9] Avola, D., Foresti, G. L., Martinel, N., Micheloni, C., Pannone, D.,
Piciarelli, C. Real-time incremental and geo-referenced mosaicking by
small-scale UAVs. Proc. International Conference on Image Analysis and
Processing (ICIAP), LNCS 10484, Springer, 2017: 694–705.
DOI: 10.1007/978-3-319-68560-1_62.

[10] Portakal, S. M. Real time incremental image mosaicking without use
of any camera parameter. arXiv:2212.02302, 2022.

[11] Hwang, S.-Y., Oh, S., Lee, J.-C., Lee, S.-S., Ha, C. Real-time 2D
orthomosaic mapping from UAV video via feature-based image registration.
Applied Sciences, 2026, 16(4): 2133. DOI: 10.3390/app16042133.

[12] Eling, C., Wieland, M., Hess, C., Klingbeil, L., Kuhlmann, H.
Development and evaluation of a UAV based mapping system for remote
sensing and surveying applications. ISPRS Archives, 2015, XL-1/W4:
233–237. DOI: 10.5194/isprsarchives-XL-1-W4-233-2015.

[13] Hugenholtz, C., Brown, O., Walker, J., Barchyn, T., Nesbit, P.,
Kucharczyk, M., Myshak, S. Spatial accuracy of UAV-derived orthoimagery
and topography: Comparing photogrammetric models processed with direct
geo-referencing and ground control points. Geomatica, 2016.
DOI: 10.5623/cig2016-102.

[14] Essel, B., et al. Initial study assessing the suitability of drones
with low-cost GNSS and IMU for mapping over featureless terrain using
direct georeferencing. ISPRS Archives, 2022, XLIII-B2-2022: 37–.
DOI: 10.5194/isprs-archives-XLIII-B2-2022-37-2022.

[15] Satyanarayanan, M. The emergence of edge computing. Computer, 2017,
50(1): 30–39. DOI: 10.1109/MC.2017.9.

[16] OpenDroneMap 项目文档与管线说明. https://www.opendronemap.org

[17] NVIDIA Jetson Orin 系列产品规格（算力/内存档位来源）.
https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/

【投稿前待办：作者通讯方式、真实架次验证（若有）、图表由 results/ 数据生成】
