<!-- Copyright (c) 2026-2027 zh -->
<!--
内容：S-Dog V2.01 机器人资产的来源、许可与本仓库的修改清单。

来源
    本地 ROS 包 `/home/zero/Documents/sdog_rl_lab/assets/sdog`，包名
    `S-DOG-V2.01-URDF V1.0 20251117`（version 1.0.0）。本仓库只取 `sdog2.xml`
    与其引用的 17 个 OBJ 网格；未引入 STL、URDF、launch、scene XML 与地形贴图。
    源 `package.xml` 声明许可为 BSD；作者字段为 TODO，未能追溯到具体权利人。

引入文件
    xmls/sdog.xml             由 sdog2.xml 改写
    xmls/meshes/*.obj         17 个 OBJ，与源文件逐字节相同
    sdog_reference.py         按 go2_reference.py 的结构装配 mjlab EntityCfg

相对源模型的修改
    1. 根标签 model="sdog"，meshdir="meshes"；
    2. base_link 改名 base；四条腿的书写顺序调整为 FL/FR/RL/RR，以匹配任务关节顺序；
    3. 视觉几何命名 <LEG>_<part>_visual、碰撞几何命名 <LEG>_<part>_collision，
       取消源文件将同一网格复制成 _vis/_col 两份的写法；
    4. 足端碰撞由足网格改为半径 0.018 m 的球体，其余部件保留源凸包网格；
    5. 增加四个足端 site（FL/FR/RL/RR）与 imu site，增加 gyro/velocimeter/
       accelerometer/framezaxis/subtreeangmom 传感器（任务的根角动量依赖后者）；
    6. 删除源 12 个 motor 执行器，改由 mjlab BuiltinPositionActuatorCfg 生成；
    7. 碰撞掩码由 sdog_reference.py 的 CollisionCfg 统一设置：腿部几何只与地形
       碰撞，沿用源模型 contype=2/conaffinity=1 关闭自碰撞的设定。
    8. 惯量、body pos/quat、关节 axis/range/damping/armature/frictionloss 与源模型
       逐项一致；关节零位保持 qpos0=0。
-->
