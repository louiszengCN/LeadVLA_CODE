<div align="center">

<h1>LeadVLA: Learning Follower-Aware<br>Route Execution for Robot Leading</h1>

<p>
Tianle&nbsp;Zeng<sup>1</sup> · Hanjing&nbsp;Ye<sup>2</sup> · Bingyi&nbsp;Xia<sup>1</sup> · Yuchen&nbsp;Zhou<sup>2</sup><br>
Zibo&nbsp;Zhang<sup>3</sup> · Yufei&nbsp;Huang<sup>2,3</sup> · Yonggen&nbsp;Ling<sup>2,3</sup> · Hong&nbsp;Zhang<sup>1</sup>
</p>

<p><sup>1</sup> Southern University of Science and Technology<br>
<sup>2</sup> Tencent Robotics X &nbsp; · &nbsp; <sup>3</sup> Futian Laboratory</p>

<h3 align="center">ICLR 2027</h3>

<p>
<a href="https://arxiv.org/abs/2611.30149"><picture><source media="(max-width: 640px)" srcset="https://img.shields.io/badge/Paper-962940?style=flat-square"><img src="https://img.shields.io/badge/Paper-962940?style=for-the-badge" alt="Paper on arXiv, 2611.30149"></picture></a>
<a href="https://louiszengcn.github.io/LeadVLA_PAGE/"><picture><source media="(max-width: 640px)" srcset="https://img.shields.io/badge/Project-176B63?style=flat-square"><img src="https://img.shields.io/badge/Project_Page-176B63?style=for-the-badge" alt="Project page"></picture></a>
<a href="https://louiszengcn.github.io/LeadVLA_PAGE/#teaser"><picture><source media="(max-width: 640px)" srcset="https://img.shields.io/badge/Video-365C96?style=flat-square"><img src="https://img.shields.io/badge/Video-365C96?style=for-the-badge" alt="Watch the video"></picture></a>
<a href="https://huggingface.co/tianlezeng/LeadVLA"><picture><source media="(max-width: 640px)" srcset="https://img.shields.io/badge/LeadVLA_CKPT-202733?style=flat-square"><img src="https://img.shields.io/badge/LeadVLA_CKPT-202733?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E" alt="Hugging Face · LeadVLA CKPT"></picture></a>
<a href="https://huggingface.co/datasets/tianlezeng/LeadInfra"><picture><source media="(max-width: 640px)" srcset="https://img.shields.io/badge/LeadInfra-202733?style=flat-square"><img src="https://img.shields.io/badge/LeadInfra-202733?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E" alt="Hugging Face · LeadInfra simulator and scenarios"></picture></a>
</p>

<p><a href="AGENTS.md"><img src="assets/images/agent-zh.svg" width="396" alt="用 Agent 快速开始，打开 AGENTS.md"></a></p>

<p><a href="README.md">English</a> · <b>简体中文</b> &nbsp; | &nbsp; <a href="QUICKSTART.md">安装指南</a> · <a href="https://louiszengcn.github.io/LeadVLA_PAGE/#citation">引用</a></p>

<p><a href="https://louiszengcn.github.io/LeadVLA_PAGE/#real-world"><img src="assets/images/coffee.gif" width="640" alt="人形机器人在咖啡店引领顾客前往座位"></a></p>

<p><em>从咖啡柜台到座位 · <a href="https://louiszengcn.github.io/LeadVLA_PAGE/#real-world">观看完整实机演示</a></em></p>

</div>

## LeadVLA

LeadVLA 让机器人沿规划路线为指定的人带路。它通过前视相机观察路况，通过后视相机判断跟随者是否掉队，决定何时放慢脚步、停下等待或继续前进。

<p align="center"><a href="https://louiszengcn.github.io/LeadVLA_PAGE/#method"><img src="assets/images/method.webp" width="100%" alt="LeadVLA 根据前后视图和指令预测步速与局部轨迹修正"></a></p>

[推理教程](QUICKSTART.md#inference) · [训练教程](TRAINING.md) · [基座模型](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [T1 权重下载](https://huggingface.co/tianlezeng/LeadVLA)

## LeadInfra

LeadInfra 基于 Unreal Engine 4（UE4）和 CARLA 构建机器人引领场景。你可以设置路线、行人行为和障碍物，采集前后视角同步的图像、轨迹和跟随者状态标签。

<p align="center"><a href="https://louiszengcn.github.io/LeadVLA_PAGE/#leadinfra"><img src="assets/images/leadinfra-assets.webp" width="100%" alt="LeadInfra 中的街道、人物、机器人和静态障碍物"></a></p>

[仿真包与客户端](https://huggingface.co/datasets/tianlezeng/LeadInfra) · [采集教程](QUICKSTART.md#leadinfra-collection) · [安装与校验](RUNTIME.md#install) · [交互演示](https://louiszengcn.github.io/LeadVLA_PAGE/#leadinfra)

## LeadBench

LeadBench 用 41 条路线上的 108 个闭环场景，评估机器人能否在不同干扰下认准跟随者、保持队形并一起抵达终点。场景和路线已随仓库提供，检查文件无需 GPU 或仿真器。

<p align="center"><a href="https://louiszengcn.github.io/LeadVLA_PAGE/#leadbench"><img src="assets/images/benchmark.webp" width="100%" alt="Core、Easy 和 Constrained 三种条件下的单人和多人引领场景"></a></p>

[评测场景](leadbench/suites/leadbench_108) · [场景检查](AGENTS.md#start-here) · [评测教程](QUICKSTART.md#leadbench) · [场景演示](https://louiszengcn.github.io/LeadVLA_PAGE/#leadbench)
