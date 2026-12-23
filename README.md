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

<p><a href="AGENTS.md"><img src="assets/images/agent.svg" width="396" alt="Get started with an agent · Open AGENTS.md"></a></p>

<p><b>English</b> · <a href="README_CN.md">简体中文</a> &nbsp; | &nbsp; <a href="QUICKSTART.md">Setup</a> · <a href="https://louiszengcn.github.io/LeadVLA_PAGE/#citation">BibTeX</a></p>

<p><a href="https://louiszengcn.github.io/LeadVLA_PAGE/#real-world"><img src="assets/images/coffee.gif" width="640" alt="A humanoid robot guides a customer through a coffee shop"></a></p>

<p><em>From the coffee counter to a seat · <a href="https://louiszengcn.github.io/LeadVLA_PAGE/#real-world">Watch the full run</a></em></p>

</div>

## LeadVLA

LeadVLA guides a designated person along a planned route. The robot watches the path ahead and the person behind it to decide when to slow down, wait or resume.

<p align="center"><a href="https://louiszengcn.github.io/LeadVLA_PAGE/#method"><img src="assets/images/method.webp" width="100%" alt="LeadVLA uses front and rear views and a language instruction to predict pace and local route adjustments"></a></p>

[Inference](QUICKSTART.md#inference) · [Training](TRAINING.md) · [Base model](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [T1 weights](https://huggingface.co/tianlezeng/LeadVLA)

## LeadInfra

LeadInfra uses Unreal Engine 4 (UE4) and CARLA to build robot-leading scenarios. Choose a route, vary pedestrian behavior and obstacles, and record synchronized camera views, trajectories and follower labels.

<p align="center"><a href="https://louiszengcn.github.io/LeadVLA_PAGE/#leadinfra"><img src="assets/images/leadinfra-assets.webp" width="100%" alt="LeadInfra environments, pedestrians, robot platforms and street obstacles"></a></p>

[Simulator and wheel](https://huggingface.co/datasets/tianlezeng/LeadInfra) · [Recording guide](QUICKSTART.md#leadinfra-collection) · [Installation](RUNTIME.md#install) · [Interactive demos](https://louiszengcn.github.io/LeadVLA_PAGE/#leadinfra)

## LeadBench

LeadBench tests whether the robot responds to the right person, maintains formation and reaches the destination with them. The repository includes 108 closed-loop scenarios across 41 routes. You can verify the suite without a GPU or simulator.

<p align="center"><a href="https://louiszengcn.github.io/LeadVLA_PAGE/#leadbench"><img src="assets/images/benchmark.webp" width="100%" alt="Single and multi-person scenarios in Core, Easy and Constrained conditions"></a></p>

[Scenarios](leadbench/suites/leadbench_108) · [Verify the suite](AGENTS.md#start-here) · [Evaluation guide](QUICKSTART.md#leadbench) · [Scenario videos](https://louiszengcn.github.io/LeadVLA_PAGE/#leadbench)
