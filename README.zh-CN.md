# RoundoffLab：量化误差，不只看权重

[候选发现／验证演示](https://gedouluhui.github.io/roundoff-lab/study/) · [English](README.md) · [完整数值契约](docs/DESIGN.md)

输入权重矩阵 `W[输出通道, 输入通道]` 和代表性输入 `X[样本, 输入通道]`，分别比较量化后的权重误差与 `X @ W.T` 输出误差。生成一个可离线打开、切换策略、检查通道及导出 JSON 的 HTML 报告。

只需要 CPU 和 NumPy，不需要 GPU、模型下载、API 密钥、服务器或模型格式转换。它是单层诊断工具，不是部署量化器，不宣称加速、节约真实显存或改善模型准确率。

## 本分支新增：0.2 alpha 候选验证与真实量化器工作流

0.2.0a3新增冻结候选验证；顶部在线演示现已使用schema-2研究报告渲染器，可在当前源码中本地复现。旧`analyze`／`demo`命令和schema-1数据继续兼容。

新增`study`直接接受外部工具**已经反量化**的浮点权重文件，不二次量化，不从名称猜测GPTQ/AWQ身份、位数、尺度数或裁剪数量。W与候选必须采用同一个`[输出通道,输入通道]`坐标顺序；同形状不证明语义对齐。

```sh
python -m pip install .
python examples/build_study.py --out candidate-study
```

打开`candidate-study/index.html`。例子先在discovery输入选定候选，再检查validation输入，切换报告视图不改既定选择。数据与两份导出候选均由RoundoffLab合成产生，不冒充第三方模型结果。

自己的候选清单`candidates.json`形如`{"a":"exports/a.npy","b":"exports/b.npy"}`；相对路径从清单目录解析：

```sh
python -m roundofflab study --weights weights.npy --discovery discovery.npy --validation validation.npy --candidates candidates.json --bootstrap-samples 1000 --out result
```

默认依据discovery的`propagated_mse`选择；`--selected external:a`可保持此前已选定的候选。validation不参与选择；不同文件／指纹不证明独立采样，反复看validation再改参数属于数据复用。数值完全相同的两组输入会另给复用警告，没警告也不是无泄漏证明。

每个候选在每个队列中还报告观测误差与传播MSE的95%百分位bootstrap置信区间：固定种子**1729**，默认**1,000次按输入行重采样**，次数明确写入JSON和HTML；`--bootstrap-samples`只改变重采样次数。队列少于两行时返回`insufficient_samples`和空区间，不编造确定性。区间仅作描述，绝不参与选择、改选或排名。报告还按数值精确匹配统计共有行次数，并在部分重叠时警告；该检查不能识别变换后的近重复，也不能证明独立性。

新报告分别列出“两次float64前向相减的观测误差”和“直接计算`X @ (Wq-W).T`的传播误差”。例如`W=[[1,.1]]`、`Wq=[[1,0]]`、`X=[[1e16,1]]`，前者可能为零，后者MSE仍为0.01。工具不再将这种舍入掩蔽视作没有影响，但两者都不代表任意精度真值或部署内核表现。

新工作流按固定逐行矩阵向量运算和固定顺序累积，`--batch-rows`只改变临时输出批量，不改变归约路径；这是以吞吐换取批次选型稳定性的参考实现，不宣称更快。最坏样本给出零基行／通道坐标，不嵌入原始激活。

若已经安装PyTorch，运行`python examples/pytorch_export.py --out torch-example`可验证真实`dequantize()`导出，并对照故意漏掉zero point的错误。样本仍为合成数据，不是预训练模型跑分。PyTorch不是运行依赖，不会自动安装。完整契约见[候选验证说明](docs/VALIDATION_STUDY.md)。

### 真实第三方仅权重量化器研究

可选示例[`quantizer_study.py`](examples/quantizer_study.py)不再使用RoundoffLab伪造的候选，而是用固定版本**Optimum Quanto 0.2.7**，对一个本地随机初始化的微型PyTorch模型中唯一的选定层`nn.Linear(8, 4)`（`projection`）做真实qint8仅权重量化。示例不下载模型或检查点、不训练、不使用数据集，也不评估任务。

```sh
python -m pip install -r examples/requirements-quanto.txt
python -m pip install .
python examples/quantizer_study.py --out quanto-study
```

前8个生成样本作为校准／discovery批次，后8个为互不重叠的留出／validation批次，绝不交给量化器。校准前向在Quanto的`Calibration`上下文中执行；但qint8仅权重量化的尺度来自权重，未启用量化激活。脚本导出原始权重与**Quanto真实反量化权重**，再将后者作为唯一外部候选调用`study()`。偏置和其他层不属于该单层矩阵测量。

`report.json`与`index.html`保存比较结果；`study.json`记录模型／状态标识、选定层名称／类型／形状、包与框架版本、参考／候选／队列SHA-256指纹、源行索引以及“仅一个Linear被量化”的检查。仓库中的[脱敏报告](docs/quantizer-study/report.json)、[来源记录](docs/quantizer-study/study.json)和[离线HTML](docs/quantizer-study/index.html)不含原始张量或本机路径。结果只描述这个微型模型的矩阵贡献，**不宣称任务准确率、困惑度、部署速度或预训练模型质量**。缺少Torch／Quanto时可选测试显式跳过；CI使用固定CPU依赖单独运行。

## 安装与演示

建议先激活自己的 Python 3.10+ 虚拟环境：

```sh
git clone https://github.com/gedouluhui/roundoff-lab.git
cd roundoff-lab
python -m pip install .
python -m roundofflab demo --out demo-quiet
python -m roundofflab demo --scenario active-outlier --out demo-active
```

分别打开输出目录里的 `report.html`。两个演示使用同一份合成权重，只改变异常大权重所在输入方向是否被激活；这是刻意构造的数值反例，不是实际模型跑分。报告同时给出权重 MSE、输出 MSE、相对输出 L2、逐通道误差及聚合热力图，不把两种不同单位的 MSE 直接比较大小。

## 分析自己的矩阵

将单层的权重与输入分别保存为有限、非空的二维 float32/float64 `.npy` 文件：

```sh
python -m roundofflab analyze --weights weights.npy --inputs inputs.npy --out result
```

输入通道数必须相同；工具比较无偏置线性贡献，不自动加偏置、不量化激活。`.npy` 只读映射并禁用 pickle，不导入或执行模型代码。

默认比较整张量、逐输出通道、行内分组等策略；可用 `--configs policies.json` 提供显式策略列表，格式见英文 README。支持 2–8 位、对称窄范围编码，4 位为 `[-7, 7]`，舍入为 ties-to-even。百分位阈值从权重计算，不是从输入做校准或自动寻优。

文件默认不覆盖；换输出目录，或明确使用 `--force`。不要并发写同一目录。写入前暂存全部新文件并备份旧文件，常规失败会回滚；回滚失败则保留备份并提示位置。发布依赖文件系统硬链接支持，不保证进程中断或断电时的多文件事务；中断后换新目录重做。默认不包含原始矩阵的报告仍可能泄露统计信息，分享前需自行检查。

## 如何理解结果

权重误差较低，不等于给定输入下输出误差较低；单层输出误差较低，也不等于全模型准确率更高。更换输入分布后，结论可能改变。报告的排名反转来自实际计算，平分不算反转，没有“普遍最优策略”。输出参考范数为零时，相对 L2 显示 undefined，而不是冒充零误差百分比。

图像最多聚合为 24×64 个 tile；它展示平均绝对权重误差，不是每一个权重，更不是因果归因。工具不估算部署成本，不提供压缩权重或 GPU kernel。它不会替代 ONNX Runtime、LiteRT 的完整模型量化调试，也不声称发明了输出感知量化。

默认限制权重与输入合计 400 万元素、输出 400 万元素、24 个策略与 4096 个输出通道。元素限制可以通过参数调整，但不是峰值内存或运行时保证。大层请用小型代表性切片，再用独立留出输入验证结论。

## 验证与贡献

```sh
python -m unittest discover -s tests -v
```

测试包含手算舍入、独立标量参考、尾组、零阈值、各向同性输入对照、真实 CLI 往返、覆盖保护与脚本注入字符串。示例在同一环境中重复生成必须**逐字节相同**；仓库中的跨版本产物改用`scripts/artifact_compat.py`做语义比较：对象键及顺序、长度、标量类型、标签和HTML非数字字节必须完全一致，有限浮点数只允许`rtol=1e-12`、`atol=1e-15`以内的末位差异，并且只规范化真实的`numpy_version`来源字段。单ULP回归测试防止比较器退化为原始字节比较。命名变异只在临时源码副本中运行。可选JavaScript算术回归需要Node.js，否则明确跳过。真实量化器集成需要额外固定依赖，在纯NumPy测试环境中跳过。这些测试只证明所列用例，不证明任意模型正确性。CI覆盖Linux和Windows，并对`v*`标签运行；请查看真实回执，不要假定所有平台已通过。

欢迎提交能公开的小矩阵反例、清晰的错误提示改进及带独立参考的新策略。请勿在 Issue 上传私有权重、敏感输入或密钥。项目使用 MIT 许可证，开发过程有 AI 辅助。

## 快速开始与支持状态

### 问题
在提供的矩阵上同时按权重误差和观测/传播输出误差比较仅权重量化策略。

### 安装
```sh
python -m pip install .
```

### 成功命令
```sh
python -m roundofflab demo --out demo-quiet
```
预期：合成 quiet-outlier 分析写出确定性离线报告；退出码 0。

### 故意失败命令
```sh
python -m roundofflab analyze --weights missing.npy --inputs missing.npy --out invalid-report
```
预期：缺失矩阵被拒绝，退出码 2，且不发布报告。

### 证据与覆盖边界
证据包括手算平局、独立标量量化 oracle、零/尾组、独立输出算术、各向同性排序对照、真实 CLI 往返、覆盖保护和惰性注入字符串、命名变异、同环境字节确定性、带末位回归的严格跨版本语义产物比较，以及可选真实固定版本Quanto导出。测量是单层 float64 诊断，不是部署 kernel 或模型准确率结果。

### 支持状态
版本 0.2.0a3 是 alpha，支持 Python 3.10+ 和 NumPy。文档使用 GitHub Release 资产；这不是 PyPI 安装说明。维护为尽力而为，不提供 SLA。

### 限制
该工具不加载检查点、不转换模型、不量化激活、不支持非对称零点或 GPTQ/AWQ、不测量 GPU kernel，也不评估任务准确率。元素保护不是峰值 RSS 或运行时保证，BLAS/平台差异可能影响最终位。
