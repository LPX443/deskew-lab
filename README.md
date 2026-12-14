# Deskew Lab · 文档图像纠偏与质量评测

**同一个纠偏算法，为什么能处理一整页文字，却会把票据上的斜线当成正文？**

[**在线对照演示**](https://lpx443.github.io/deskew-lab/) · [下载交互对照页](https://github.com/LPX443/deskew-lab/raw/refs/heads/main/docs/demo.html) · [常规测试明细](results/test/cases.csv) · [压力测试明细](results/stress/cases.csv) · [复核结果](results/quality.json)

A CPU document deskew pipeline with reproducible synthetic benchmarks, failure analysis and a manual review path. Python · NumPy · OpenCV

![纯文本样本校正前后对照，输入角度为负 8.5 度](docs/text.png)

## 试用

在 Python 3.11 或 3.12 环境中运行。无需模型权重或网络服务。下载 [演示文件](docs/demo.html) 后可直接在浏览器中切换 7 组样例，无需安装 Python。

```bash
git clone https://github.com/LPX443/deskew-lab.git
cd deskew-lab
python -m pip install -r requirements.txt
python -m unittest discover -v
python gallery.py
```

用自己的 JPG、PNG、BMP 或同一目录下的图片批量测试。输出目录必须是新目录，保留原件。请使用有权处理的本机文件，避免提交私人图像和包含文件名的报告。

```bash
python deskew.py scans --out output/run-01
```

输出 PNG 和 `report.json`。每张图的记录包括校正角、候选线段数、主方向附近的线段长度占比和处理决策。标为 `review` 的图片保留原方向，`error` 表示文件处理失败。

## 两种角度估计方法

- [基线](baseline.py)使用 Canny 与标准霍夫直线，按直线法向角求中位数。固定投票阈值容易遗漏短票据上的结构。
- [改进方案](candidate.py)先自适应二值化，再用概率霍夫变换找线段。将水平、垂直方向折叠到同一个角度区间，保留 ±20° 内的候选，按线段长度计算加权中位数。
- [批处理](deskew.py)对证据不足的图片保留原图。候选少于 5 条、灰度跨度低于 18，或主方向 ±1.5° 内长度占比不足 48% 时转人工复核。这些都是看过压力样本后设计的启发式条件，尚未在独立真实扫描件上校准。

## 实验结果

程序根据已知输入旋转角生成样本。残差为 **|输入旋转角 + 建议校正角|**，不超过 1° 计为通过。下表先比较两个角度估计器，未启用复核。所有图像由固定种子的程序生成，旋转角范围和干扰模式有限。

| 数据组 | 基线通过 | 改进后通过 | 基线平均绝对误差 | 改进后平均绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| [开发组](results/dev/summary.json) | 45/90 | 90/90 | 3.2222° | 0.0940° |
| [常规测试](results/test/summary.json) | 167/325 | 325/325 | 3.6292° | 0.0767° |
| [压力测试](results/stress/summary.json) | 12/84 | 8/84 | 5.4286° | 6.8221° |

常规测试涵盖表格、票据、纯文本、低对比度和斜线干扰五种合成版面。每类有 5 个版面种子，每个版面旋转 13 个角度。开发组与测试组种子分离，但共享生成器。上述结果不能外推到真实扫描件，也没有测量 OCR 识别率。

### 失败样本比平均误差更能解释限制

![斜线干扰导致方向估计错误，系统保留原图并提示人工复核](docs/review.png)

压力组包含极低对比度、稀疏短文本和少量文字叠加一条长斜线。稀疏文本难以形成足够的候选，单条长斜线又可能主导加权中位数。图中真实转角是 6°，算法建议旋转约 −15.23°，直接应用会留下约 9.23° 的偏差。

| 启用复核 | 自动处理 | 自动处理且通过 | 自动处理但失败 | 保留原图待复核 |
| --- | ---: | ---: | ---: | ---: |
| 常规测试 | 309 | 309 | 0 | 16 |
| 压力测试 | 1 | 0 | 1 | 83 |

复核规则在常规测试中多拦了 16 张本可以校正的图，在压力测试中仍放过 1 张错误样本。待复核图片不计作成功。下一步值得验证的是在独立扫描件上增加文字行方向估计，并比较不同复核阈值下的覆盖率与误校正率。

## 复现实验

```bash
python evaluate.py --split dev
python evaluate.py --split test
python stress.py
python quality.py
python gallery.py
```

[常规样本生成器](samples.py)和[压力样本生成器](stress.py)会在内存中生成图像。逐样本角度、残差与通过标记写入 `results/`，离线对照页写入 `docs/demo.html`。不同 OpenCV 版本和 CPU 可能产生细小差异。此实现面向近水平的平面文档，未处理透视、页面弯曲或 90° 朝向识别。
