# shuli

一个本地运行的 SVG 绘图小模型。它基于 [Pythia 14M](https://huggingface.co/EleutherAI/pythia-14m) 微调，用中文对话生成鹈鹕骑自行车、鳄鱼骑自行车和奶龙大笑三种动画。每次绘图会保存一个内嵌 SVG 的独立 HTML 文件。

## 快速启动

如果在 Windows 上已经配好默认安装位置的 Anaconda `shuli` 环境，双击 `start.bat` 即可。也可以进入项目目录，用当前 Python 环境安装依赖并启动。

```powershell
python -m pip install "torch==2.11.0" "transformers==4.57.6"
python bike.py chat
```

终端中可以直接输入完整请求。

> 帮我用 SVG 画一个鹈鹕骑自行车的单 HTML 文件

生成的文件保存在 `output/`，可以直接用浏览器打开。输入 `退出` 结束对话。

## 目录说明

- `shuli/` 保存训练好的模型、分词器和配置。绘图权重约 3.73 MB，另有约 69 KB 的中文指令识别权重。
- `pretrained/` 保存绘图训练用的基础模型和分词器。
- `output/` 是生成的 HTML 文件的保存位置。

## 上传到 GitHub

如果要发布可下载运行的版本，把下面的文件放在仓库根目录，并保留内层 `shuli/` 的目录结构。

```text
README.md
bike.py
dialogue.py
start.bat
shuli/            # 成品模型的完整目录
```

`.venv/`、`__pycache__/`、`.model-before-nailong/`、`pretrained/` 和 `output/` 可以留在本机。基础权重文件约 28 MB，超过 GitHub 网页上传的单文件 25 MiB 上限。 [GitHub 上传说明](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository?platform=windows)

公开成品模型和示例前，请确认三份训练动画的分发授权，因为模型能原样复现它们。基础模型 Pythia 14M 使用 Apache-2.0，发布微调权重时随附上游许可证并注明改动。 [Pythia 模型卡](https://huggingface.co/EleutherAI/pythia-14m) · [Apache 2.0 许可证](https://www.apache.org/licenses/LICENSE-2.0)
