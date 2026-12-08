# AGI

`shuli` 是一个在笔记本上训练的 SVG 绘图小模型，可以画鹈鹕骑自行车、鳄鱼骑自行车和奶龙大笑。基础模型是 [Pythia 14M](https://huggingface.co/EleutherAI/pythia-14m)。

## 运行

```bash
python -m pip install "torch==2.11.0" "transformers==4.57.6"
python bike.py chat
```

启动后可以输入一句绘图请求。

> 帮我用 SVG 画一个鹈鹕骑自行车的单 HTML 文件

生成的 HTML 自带 SVG 动画，保存在 `output/`。
