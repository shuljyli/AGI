"""Train a small Chinese instruction head on shuli's frozen decoder."""

import hashlib
import json
import unicodedata

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn.utils.rnn import pad_sequence


HEAD_FILE = "dialogue.safetensors"
ALL = "__all__"
HELP = "__help__"

SUBJECTS = {
    "鳄鱼骑车": (
        "鳄鱼", "鳄鱼骑自行车", "骑单车的小鳄鱼", "一条鳄鱼在骑车",
        "骑自行车的鳄鱼", "鳄鱼蹬着脚踏车", "一条在骑自行车的鳄鱼",
    ),
    "鹈鹕骑车": (
        "鹈鹕", "鹈鹕骑自行车", "海边骑车的鹈鹕", "骑单车的鹈鹕",
        "鹈鹕蹬着脚踏车", "在木栈道上骑自行车的鹈鹕", "一只在骑自行车的鹈鹕",
    ),
    "奶龙大笑": (
        "奶龙", "奶龙哈哈大笑", "捧腹笑的奶龙", "奶龙捂着肚子笑",
        "奶龙笑弯腰", "笑得停不下来的奶龙",
    ),
}
REQUESTS = (
    "{}",
    "帮我画{}。",
    "请用 SVG 画{}，并把整个动画放在一个 HTML 文件里。",
    "麻烦帮我做一份{}的单文件网页。",
    "可以把{}画成一段动画吗？我要能直接打开的 HTML。",
    "用svg画{}，给我一个自包含的html。",
    "我想要{}的插图，SVG 放网页里。",
    "再给我生成一个{}吧，保存成 html 文件。",
    "请生成{}，就用一份 HTML。",
    "现在做一个{}可以吗？",
    "给我做个{}，浏览器能播放的。",
    "放在一个网页里画{}，动画也要嵌进去。",
    "请给我一页展示{}的网页，SVG 和动画代码直接写在一起。",
    "单 HTML 文件，里面画的是{}。",
    "把{}做成一个可以直接打开的网页，画和动画都放在里面。",
)
OTHER_SUBJECTS = (
    "骑自行车的猫", "游泳的小鸭", "一朵向日葵", "跑步的小狗",
    "一辆自行车", "跳舞的企鹅", "飞翔的小鸟", "黄色机器人",
)
ALL_REQUESTS = (
    "三个", "三张", "全部", "all", "三个都要", "把三张一起生成",
    "请输出三个 SVG", "请生成全部 HTML 文件", "三幅动画都画一下",
    "三张 SVG 都各自放到一个 HTML 文件里", "把鹈鹕、鳄鱼和奶龙三幅都生成",
)
HELP_REQUESTS = (
    "你好", "你好啊", "你好，请问你可以做些什么", "你好呀，你会画什么图",
    "你是谁", "你叫什么", "你会画什么", "你能画哪些图", "您好，可以介绍一下吗",
    "现在能做什么", "你能帮我做什么", "请问你会哪些画法", "谢谢", "谢谢你",
    "今天的天气如何", "讲个笑话", "帮我写一首诗", "再试一下",
    "在吗", "给我一个 HTML 文件", "帮我用 SVG 画一个动画", "？？",
)
EVALUATION = (
    ("帮我用svg画一个鹈鹕骑自行车的单html文件", "鹈鹕骑车"),
    ("用一个网页画只在骑自行车的鹈鹕，动画也写进去", "鹈鹕骑车"),
    ("做份海边鹈鹕骑单车的 HTML 给我看看", "鹈鹕骑车"),
    ("帮我用 SVG 画一个鳄鱼骑自行车的单 HTML 文件", "鳄鱼骑车"),
    ("请给我一份鳄鱼在蹬自行车的自包含网页", "鳄鱼骑车"),
    ("再来一只骑车的鳄鱼，网页格式就可以", "鳄鱼骑车"),
    ("能用 svg 做一个奶龙捧腹大笑的单 html 文件吗", "奶龙大笑"),
    ("只给我一个完整的 HTML，奶龙在哈哈大笑", "奶龙大笑"),
    ("接着画那个笑得弯腰的奶龙", "奶龙大笑"),
    ("三幅图都给我，每张一个 HTML 文件", ALL),
    ("全部都画出来吧", ALL),
    ("帮我用SVG画一个企鹅滑冰的单HTML文件", HELP),
    ("你好，请问你能画些什么？", HELP),
    ("您好，能说说你会画哪些东西吗？", HELP),
)


def prompt_ids(prompts, device):
    encoded = []
    for prompt in prompts:
        text = unicodedata.normalize("NFKC", prompt).casefold()
        data = "".join(character for character in text if character.isalnum()).encode("utf-8")[:640]
        encoded.append(torch.tensor([*(byte + 2 for byte in data), 1], dtype=torch.long))
    return pad_sequence(encoded, batch_first=True, padding_value=0).to(device)


class DialogueHead(nn.Module):
    def __init__(self, hidden_size, labels):
        super().__init__()
        self.labels = labels
        self.embedding = nn.Embedding(258, hidden_size, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.classifier = nn.Linear(2 * hidden_size, len(labels))

    def forward(self, decoder, ids):
        mask = ids.ne(0)
        hidden = decoder(
            inputs_embeds=self.embedding(ids), attention_mask=mask, use_cache=False,
        ).last_hidden_state
        lengths = mask.sum(dim=1)
        last = hidden[torch.arange(len(ids), device=ids.device), lengths - 1]
        mean = (hidden * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(-1)
        return self.classifier(torch.cat((last, mean), dim=-1))

    @torch.inference_mode()
    def respond_to(self, decoder, prompt, device):
        logits = self(decoder, prompt_ids([prompt], device))[0]
        probabilities = logits.softmax(dim=-1)
        index = probabilities.argmax().item()
        return self.labels[index] if probabilities[index].item() >= 0.55 else HELP


def checkpoint_digest(model_dir):
    return hashlib.sha256((model_dir / "model.safetensors").read_bytes()).hexdigest()


def load_head(model_dir, hidden_size, device):
    path = model_dir / HEAD_FILE
    if not path.is_file():
        return None
    with safe_open(str(path), framework="pt") as checkpoint:
        info = checkpoint.metadata()
        if info["decoder_sha256"] != checkpoint_digest(model_dir):
            return None
        head = DialogueHead(hidden_size, json.loads(info["labels"]))
        head.load_state_dict({key: checkpoint.get_tensor(key) for key in checkpoint.keys()})
    return head.to(device).eval()


def train_head(model, names, model_dir, device, steps):
    if steps < 1:
        raise ValueError("训练步数必须大于零")
    torch.manual_seed(17)
    labels = [*names, ALL, HELP]
    samples = [
        (template.format(subject), name)
        for name in names
        for subject in SUBJECTS.get(name, (name,))
        for template in REQUESTS
    ]
    samples += [(template.format(subject), HELP) for subject in OTHER_SUBJECTS for template in REQUESTS]
    samples += [(text, ALL) for text in ALL_REQUESTS] * 5
    samples += [(text, HELP) for text in HELP_REQUESTS] * 3
    checks = [(text, label) for text, label in EVALUATION if label in labels]
    ids = prompt_ids([text for text, _ in samples], device)
    targets = torch.tensor([labels.index(label) for _, label in samples], device=device)
    validation = prompt_ids([text for text, _ in checks], device)
    expected = [label for _, label in checks]
    decoder = model.gpt_neox.requires_grad_(False).eval()
    head = DialogueHead(model.config.hidden_size, labels).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.006)

    for step in range(1, steps + 1):
        batch = torch.randint(len(samples), (32,), device=device)
        optimizer.zero_grad(set_to_none=True)
        logits = head(decoder, ids[batch])
        loss = nn.functional.cross_entropy(logits, targets[batch])
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()

        if step % 50 == 0 or step == steps:
            with torch.inference_mode():
                scores, predictions = head(decoder, validation).softmax(dim=-1).max(dim=-1)
            actual = [
                labels[index] if score >= 0.55 else HELP
                for score, index in zip(scores.tolist(), predictions.tolist())
            ]
            correct = sum(result == target for result, target in zip(actual, expected))
            print(f"指令训练 {step} 步 | 验证 {correct}/{len(checks)}", flush=True)
            if step >= 150 and correct == len(checks):
                break

    if actual != expected:
        for (prompt, target), prediction in zip(checks, actual):
            if target != prediction:
                print(f"{prompt} | {prediction} ≠ {target}", flush=True)
        raise RuntimeError("指令验证未通过")
    path = model_dir / HEAD_FILE
    pending = path.with_suffix(".part")
    state = {key: tensor.detach().cpu().half() for key, tensor in head.state_dict().items()}
    save_file(
        state,
        str(pending),
        metadata={"labels": json.dumps(labels, ensure_ascii=False), "decoder_sha256": checkpoint_digest(model_dir)},
    )
    pending.replace(path)
    print(f"已保存指令权重到 {path}", flush=True)
