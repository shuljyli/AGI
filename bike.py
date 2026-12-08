"""Fine-tune Pythia to write the local SVG animations and replay them."""

import argparse
import hashlib
import json
import math
import re
import shutil
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import nn
from transformers import AutoModelForCausalLM

from dialogue import ALL, load_head, train_head

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "pretrained"
MODEL_NAME = "shuli"
MODEL = ROOT / MODEL_NAME
OUTPUT = ROOT / "output"
DRAWING_ALIASES = {
    "鳄鱼骑车": "鳄鱼",
    "鹈鹕骑车": "鹈鹕",
    "奶龙大笑": "奶龙",
}
SOURCE_FILES = {name: ROOT / "sources" / f"{name}.html" for name in DRAWING_ALIASES}
CHUNK_SIZE = 80
EOS = 0
IGNORE = -100


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prefix(token_count, drawing_count, drawing_index, chunk_index):
    # Output tokens occupy the first token_count IDs. The rest are input only.
    return [token_count + 1 + drawing_index, token_count + 1 + drawing_count + chunk_index]


def vocabulary_slots(metadata):
    return [
        ("end", None),
        *(("token", token) for token in metadata["original_ids"]),
        ("padding", None),
        *(("drawing", name) for name in metadata["chunks"]),
        *(("chunk", index) for index in range(max(metadata["chunks"].values()))),
    ]


def prepare(tokenizer, device):
    chunks = {}
    checksums = {}
    for name, filename in SOURCE_FILES.items():
        text = filename.read_bytes().decode("utf-8")
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if tokenizer.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f"分词后无法原样还原 {filename}")
        chunks[name] = [ids[i:i + CHUNK_SIZE] for i in range(0, len(ids), CHUNK_SIZE)]
        checksums[name] = digest(text)

    original_ids = sorted({token for parts in chunks.values() for part in parts for token in part})
    compact_id = {token: i for i, token in enumerate(original_ids, start=1)}
    token_count = len(original_ids) + 1
    inputs, targets = [], []
    for drawing_index, parts in enumerate(chunks.values()):
        for chunk_index, part in enumerate(parts):
            contents = [compact_id[token] for token in part]
            prompt = prefix(token_count, len(chunks), drawing_index, chunk_index)
            padding = CHUNK_SIZE - len(part)
            inputs.append(prompt + contents + [token_count] * padding)
            targets.append([IGNORE] + contents + [EOS] + [IGNORE] * padding)

    metadata = {
        "model_name": MODEL_NAME,
        "base_model": "EleutherAI/pythia-14m",
        "chunk_size": CHUNK_SIZE,
        "original_ids": original_ids,
        "chunks": {name: len(parts) for name, parts in chunks.items()},
        "sha256": checksums,
    }
    return metadata, torch.tensor(inputs, device=device), torch.tensor(targets, device=device)


def load_model(directory):
    return AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
    )


@torch.no_grad()
def compact_model(metadata):
    model = load_model(BASE)
    base_parameters = sum(p.numel() for p in model.parameters())
    original_ids = [model.config.eos_token_id, *metadata["original_ids"]]
    input_rows = model.get_input_embeddings().weight[original_ids]
    output_rows = model.get_output_embeddings().weight[original_ids]
    token_count = len(original_ids)
    vocabulary_size = len(vocabulary_slots(metadata))
    model.resize_token_embeddings(vocabulary_size, mean_resizing=False)
    for layer, rows in (
        (model.get_input_embeddings(), input_rows),
        (model.get_output_embeddings(), output_rows),
    ):
        layer.weight.normal_(std=model.config.initializer_range)
        layer.weight[:token_count].copy_(rows)
    for config in (model.config, model.generation_config):
        config.bos_token_id = None
        config.eos_token_id = EOS
        config.pad_token_id = token_count
    return model, base_parameters


@torch.no_grad()
def extend_vocabulary(model, old_metadata, metadata):
    # Initialize new rows from Pythia, then transfer every previously learned row.
    template, _ = compact_model(metadata)
    new_positions = {slot: index for index, slot in enumerate(vocabulary_slots(metadata))}
    old_positions = [new_positions[slot] for slot in vocabulary_slots(old_metadata)]
    for old_layer, new_layer in (
        (model.get_input_embeddings(), template.get_input_embeddings()),
        (model.get_output_embeddings(), template.get_output_embeddings()),
    ):
        new_layer.weight[old_positions] = old_layer.weight
    model.resize_token_embeddings(len(new_positions), mean_resizing=False)
    model.get_input_embeddings().weight.copy_(template.get_input_embeddings().weight)
    model.get_output_embeddings().weight.copy_(template.get_output_embeddings().weight)
    model.config.pad_token_id = template.config.pad_token_id
    model.generation_config.pad_token_id = template.generation_config.pad_token_id


@torch.inference_mode()
def accuracy(model, inputs, targets, token_count):
    model.eval()
    hits = 0
    for batch, labels in zip(inputs.split(32), targets.split(32)):
        logits = model(input_ids=batch, use_cache=False).logits[..., :token_count]
        hits += (logits.argmax(dim=-1) == labels).sum().item()
    return hits, (targets != IGNORE).sum().item()


@torch.inference_mode()
def generate(model, tokenizer, metadata, name, device):
    model.eval()
    original_ids = metadata["original_ids"]
    token_count = len(original_ids) + 1
    drawings = metadata["chunks"]
    drawing_index = list(drawings).index(name)
    number_of_chunks = drawings[name]
    all_ids = []
    for start in range(0, number_of_chunks, 48):
        prompts = [
            prefix(token_count, len(drawings), drawing_index, index)
            for index in range(start, min(start + 48, number_of_chunks))
        ]
        tokens = torch.tensor(prompts, device=device)
        finished = torch.zeros(len(prompts), dtype=torch.bool, device=device)
        cache = None
        generated = []
        for _ in range(metadata["chunk_size"] + 1):
            result = model(
                input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cache = result.past_key_values
            next_token = result.logits[:, -1, :token_count].argmax(dim=-1)
            next_token = next_token.masked_fill(finished, EOS)
            generated.append(next_token)
            finished |= next_token == EOS
            if finished.all().item():
                break
            tokens = next_token.unsqueeze(1)

        for index, ids in enumerate(torch.stack(generated, dim=1).tolist(), start=start):
            if EOS not in ids:
                raise ValueError(f"{name}的第 {index + 1} 段没有生成结束符")
            all_ids.extend(original_ids[token - 1] for token in ids[:ids.index(EOS)])
    return tokenizer.decode(all_ids, skip_special_tokens=False)


def verify(text, metadata, name):
    if digest(text) != metadata["sha256"][name]:
        raise ValueError(f"{name}的生成结果和原动画还有差异")


def train(args, device):
    if min(args.steps, args.batch_size) < 1 or args.lr <= 0:
        raise ValueError("训练步数、批量大小和学习率必须大于零")
    torch.manual_seed(17)
    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    metadata, inputs, targets = prepare(tokenizer, device)
    model_dir = args.model_dir
    if args.resume:
        old = json.loads((model_dir / "drawings.json").read_text(encoding="utf-8"))
        if (
            old["base_model"] != metadata["base_model"]
            or old["chunk_size"] != metadata["chunk_size"]
            or any(metadata["sha256"].get(name) != checksum for name, checksum in old["sha256"].items())
        ):
            raise ValueError("原有训练样本或模型配置发生了变化，请重新训练")
        model = load_model(model_dir)
        if vocabulary_slots(old) != vocabulary_slots(metadata):
            extend_vocabulary(model, old, metadata)
        base_parameters = old["base_parameters"]
        previous_steps = old["steps"]
    else:
        model, base_parameters = compact_model(metadata)
        previous_steps = 0

    model.to(device)
    params = sum(p.numel() for p in model.parameters())
    token_count = len(metadata["original_ids"]) + 1
    adam = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    started = time.perf_counter()
    initial_hits, total = accuracy(model, inputs, targets, token_count)
    print(
        f"{device} | {base_parameters:,} → {params:,} 参数 | "
        f"{len(inputs)} 段 | 初始准确率 {initial_hits / total:.2%}",
        flush=True,
    )
    order = torch.randperm(len(inputs), device=device)
    cursor = 0
    last_accuracy = initial_hits
    verified = False
    model.train()
    for step in range(1, args.steps + 1):
        if cursor >= len(order):
            order = torch.randperm(len(inputs), device=device)
            cursor = 0
        batch = order[cursor:cursor + args.batch_size]
        cursor += args.batch_size
        scale = min(step / 25, 1.0) * (0.25 + 0.75 * (1 + math.cos(math.pi * step / args.steps)) / 2)
        adam.param_groups[0]["lr"] = args.lr * scale
        adam.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=inputs[batch], use_cache=False).logits[..., :token_count]
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets[batch].flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        adam.step()

        if step % 100 == 0 or step == args.steps:
            last_accuracy, _ = accuracy(model, inputs, targets, token_count)
            print(
                f"{step + previous_steps:4d} 步 | loss {loss.item():.4f} | "
                f"准确率 {last_accuracy / total:.4%} | {time.perf_counter() - started:.1f} 秒",
                flush=True,
            )
            if last_accuracy == total:
                try:
                    for name in metadata["chunks"]:
                        verify(generate(model, tokenizer, metadata, name, device), metadata, name)
                except ValueError as error:
                    print(error, flush=True)
                else:
                    verified = True
                    break
            model.train()

    model_dir.mkdir(exist_ok=True, parents=True)
    model.save_pretrained(
        model_dir, state_dict={name: weight.detach().cpu().half() for name, weight in model.state_dict().items()}
    )
    shutil.copyfile(BASE / "tokenizer.json", model_dir / "tokenizer.json")
    metadata.update(
        base_parameters=base_parameters,
        parameters=params,
        steps=previous_steps + step,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        initial_accuracy=initial_hits / total,
        token_accuracy=last_accuracy / total,
        exact_generation=verified,
        seconds=round(time.perf_counter() - started, 1),
    )
    (model_dir / "drawings.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存模型到 {model_dir}", flush=True)


def load_for_drawing(model_dir, device):
    metadata = json.loads((model_dir / "drawings.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    return load_model(model_dir).to(device).eval(), tokenizer, metadata


def draw_files(names, model, tokenizer, metadata, device, *, verbose=True):
    names = list(metadata["chunks"]) if names is None else names
    OUTPUT.mkdir(exist_ok=True)
    paths = []
    for name in names:
        if name not in metadata["chunks"]:
            raise ValueError(f"当前模型还没有训练过{name}")
        text = generate(model, tokenizer, metadata, name, device)
        verify(text, metadata, name)
        path = OUTPUT / f"{name}.html"
        data = text.encode("utf-8")
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
        paths.append(path)
        if verbose:
            print(f"{name} | SHA-256 与原稿一致 | {path}", flush=True)
    return paths


def draw(names, device, model_dir=MODEL):
    model, tokenizer, metadata = load_for_drawing(model_dir, device)
    draw_files(names, model, tokenizer, metadata, device)


def requested_drawings(command, names):
    if command == "all" or re.search(r"全部|所有|[三3]\s*[个张幅]", command):
        return list(names)
    return [name for name in names if DRAWING_ALIASES.get(name, name) in command]


def chat(device, model_dir):
    print(f"{MODEL_NAME} 正在启动……", flush=True)
    model, tokenizer, metadata = load_for_drawing(model_dir, device)
    names = metadata["chunks"]
    head = load_head(model_dir, model.config.hidden_size, device)
    print(f"{MODEL_NAME}：你好，你想画什么？\n", flush=True)

    while True:
        try:
            command = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if command.casefold() in {"退出", "exit", "quit"}:
            print(f"{MODEL_NAME}：下次见。", flush=True)
            return
        if not command:
            continue

        normalized = command.casefold()
        named = requested_drawings(normalized, names)
        if head is not None:
            intent = head.respond_to(model.gpt_neox, command, device)
            drawing_file_request = (
                re.search(r"html|svg|网页", normalized) and re.search(r"画|绘制|制作|生成|做", normalized)
            )
            if len(named) == 1 and (
                drawing_file_request or normalized in (named[0], DRAWING_ALIASES.get(named[0]))
            ):
                # Keep the explicitly requested subject when the small head is uncertain.
                intent = named[0]
            drawings = [intent] if intent in names else []
            if intent == ALL:
                drawings = list(names)
        else:
            drawings = named
        if not drawings:
            print(f"{MODEL_NAME}：我可以画鹈鹕骑车、鳄鱼骑车和奶龙大笑。你想画哪一个？\n", flush=True)
            continue

        try:
            paths = draw_files(drawings, model, tokenizer, metadata, device, verbose=False)
            if len(paths) == 1:
                print(f"{MODEL_NAME}：画好了。{drawings[0]}的动画已放在一个 HTML 文件里。")
            else:
                print(f"{MODEL_NAME}：都画好了。每个动画都有一个独立的 HTML 文件。")
            for path in paths:
                print(f"       {path}")
            print(flush=True)
        except (ValueError, OSError) as error:
            print(f"{MODEL_NAME}：这次生成遇到问题。{error}\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description="本地 SVG 动画小模型")
    parser.add_argument("--cpu", action="store_true", help="使用 CPU")
    parser.add_argument("--model-dir", type=Path, default=MODEL, help="读取或保存模型的目录")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="用本地动画训练")
    training.add_argument("--steps", type=int, default=2000)
    training.add_argument("--batch-size", type=int, default=32)
    training.add_argument("--lr", type=float, default=0.003)
    training.add_argument("--resume", action="store_true")
    drawing = commands.add_parser("draw", help="从已训练的模型生成动画")
    drawing.add_argument("name", choices=["全部", "两张", *SOURCE_FILES], nargs="?", default="全部")
    commands.add_parser("chat", help="用自然语言生成单文件 SVG 动画网页")
    training_dialogue = commands.add_parser("train-dialogue", help="训练中文绘图指令")
    training_dialogue.add_argument("--steps", type=int, default=450)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_num_threads(8)

    if args.command == "train":
        train(args, device)
    elif args.command == "train-dialogue":
        model, _, metadata = load_for_drawing(args.model_dir, device)
        train_head(model, metadata["chunks"], args.model_dir, device, args.steps)
    elif args.command == "chat":
        chat(device, args.model_dir)
    elif args.name == "全部":
        draw(None, device, args.model_dir)
    elif args.name == "两张":
        draw(["鳄鱼骑车", "鹈鹕骑车"], device, args.model_dir)
    else:
        draw([args.name], device, args.model_dir)


if __name__ == "__main__":
    main()
