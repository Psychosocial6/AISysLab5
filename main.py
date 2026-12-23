import copy
import json
import math
import os
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
CLASSES = ['World', 'Sports', 'Business', 'Sci/Tech']
PAD, UNK = 0, 1
VOCAB_LIMIT = 12000
D_MODEL = 48
BATCH_SIZE = 128
EPOCHS = 8
LEARNING_RATE = 0.003
MAX_LENGTHS = [32, 64]
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def load_data(split):
    path = ROOT / f'ag_news_{split}.parquet'
    table = pq.read_table(path, columns=['text', 'label'])
    return list(zip(table['text'].to_pylist(), table['label'].to_pylist()))


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower()) or ['<UNK>']


def stratified_split(data, per_class):
    rng = np.random.default_rng(SEED)
    labels = np.array([label for _, label in data])
    parts = [[] for _ in per_class]
    for label in range(len(CLASSES)):
        indices = rng.permutation(np.flatnonzero(labels == label))
        assert sum(per_class) <= len(indices)
        for part, count, start in zip(parts, per_class, np.cumsum([0] + list(per_class))):
            part.extend(indices[start:start + count])
    return [[data[i] for i in rng.permutation(part)] for part in parts]


def build_vocab(train_tokens):
    counts = Counter(token for tokens in train_tokens for token in tokens if token != '<UNK>')
    vocab = {'<PAD>': PAD, '<UNK>': UNK}
    for word, frequency in counts.most_common(VOCAB_LIMIT - len(vocab)):
        if frequency >= 2:
            vocab[word] = len(vocab)
    return vocab


def encode(texts, labels, vocab, max_length):
    ids = torch.full((len(texts), max_length), PAD, dtype=torch.long)
    for i, tokens in enumerate(texts):
        sequence = [vocab.get(token, UNK) for token in tokens[:max_length]]
        ids[i, :len(sequence)] = torch.tensor(sequence)
    return TensorDataset(ids, torch.tensor(labels, dtype=torch.long))


def loader(dataset, shuffle=False):
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(SEED))


def masked_mean(x, mask):
    weights = mask.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


class Baseline(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL, padding_idx=PAD)
        self.classifier = nn.Linear(D_MODEL, len(CLASSES))
        nn.init.normal_(self.embedding.weight, std=0.1)
        with torch.no_grad():
            self.embedding.weight[PAD].zero_()

    def forward(self, ids):
        return self.classifier(masked_mean(self.embedding(ids), ids != PAD))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, heads, dropout):
        super().__init__()
        assert d_model % heads == 0
        self.heads = heads
        self.head_dim = d_model // heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def project(self, x, linear):
        batch, length, _ = x.shape
        return linear(x).reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x, mask):
        q, k, v = (self.project(x, layer) for layer in (self.q, self.k, self.v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        keys = mask[:, None, None, :]
        queries = mask[:, None, :, None]
        scores = scores.masked_fill(~keys, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1).masked_fill(~keys, 0).masked_fill(~queries, 0)
        context = self.dropout(weights) @ v
        context = context.transpose(1, 2).contiguous().reshape_as(x)
        return self.out(context) * mask.unsqueeze(-1), weights


class EncoderBlock(nn.Module):
    def __init__(self, d_model, heads, dropout):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(2 * d_model, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        attended, weights = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attended))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x * mask.unsqueeze(-1), weights


@dataclass(frozen=True)
class Config:
    name: str = 'Transformer'
    baseline: bool = False
    positional: bool = True
    heads: int = 2
    max_length: int = 64
    dropout: float = 0.1


class Transformer(nn.Module):
    def __init__(self, vocab_size, config):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL, padding_idx=PAD)
        self.blocks = nn.ModuleList([EncoderBlock(D_MODEL, config.heads, config.dropout)])
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(D_MODEL, len(CLASSES))
        nn.init.normal_(self.embedding.weight, std=0.1)
        with torch.no_grad():
            self.embedding.weight[PAD].zero_()
        self.position = nn.Embedding(config.max_length, D_MODEL) if config.positional else None
        if self.position is not None:
            nn.init.normal_(self.position.weight, std=0.1)

    def forward(self, ids, return_attention=False):
        mask = ids != PAD
        x = self.embedding(ids)
        if self.position is not None:
            x = x + self.position(torch.arange(ids.size(1), device=ids.device))
        x = self.dropout(x) * mask.unsqueeze(-1)
        for block in self.blocks:
            x, weights = block(x, mask)
        logits = self.classifier(masked_mean(x, mask))
        return (logits, weights) if return_attention else logits


@torch.no_grad()
def check_mask():
    model = Transformer(20, Config()).eval()
    ids = torch.tensor([[2, 3, 4], [5, 6, 0]])
    padded = nn.functional.pad(ids, (0, 3), value=PAD)
    mask = padded != PAD
    logits, weights = model(padded, return_attention=True)
    short_logits = model(ids)
    x = model.embedding(padded)
    attention = model.blocks[0].attention
    projections = [attention.project(x, layer) for layer in (attention.q, attention.k, attention.v)]
    expected = (2, 2, 6, D_MODEL // 2)
    assert all(t.shape == expected for t in projections)
    assert weights.shape == (2, 2, 6, 6) and logits.shape == (2, 4)
    assert torch.all(weights.masked_select(~mask[:, None, None, :]) == 0)
    assert torch.all(weights.masked_select(~mask[:, None, :, None]) == 0)
    assert torch.allclose(weights.sum(-1), mask[:, None, :].float().expand(-1, 2, -1), atol=1e-6)
    assert torch.allclose(logits, short_logits, atol=1e-6, rtol=1e-5)
    baseline = Baseline(20).eval()
    assert torch.allclose(baseline(ids), baseline(padded), atol=1e-6, rtol=1e-5)
    result = dict(embedding=list(x.shape), qkv=list(expected), attention=list(weights.shape),
                  mask=list(mask.shape), logits=list(logits.shape),
                  max_padding_difference=float((logits - short_logits).abs().max()),
                  masked_weights_zero=True, valid_rows_sum_to_one=True)
    print('Проверка размерностей и маски:', result, flush=True)
    return result


def classification_metrics(actual, predicted):
    return dict(accuracy=float(accuracy_score(actual, predicted)),
                macro_f1=float(f1_score(actual, predicted, labels=range(4), average='macro', zero_division=0)))


def synchronize():
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()


def run_epoch(model, batches, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, actual, predicted = 0.0, [], []
    synchronize()
    start = perf_counter()
    with torch.set_grad_enabled(training):
        for ids, labels in batches:
            ids, labels = ids.to(DEVICE), labels.to(DEVICE)
            if training:
                optimizer.zero_grad()
            logits = model(ids)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            actual.extend(labels.cpu().tolist())
            predicted.extend(logits.detach().argmax(dim=1).cpu().tolist())
    synchronize()
    elapsed = perf_counter() - start
    return dict(loss=total_loss / len(actual), **classification_metrics(actual, predicted)), actual, predicted, elapsed


@torch.no_grad()
def inference_time(model, batches):
    model.eval()
    for ids, _ in batches:
        model(ids.to(DEVICE))
        break
    times = []
    for _ in range(3):
        synchronize()
        start = perf_counter()
        for ids, _ in batches:
            model(ids.to(DEVICE))
        synchronize()
        times.append(perf_counter() - start)
    return float(np.median(times))


def fit(config, train, validation, vocab_size):
    set_seed()
    model = (Baseline(vocab_size) if config.baseline else Transformer(vocab_size, config)).to(DEVICE)
    train_batches, val_batches = loader(train, True), loader(validation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    history, best_score, best_state, training_time = [], -1, None, 0.0
    for epoch in range(1, EPOCHS + 1):
        train_metrics, _, _, elapsed = run_epoch(model, train_batches, loss_fn, optimizer)
        val_metrics, _, _, _ = run_epoch(model, val_batches, loss_fn)
        training_time += elapsed
        history.append(dict(epoch=epoch, train=train_metrics, validation=val_metrics))
        if val_metrics['macro_f1'] > best_score:
            best_score = val_metrics['macro_f1']
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        print(f'{config.name}, эпоха {epoch}: loss {train_metrics["loss"]:.4f}/{val_metrics["loss"]:.4f}, '
              f'F1 {train_metrics["macro_f1"]:.4f}/{val_metrics["macro_f1"]:.4f}, {elapsed:.1f} с', flush=True)
    model.load_state_dict(best_state)
    result = dict(config=asdict(config), parameters=sum(p.numel() for p in model.parameters()), history=history,
                  best_epoch=best_epoch, validation=history[best_epoch - 1]['validation'],
                  train_seconds=training_time, validation_seconds=inference_time(model, val_batches))
    return model, result


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / f'{name}.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def explore_data(official_train, train, validation, train_tokens, vocab):
    labels = [label for _, label in official_train]
    lengths = np.array([len(tokenize(text)) for text, _ in official_train])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(CLASSES, np.bincount(labels, minlength=4), color='steelblue')
    axes[0].set(title='Классы официального train', ylabel='Количество')
    axes[1].hist(lengths, bins=np.arange(0, lengths.max() + 6, 5), color='steelblue')
    for length in MAX_LENGTHS:
        axes[1].axvline(length, color='firebrick', linestyle='--', label=f'max_length = {length}')
    axes[1].set(title='Длины текстов официального train', xlabel='Токены', ylabel='Количество',
                xlim=(0, max(100, np.percentile(lengths, 99.5))))
    axes[1].legend()
    save_figure(fig, '01_data')
    train_lengths = np.array([len(tokens) for tokens in train_tokens])
    tokens = Counter(token for sequence in train_tokens for token in sequence)
    coverage = sum(count for token, count in tokens.items() if token in vocab and token != '<UNK>') / sum(tokens.values())
    data = dict(official_train_counts=np.bincount(labels, minlength=4).tolist(),
                train_counts=np.bincount([label for _, label in train], minlength=4).tolist(),
                validation_counts=np.bincount([label for _, label in validation], minlength=4).tolist(),
                length_mean=float(lengths.mean()), length_median=float(np.median(lengths)),
                length_p95=float(np.percentile(lengths, 95)), length_max=int(lengths.max()),
                unique_train_tokens=len(tokens), vocab_size=len(vocab), train_coverage=coverage,
                train_truncation={str(n): float(np.mean(train_lengths > n)) for n in MAX_LENGTHS},
                examples=[next(text for text, label in train if label == i) for i in range(4)])
    print('Исследование данных:', json.dumps(data, ensure_ascii=False, indent=2), flush=True)
    return data


def learning_curves(baseline, transformer):
    for metric, ylabel, name in [('loss', 'Cross-Entropy Loss', '02_loss'),
                                 ('macro_f1', 'Macro F1', '03_f1')]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, result in zip(axes, (baseline, transformer)):
            for split in ('train', 'validation'):
                ax.plot([row['epoch'] for row in result['history']],
                        [row[split][metric] for row in result['history']], 'o-', label=split)
            ax.axvline(result['best_epoch'], color='gray', linestyle='--', alpha=0.6)
            ax.set(title=result['config']['name'], xlabel='Эпоха', ylabel=ylabel)
            ax.grid(alpha=0.25)
            ax.legend()
        save_figure(fig, name)


def comparison(ax, labels, rows, split='validation'):
    x = np.arange(len(labels))
    for offset, key, title in [(-0.18, 'accuracy', 'Accuracy'), (0.18, 'macro_f1', 'Macro F1')]:
        bars = ax.bar(x + offset, [row[split][key] for row in rows], width=0.35, label=title)
        ax.bar_label(bars, fmt='%.3f', fontsize=9)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.08), ylabel='Значение метрики')
    ax.legend(loc='lower right')


def plot_experiments(results, final_transformer, data):
    baseline, base, no_position, heads, short, dropout = results
    pairs = [([baseline, final_transformer], ['Baseline', final_transformer['config']['name']], 'test', '04_baseline'),
             ([base, no_position], ['С позицией', 'Без позиции'], 'validation', '05_position'),
             ([base, heads], ['2 головы', '4 головы'], 'validation', '06_heads'),
             ([base, dropout], ['Dropout 0.10', 'Dropout 0.25'], 'validation', '08_dropout')]
    for rows, labels, split, name in pairs:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        comparison(ax, labels, rows, split)
        ax.set_title(f'Сравнение моделей ({split})')
        save_figure(fig, name)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    rows = [short, base]
    labels = ['32', '64']
    comparison(axes[0], labels, rows)
    axes[0].set(title='Качество на validation', xlabel='max_length')
    bars = axes[1].bar(labels, [row['train_seconds'] for row in rows], color='steelblue')
    axes[1].bar_label(bars, fmt='%.1f')
    axes[1].set(title='Обучение', xlabel='max_length', ylabel='Секунды')
    bars = axes[2].bar(labels, [row['validation_seconds'] for row in rows], color='steelblue')
    axes[2].bar_label(bars, fmt='%.3f')
    axes[2].set(title='Инференс (validation)', xlabel='max_length', ylabel='Секунды')
    for ax in axes[1:]:
        ax.margins(y=0.15)
    fig.suptitle('Доля обрезанных train-текстов: ' + ', '.join(f'{n}: {data["train_truncation"][str(n)]:.1%}' for n in MAX_LENGTHS))
    save_figure(fig, '07_length')


def test_model(model, dataset, result):
    batches = loader(dataset)
    metrics, actual, predicted, _ = run_epoch(model, batches, nn.CrossEntropyLoss())
    precision, recall, f1, support = precision_recall_fscore_support(actual, predicted, labels=range(4), zero_division=0)
    result['test'] = dict(**metrics, inference_seconds=inference_time(model, batches),
                          per_class=[dict(label=name, precision=float(p), recall=float(r), f1=float(f), support=int(s))
                                     for name, p, r, f, s in zip(CLASSES, precision, recall, f1, support)],
                          confusion=confusion_matrix(actual, predicted, labels=range(4)).tolist())
    return np.array(predicted)


def plot_confusion(result):
    matrix = np.array(result['test']['confusion'])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(matrix, cmap='Blues')
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, matrix[i, j], ha='center', va='center', color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
    ax.set(xticks=range(4), xticklabels=CLASSES, yticks=range(4), yticklabels=CLASSES,
           xlabel='Предсказанный класс', ylabel='Истинный класс', title='Confusion matrix (test)')
    fig.colorbar(image, ax=ax)
    save_figure(fig, '09_confusion')


@torch.no_grad()
def attention_examples(model, dataset, texts, labels, predicted, vocab):
    model.eval()
    inverse = {index: token for token, index in vocab.items()}
    examples = []
    for correct, name in [(True, 'correct'), (False, 'incorrect')]:
        candidates = np.flatnonzero((predicted == labels) == correct)
        candidates = sorted(candidates, key=lambda i: (abs(int((dataset[i][0] != PAD).sum()) - 17), i))
        index = candidates[0]
        ids = dataset[index][0].unsqueeze(0).to(DEVICE)
        _, weights = model(ids, return_attention=True)
        length = int((ids != PAD).sum())
        tokens = [inverse[int(i)] for i in ids[0, :length].tolist()]
        matrix = weights[0, :, :length, :length].mean(0).cpu().numpy()
        fig, ax = plt.subplots(figsize=(max(7, length * 0.39), max(5.5, length * 0.32)))
        image = ax.imshow(matrix, cmap='viridis')
        ax.set(xticks=range(length), xticklabels=tokens, yticks=range(length), yticklabels=tokens,
               xlabel='Key', ylabel='Query', title=f'{CLASSES[labels[index]]} → {CLASSES[predicted[index]]}; среднее по головам')
        ax.tick_params(axis='x', labelrotation=60)
        fig.colorbar(image, ax=ax, label='Вес внимания')
        save_figure(fig, f'10_attention_{name}')
        importance = matrix.mean(0)
        top = sorted(range(length), key=lambda i: -importance[i])[:4]
        examples.append(dict(text=texts[index], actual=CLASSES[labels[index]], predicted=CLASSES[predicted[index]],
                             tokens=tokens, top_tokens=[dict(token=tokens[i], weight=float(importance[i])) for i in top]))
    return examples


def error_examples(texts, labels, predicted, tokenized, vocab, max_length):
    indices = np.flatnonzero(np.asarray(labels) != predicted)
    selected, seen = [], set()
    for i in indices:
        pair = (int(labels[i]), int(predicted[i]))
        if pair not in seen:
            selected.append(i)
            seen.add(pair)
        if len(selected) == 5:
            break
    remaining = [i for i in indices if i not in selected]
    selected.extend(remaining[:5 - len(selected)])
    return [dict(text=texts[i], actual=CLASSES[labels[i]], predicted=CLASSES[predicted[i]],
                 tokens=len(tokenized[i]), truncated=len(tokenized[i]) > max_length,
                 unknown=sum(token not in vocab for token in tokenized[i][:max_length])) for i in selected]


def main():
    torch.set_num_threads(6)
    set_seed()
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11})
    RESULTS.mkdir(exist_ok=True)
    print('Устройство:', DEVICE, flush=True)
    mask_check = check_mask()
    official_train = load_data('train')
    train, validation = stratified_split(official_train, (2500, 500))
    train_tokens = [tokenize(text) for text, _ in train]
    validation_tokens = [tokenize(text) for text, _ in validation]
    vocab = build_vocab(train_tokens)
    data = explore_data(official_train, train, validation, train_tokens, vocab)
    base = Config()
    configs = [replace(base, name='Baseline', baseline=True, positional=False, heads=0, dropout=0), base,
               replace(base, name='Без позиции', positional=False), replace(base, name='4 головы', heads=4),
               replace(base, name='max_length = 32', max_length=32), replace(base, name='Dropout 0.25', dropout=0.25)]
    datasets = {n: (encode(train_tokens, [label for _, label in train], vocab, n),
                    encode(validation_tokens, [label for _, label in validation], vocab, n)) for n in MAX_LENGTHS}
    models, results = [], []
    for config in configs:
        model, result = fit(config, *datasets[config.max_length], len(vocab))
        models.append(model)
        results.append(result)
        print('Лучший validation:', result['config']['name'], result['validation'], flush=True)

    selected = max(range(1, len(configs)), key=lambda i: results[i]['validation']['macro_f1'])
    print('Выбранная по validation конфигурация:', configs[selected], flush=True)
    official_test = load_data('test')
    test, = stratified_split(official_test, (500,))
    texts, labels = map(list, zip(*test))
    test_tokens = [tokenize(text) for text in texts]
    data['test_counts'] = np.bincount(labels, minlength=4).tolist()
    data['official_test_counts'] = np.bincount([label for _, label in official_test], minlength=4).tolist()
    data['validation_truncation'] = {str(n): float(np.mean([len(tokens) > n for tokens in validation_tokens])) for n in MAX_LENGTHS}
    for i in (0, selected):
        test_dataset = encode(test_tokens, labels, vocab, configs[i].max_length)
        predicted = test_model(models[i], test_dataset, results[i])
    final_transformer = results[selected]
    learning_curves(results[0], final_transformer)
    plot_experiments(results, final_transformer, data)
    plot_confusion(final_transformer)
    attention = attention_examples(models[selected], test_dataset, texts, np.array(labels), predicted, vocab)
    errors = error_examples(texts, labels, predicted, test_tokens, vocab, configs[selected].max_length)
    summary = dict(seed=SEED, device=str(DEVICE), epochs=EPOCHS, batch_size=BATCH_SIZE, d_model=D_MODEL,
                   learning_rate=LEARNING_RATE, mask_check=mask_check, data=data, experiments=results,
                   selected_transformer=configs[selected].name, attention=attention, errors=errors)
    (RESULTS / 'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    for result in (results[0], final_transformer):
        print(result['config']['name'], 'test:', json.dumps(result['test'], ensure_ascii=False, indent=2), flush=True)
    print('Ошибки классификации:', json.dumps(errors, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
