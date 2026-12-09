"""Reproducible small-scale generation pilot; never trains on validation or test."""
import argparse
import json
import random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/pilot'
OUT.mkdir(parents=True, exist_ok=True)
random.seed(42)
torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
train = json.loads((ROOT / 'data/pilot/train.json').read_text(encoding='utf-8'))
valid = json.loads((ROOT / 'data/pilot/validation.json').read_text(encoding='utf-8'))

def prompt(row):
    return 'Вопрос: ' + row['instruction'] + '\nОтвет: '

def lstm():
    # Character model avoids relying on vocabulary built from held-out examples.
    texts = [prompt(r) + r['output'] for r in train]
    chars = sorted(set(''.join(texts)))
    stoi = {c: i + 2 for i, c in enumerate(chars)}
    eos, unk = 0, 1
    def encode(s): return [stoi.get(c, unk) for c in s]
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(len(chars) + 2, 128)
            self.rnn = nn.LSTM(128, 256, num_layers=2, batch_first=True, dropout=0.2)
            self.head = nn.Linear(256, len(chars) + 2)
        def forward(self, x): return self.head(self.rnn(self.emb(x))[0])
    model = Model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    best = float('inf')
    history = []
    for epoch in range(40):
        model.train()
        random.shuffle(texts)
        losses = []
        for text in texts:
            seq = encode(text) + [eos]
            x = torch.tensor([seq[:-1]], device=device)
            y = torch.tensor(seq[1:], device=device)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x).reshape(-1, len(chars) + 2), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            vl = []
            for row in valid:
                seq = encode(prompt(row) + row['output']) + [eos]
                logits = model(torch.tensor([seq[:-1]], device=device)).reshape(-1, len(chars) + 2)
                vl.append(nn.functional.cross_entropy(logits, torch.tensor(seq[1:], device=device)).item())
        score = sum(vl) / len(vl)
        history.append({'epoch': epoch + 1, 'train_loss': sum(losses)/len(losses), 'validation_loss': score})
        if score < best:
            best = score
            torch.save({'state_dict': model.state_dict(), 'chars': chars, 'epoch': epoch + 1}, OUT / 'lstm.pt')
        print('lstm', history[-1], flush=True)
    (OUT / 'lstm_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')

def gpt():
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model, TaskType
    name = 'ai-forever/rugpt3medium_based_on_gpt2'
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16 if device == 'cuda' else torch.float32)
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=32, lora_dropout=0.1, target_modules=['c_attn', 'c_proj']))
    def convert(rows):
        data = []
        for row in rows:
            prefix = tok(prompt(row), add_special_tokens=False)['input_ids']
            answer = tok(row['output'], add_special_tokens=False)['input_ids'] + [tok.eos_token_id]
            ids = (prefix + answer)[:256]
            labels = ([-100] * len(prefix) + answer)[:256]
            data.append({'input_ids': ids, 'attention_mask': [1]*len(ids), 'labels': labels})
        return data
    def collate(rows):
        n = max(len(row['input_ids']) for row in rows)
        return {key: torch.tensor([row[key] + [(-100 if key == 'labels' else (tok.pad_token_id if key == 'input_ids' else 0))] * (n-len(row[key])) for row in rows]) for key in ('input_ids', 'attention_mask', 'labels')}
    args = TrainingArguments(output_dir=str(OUT / 'rugpt'), num_train_epochs=10, per_device_train_batch_size=1, gradient_accumulation_steps=4, learning_rate=5e-5, logging_steps=5, eval_strategy='epoch', save_strategy='epoch', save_total_limit=1, load_best_model_at_end=True, fp16=device=='cuda', report_to='none', seed=42)
    trainer = Trainer(model=model, args=args, train_dataset=convert(train), eval_dataset=convert(valid), data_collator=collate)
    trainer.train()
    trainer.save_model(str(OUT / 'rugpt/final'))
    tok.save_pretrained(str(OUT / 'rugpt/final'))
    (OUT / 'rugpt_history.json').write_text(json.dumps(trainer.state.log_history, indent=2), encoding='utf-8')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['lstm', 'gpt'])
    args = parser.parse_args()
    print('device:', device, flush=True)
    {'lstm': lstm, 'gpt': gpt}[args.model]()
