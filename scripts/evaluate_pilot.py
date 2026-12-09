"""Evaluate saved pilot checkpoints and a TF-IDF nearest-question baseline."""
import json
import re
from pathlib import Path
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer
import sacrebleu

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/pilot'
train = json.loads((ROOT / 'data/pilot/train.json').read_text(encoding='utf-8'))
test = json.loads((ROOT / 'data/pilot/test.json').read_text(encoding='utf-8'))
device = 'cuda' if torch.cuda.is_available() else 'cpu'
def prompt(r): return 'Вопрос: ' + r['instruction'] + '\nОтвет: '
predictions = {}
vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 5))
matrix = vectorizer.fit_transform([r['instruction'] for r in train])
sim = cosine_similarity(vectorizer.transform([r['instruction'] for r in test]), matrix)
predictions['tfidf'] = [train[i]['output'] for i in sim.argmax(axis=1)]

if (OUT / 'lstm.pt').exists():
    ckpt = torch.load(OUT / 'lstm.pt', map_location=device, weights_only=False)
    chars = ckpt['chars']
    stoi = {c:i+2 for i,c in enumerate(chars)}
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(len(chars)+2, 128)
            self.rnn = nn.LSTM(128, 256, num_layers=2, batch_first=True, dropout=0.2)
            self.head = nn.Linear(256, len(chars)+2)
        def forward(self, x, hidden=None):
            output, hidden = self.rnn(self.emb(x), hidden)
            return self.head(output), hidden
    model = Model().to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    answers = []
    with torch.no_grad():
        for row in test:
            seq = torch.tensor([[stoi.get(c,1) for c in prompt(row)]],device=device)
            logits, hidden = model(seq)
            result = []
            for _ in range(300):
                idx = logits[0,-1].argmax().item()
                if idx == 0: break
                result.append(chars[idx-2] if idx >= 2 else '')
                logits, hidden = model(torch.tensor([[idx]],device=device), hidden)
            answers.append(''.join(result))
    predictions['lstm'] = answers

if (OUT / 'rugpt/final/adapter_config.json').exists():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    name = 'ai-forever/rugpt3medium_based_on_gpt2'
    tok = AutoTokenizer.from_pretrained(OUT / 'rugpt/final')
    base = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16 if device=='cuda' else torch.float32).to(device)
    model = PeftModel.from_pretrained(base, OUT / 'rugpt/final').eval()
    answers = []
    for row in test:
        inputs = tok(prompt(row), return_tensors='pt').to(device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=100, do_sample=False, pad_token_id=tok.eos_token_id)
        answers.append(tok.decode(output[0,inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip())
    predictions['rugpt'] = answers

refs = [r['output'] for r in test]
scorer = rouge_scorer.RougeScorer(['rouge1','rougeL'], use_stemmer=False, tokenizer=type('RussianTokenizer', (), {'tokenize': staticmethod(lambda t: re.findall(r'\w+', t.lower(), flags=re.UNICODE))})())
results = {}
for name, answers in predictions.items():
    scores = [scorer.score(ref, answer) for ref, answer in zip(refs,answers)]
    results[name] = {'rouge1_f1': sum(s['rouge1'].fmeasure for s in scores)/len(scores), 'rougeL_f1': sum(s['rougeL'].fmeasure for s in scores)/len(scores), 'bleu': sacrebleu.corpus_bleu(answers, [refs], tokenize='13a').score, 'predictions': [{'id':r['id'], 'question':r['instruction'], 'reference':r['output'], 'prediction':a} for r,a in zip(test,answers)]}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'evaluation.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:{a:b for a,b in v.items() if a!='predictions'} for k,v in results.items()},indent=2))
