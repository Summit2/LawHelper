"""Build a reproducible, topic-disjoint pilot set from sourced facts."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
facts = json.loads((ROOT / 'data/source_facts.json').read_text(encoding='utf-8'))
random.Random(42).shuffle(facts)
splits = {'train': facts[:7], 'validation': facts[7:8], 'test': facts[8:]}
out = ROOT / 'data/pilot'
out.mkdir(exist_ok=True)
for split, rows in splits.items():
    examples = [
        {'id': f"{fact['id']}_{i}", 'group_id': fact['id'], 'instruction': question,
         'input': '', 'output': fact['answer'], 'source': fact['source'],
         'source_checked_at': '2026-12-07', 'source_edition': '2026-11-03',
         'generation': 'manually authored synthetic paraphrase'}
        for fact in rows for i, question in enumerate(fact['questions'])
    ]
    (out / f'{split}.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(split, len(examples), 'examples,', len(rows), 'distinct facts')
