"""Generate raw training rows before observation segmentation.

The optional context JSON maps label names to text fields knowledge, style,
and references. Only explicitly supplied context is sent with the target name.
Use only approved, de-identified training material. Never supply dev/test data.
"""
import argparse
import json
from pathlib import Path
from string import Template
import sys
from urllib.request import urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
from segment_observations import _http_segment as chat_completion, _write_output
from syndra_tcm.config import load_private
from syndra_tcm.records import read_records

BASIC_PROMPT = Template('''请生成一条虚构的训练样本，不要复述参考原文或包含身份信息。
目标证候：${target}
知识线索：${knowledge}
表述方式：${style}
参考材料：${references}
只返回 JSON 对象，包含 chief_complaint 和 detection 两个非空字符串字段。''')


def build_prompts(labels, context, template):
    if (not isinstance(labels, list) or len(labels) < 2 or
            any(not isinstance(name, str) or not name.strip() for name in labels) or
            len(set(labels)) != len(labels)):
        raise ValueError('Expected an ordered list of distinct, nonblank label names')
    if not isinstance(context, dict) or set(context).difference(labels):
        raise ValueError('Context keys must be names from the label list')
    prompts = []
    for name in labels:
        fields = {'knowledge': '', 'style': '', 'references': ''}
        supplied = context.get(name, {})
        if (not isinstance(supplied, dict) or set(supplied).difference(fields) or
                any(not isinstance(value, str) for value in supplied.values())):
            raise ValueError('Expected text fields knowledge, style or references')
        fields.update(supplied)
        prompt = template.substitute(target=name, **fields)
        if template.substitute(target='', **fields) == prompt:
            raise ValueError('The prompt template must include ${target}')
        prompts.append(prompt)
    return prompts


def parse_case(response):
    try:
        value = json.loads(response)
    except (TypeError, ValueError):
        raise ValueError('Expected a single JSON object from the model') from None
    if (not isinstance(value, dict) or set(value) != {'chief_complaint', 'detection'} or
            any(not isinstance(text, str) or not text.strip() for text in value.values()) or
            '<SEG>' in value['detection']):
        raise ValueError('Expected only nonblank chief_complaint and unsegmented detection')
    return {key: text.strip() for key, text in value.items()}


def augment(train, output, prompts, per_class, generate):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if per_class < 1 or not prompts:
        raise ValueError('Provide a positive per-class count and at least one prompt')
    rows = read_records(train, labeled=True, prepared=False)
    if any(row['label'] >= len(prompts) or not row['sample_id'].strip() or
           row['observations'] or '<SEG>' in row['detection'] for row in rows):
        raise ValueError('Expected raw, unsegmented training rows with valid IDs and labels')
    ids = {row['sample_id'] for row in rows}
    for label, prompt in enumerate(prompts):
        for _ in range(per_class):
            case = parse_case(generate(prompt))
            sample_id = 'synthetic-' + uuid4().hex
            if sample_id in ids:
                raise ValueError('Duplicate synthetic ID')
            ids.add(sample_id)
            rows.append(dict(case, sample_id=sample_id, label=label, observations=[]))
    _write_output(rows, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True, help='Raw labeled training JSONL')
    parser.add_argument('--output', type=Path, required=True, help='New merged training JSONL')
    parser.add_argument('--labels', type=Path, required=True, help='Ordered JSON label list')
    parser.add_argument('--context', type=Path, help='Optional per-label JSON sent to the provider')
    parser.add_argument('--prompt-file', type=Path, help='Optional ${target} template override')
    parser.add_argument('--per-class', type=int, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--timeout', type=int, required=True, help='Request timeout in seconds')
    parser.add_argument('--private-config', type=Path, default=ROOT / 'config/private_config.yaml')
    args = parser.parse_args(argv)
    if args.timeout <= 0 or not args.model.strip():
        parser.error('Provide a positive timeout and a nonblank model name')
    labels = json.loads(args.labels.read_text(encoding='utf-8'))
    context = json.loads(args.context.read_text(encoding='utf-8')) if args.context else {}
    template = Template(args.prompt_file.read_text(encoding='utf-8')) if args.prompt_file else BASIC_PROMPT
    prompts = build_prompts(labels, context, template)
    credentials = load_private(args.private_config)['llm']['augmentation']
    if any(not isinstance(v, str) or not v.strip() for v in credentials.values()):
        parser.error('Configure llm.augmentation in the local private configuration')

    def generate(prompt):
        return chat_completion(prompt, 'Return one JSON object only.', args.model,
                               credentials, args.timeout, opener=urlopen)

    augment(args.train, args.output, prompts, args.per_class, generate)


if __name__ == '__main__':
    main()
