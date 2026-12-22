"""Resolve the two audited IDM interfaces; retain legacy VQ validation and collator."""
import json
from functools import lru_cache
from pathlib import Path
from .data import DominoDataset, read_jsonl
from .physics_contract import canonical, validate


@lru_cache(maxsize=4)
def load_run(path):
    return json.loads(Path(path).read_text())


class PhysicsIDMDataset(DominoDataset):
    def __init__(self, root, manifest, tokenizer, interface='physics', split='train',
                 max_length=16384, target_format='json', limit=None, purpose='training'):
        if interface not in ('baseline','physics') or target_format not in ('json','text'):
            raise ValueError('Unknown IDM interface/target format')
        self.root=Path(root);self.manifest=Path(manifest);self.tokenizer=tokenizer
        if purpose not in ('training','inspection'):raise ValueError('Unknown dataset purpose')
        if purpose=='training':
            gate=self.manifest.parent.parent/'summary.json'
            alignment=self.manifest.parent.parent/'alignment_audit.json'
            if not gate.exists() or not json.loads(gate.read_text()).get('gate_passed'):
                raise ValueError('Physics SFT data gate has not passed; use purpose=inspection for CPU audit only')
            if not alignment.exists() or json.loads(alignment.read_text()).get('status')!='verified':
                raise ValueError('RGB/physics frame alignment has not passed')
        self.interface=interface;self.target_format=target_format;self.max_length=max_length
        self.records=[r for r in read_jsonl(manifest) if r['split']==split]
        if limit:self.records=self.records[:limit]
        if not self.records:raise ValueError('No samples in requested original split')
        if split=='train' and any(not self.sample(r)['high_confidence'] for r in self.records):
            raise ValueError('First SFT cannot consume uncertain samples')
        self.vq=json.loads((self.root/'vq_tokens/vq_tokens.done.json').read_text())['vq_model']
        self.offset=self.vq['vocab_offset'];self.end=self.vq['expected_range'][1];self.frame_tokens=self.vq['tokens_per_image']
        self.boi,self.eoi=[self.special(t) for t in ('<boi>','<eoi>')]

    def sample(self, row):
        path=(self.manifest.parent/row['sample_file']).resolve()
        sample=load_run(str(path))['samples'][row['sample_index']]
        if sample['transition_id']!=row['transition_id'] or sample['split']!=row['split']:
            raise ValueError('Dataset index/sample identity mismatch')
        return sample

    def __len__(self):return len(self.records)

    def __getitem__(self,index):
        record=self.records[index];sample=self.sample(record);validate(sample)
        images=sample['input']['baseline_images'] if self.interface=='baseline' else sample['input']['history_images']+[sample['input']['next_image']]
        prompt=[self.tokenizer.bos_token_id] if self.tokenizer.bos_token_id is not None else []
        for path in images:
            prompt += [self.boi]+self.frame(sample['run_id'],int(Path(path).stem))+[self.eoi]
        if self.interface=='baseline':
            instruction='Describe the supported visible transition in one concise sentence.\n'
            target=sample['baseline_action_text']
        else:
            instruction='Protocol: physics-factorized IDM with simulator-privileged static context.\nContext: '+canonical(sample['physical_context'])+'\nInfer the supported endogenous event and external intervention; use uncertain/null/unknown when unsupported.\n'
            target=canonical({'event':sample['event'],'external_intervention':sample['external_intervention']}) if self.target_format=='json' else sample['structured_action_text']
        prompt+=self.tokenizer.encode(instruction,add_special_tokens=False)
        completion=self.tokenizer.encode(target,add_special_tokens=False)+[self.tokenizer.eos_token_id]
        if len(prompt)+len(completion)>self.max_length:raise ValueError('No truncation: IDM sequence exceeds max_length')
        return {'input_ids':prompt+completion,'labels':[-100]*len(prompt)+completion,
                'prompt_length':len(prompt),'target_length':len(completion),'transition_id':sample['transition_id'],
                'run_id':sample['run_id'],'protocol':record['protocol']}
