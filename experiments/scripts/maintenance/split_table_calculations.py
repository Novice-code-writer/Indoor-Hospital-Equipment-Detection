"""One-time extraction of existing calculations into their functional modules."""
from pathlib import Path
import json,ast
from experiments.scripts.shared.revision_paths import PROJECT,CODE,INPUTS

def main():
    source=CODE/'response_models/additional_tracking.py';text=source.read_text('utf-8')
    segments=[
        ('analysis/resource_budgets.py','# Explicit assumed','# Fresh trajectories','Compute resource and weight-storage budgets.'),
        ('response_models/video_conditions.py','# Fresh trajectories','# A bounded','Generate additional trajectories and evaluate candidate-quality conditions.'),
        ('tracking/precision_sensitivity.py','# A bounded','for t in tables:','Replay score and coordinate perturbations with the fixed tracker.')]
    prefix=('from experiments.scripts.shared.table_io import write,dump,panel,descriptor\n'
            'from experiments.scripts.shared.revision_paths import PACKAGE as PKG\n'
            'from experiments.scripts.tracking import candidate_replay as q\n'
            'import random,math,json\nimport numpy as np\n\n')
    for rel,start,end,doc in segments:
        segment=text.split(start,1)[1].split(end,1)[0]
        # The remainder of the comment's first line belongs to the marker.
        segment=segment.split('\n',1)[1]
        body='"""'+doc+'"""\n'+prefix+'def build(records):\n    REC=records;tables=[]\n    def table(n,title,panels):tables.append(descriptor(n,title,panels))\n'
        body+='\n'.join('    '+line for line in segment.splitlines())+'\n    return tables[0]\n'
        ast.parse(body);(CODE/rel).write_text(body,encoding='utf-8')
    # Keep only a forwarding entry at the superseded active path.
    source.write_text('"""Compatibility import for the classified workflow."""\nfrom experiments.scripts.workflows.additional_tables import main\nif __name__=="__main__":main()\n',encoding='utf-8')
    # Use ordinary imports, rather than dynamic imports, in the relocated source.
    marker="__import__('experiments.scripts.shared.revision_paths',fromlist=['LEGACY']).LEGACY"
    for file in CODE.rglob('*.py'):
        if file.parent.name=='maintenance':continue
        content=file.read_text('utf-8')
        if marker in content:
            content=content.replace(marker,'LEGACY')
            tree=ast.parse(content);lines=content.splitlines(True)
            index=tree.body[0].end_lineno if isinstance(tree.body[0],ast.Expr) and isinstance(tree.body[0].value,ast.Constant) and isinstance(tree.body[0].value.value,str) else 0
            lines.insert(index,'from experiments.scripts.shared.revision_paths import LEGACY\n');file.write_text(''.join(lines),encoding='utf-8')
    layout=json.loads((INPUTS/'code_layout.json').read_text('utf-8'))
    layout['code_moves']['revision_learning_extension/code/complete_supplementary_tables.py']='experiments/scripts/workflows/additional_tables.py'
    layout['additional_calculations']={24:'experiments/scripts/analysis/resource_budgets.py',25:'experiments/scripts/response_models/video_conditions.py',26:'experiments/scripts/tracking/precision_sensitivity.py'}
    (INPUTS/'code_layout.json').write_text(json.dumps(layout,ensure_ascii=False,indent=2),encoding='utf-8')
    old=PROJECT/'revision_learning_extension/code/complete_supplementary_tables.py'
    old.write_text('"""Compatibility entry; see the project workflow."""\nfrom pathlib import Path\nimport sys\nsys.path.insert(0,str(Path(__file__).resolve().parents[2]))\nfrom experiments.scripts.workflows.additional_tables import main\nif __name__=="__main__":main()\n',encoding='utf-8')
    print('Resource, trajectory and precision calculations split by function.')

if __name__=='__main__':main()
