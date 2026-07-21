"""
BlockShield — run_all.py
Runs the complete 5-step pipeline in sequence.

Use this AFTER downloading real datasets.
For first-time testing, run:  python run_demo.py

Run: python run_all.py
"""

import os
import sys
import subprocess
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STEPS = [
    ('Data Fusion',        'src/data_loader.py'),
    ('Feature Engineering','src/feature_engineer.py'),
    ('Model Training',     'src/model_trainer.py'),
    ('Blockchain Demo',    'src/blockchain.py'),
    ('Paper Figures',      'src/evaluator.py'),
]

print('=' * 58)
print(' BlockShield — Full Pipeline Runner')
print('=' * 58)
print()
print(' Estimated time on Mac M2: 2-3 hours')
print(' (most time is Step 3: model training)')
print()
input(' Press ENTER to start, or Ctrl+C to cancel...')

project_root = os.path.dirname(os.path.abspath(__file__))
t_total = time.time()

for i, (name, script) in enumerate(STEPS, 1):
    print()
    print(f'{"="*58}')
    print(f' STEP {i}/{len(STEPS)}: {name}')
    print(f'{"="*58}')
    t0 = time.time()

    result = subprocess.run(
        [sys.executable, script],
        cwd=project_root,
    )
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f'\n❌  Step {i} failed after {elapsed:.0f}s')
        print(f'   Fix the error shown above, then re-run from this step:')
        print(f'   python {script}')
        sys.exit(1)

    print(f'\n✅  Step {i} done in {elapsed:.0f}s')

total = time.time() - t_total
print()
print('=' * 58)
print(f' ALL STEPS COMPLETE in {total/60:.0f} minutes')
print('=' * 58)
print()
print(' Paper figures: outputs/plots/*.png')
print(' Paper numbers: outputs/results.json')
print(' Trained model: outputs/models/blockshield_model.pkl')
print()
print(' Launch dashboard:')
print('   streamlit run src/dashboard.py')
