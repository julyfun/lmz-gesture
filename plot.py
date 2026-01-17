import os
import json
import glob
import matplotlib.pyplot as plt

json_files = glob.glob('*.json')
if not json_files:
    print('No JSON files found in current directory')
    exit(1)

plt.figure(figsize=(12, 8))
for json_file in sorted(json_files):
    with open(json_file, 'r') as f:
        data = json.load(f)
    if not data:
        continue
    epochs, accs = zip(*data)
    label = os.path.splitext(json_file)[0]
    plt.plot(epochs, accs, marker='o', linestyle='-', linewidth=2, markersize=6, label=label)

plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Test Accuracy (%)', fontsize=12)
plt.title('Test Accuracy vs Epoch Comparison', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.ylim([0, 100])
plt.legend(loc='best', fontsize=10)
plt.tight_layout()
plt.savefig('comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'Comparison plot saved to comparison.png')
