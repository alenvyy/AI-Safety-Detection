import os

folder = 'dataset-tired/train/labels'  # ubah sesuai folder kamu
mapping = {0: 11, 1: 12}  # ganti sesuai urutan class baru

for file in os.listdir(folder):
    if file.endswith('.txt'):
        path = os.path.join(folder, file)
        with open(path, 'r') as f:
            lines = f.readlines()
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            cid = int(parts[0])
            parts[0] = str(mapping[cid])
            new_lines.append(' '.join(parts) + '\n')
        with open(path, 'w') as f:
            f.writelines(new_lines)
