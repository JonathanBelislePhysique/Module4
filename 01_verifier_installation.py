"""Vérifie que PyTorch, CUDA et Ultralytics sont bien installés."""
import sys

import torch
import ultralytics

print(f'Python      : {sys.version.split()[0]}')
print(f'PyTorch     : {torch.__version__}')          # ex. 2.15.0+cu132 (GPU) ou 2.15.0+cpu
print(f'Ultralytics : {ultralytics.__version__}')

if torch.cuda.is_available():
    print(f'CUDA (PyTorch) : {torch.version.cuda}')
    print(f'Nombre de GPU  : {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'  GPU {i} : {props.name} ({props.total_memory / 1024 ** 3:.1f} Go)')

    # Petit calcul sur le GPU pour confirmer que tout fonctionne
    a = torch.rand(1000, 1000, device='cuda')
    b = a @ a
    print(f'Calcul sur le GPU réussi : {b.device}')
else:
    print('CUDA non disponible : les calculs se feront sur le CPU.')
    if '+cpu' in torch.__version__ or sys.platform == 'win32':
        print("Vérifiez que PyTorch a été installé avec l'index CUDA (voir les notes).")

# Résumé complet de l'environnement fourni par Ultralytics
ultralytics.checks()
