"""Reports whether Windows CPU/CUDA training and optional modules can run."""
import importlib,json,sys
modules={}
for name in ('cv2','numpy','torch','ultralytics','deep_sort_realtime','mediapipe'):
    try:
        m=importlib.import_module(name)
        modules[name]={'installed':True,'version':getattr(m,'__version__','not published')}
    except Exception as exc:
        modules[name]={'installed':False,'error':str(exc)}
try:
    import torch
    cuda={'available':bool(torch.cuda.is_available()),'torch_cuda_build':str(torch.version.cuda),
          'device_count':torch.cuda.device_count()}
except Exception:cuda=None
print(json.dumps({'python':sys.version.split()[0], 'modules':modules, 'cuda':cuda},indent=2))
if any(not value['installed'] for value in modules.values()):
    raise SystemExit(1)
