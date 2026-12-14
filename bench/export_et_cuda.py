#!/usr/bin/env python3
"""ultralytics 모델을 ExecuTorch CUDA 백엔드(.pte + .ptd)로 내보낸다.

사용: venv-lab/bin/python export_et_cuda.py engines/yolon_480_2.pt 480 [noautotune] [lowmem]
출력: engines/<이름>_et_cuda/{model.pte, aoti_cuda_blob.ptd, metadata.yaml}

ultralytics의 모델 준비(fuse, 헤드 설정)를 그대로 쓰고, XNNPACK 변환 단계만 CUDA 변환으로 바꿔 끼운다.
"""
import os
import shutil
import sys
from pathlib import Path

# 인덕터 캐시가 RAM(tmpfs)에 잡히지 않게 디스크로 (메모리 7.3GiB)
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(Path(__file__).parent / 'inductor-cache'))

import torch
import ultralytics.utils.export.executorch as ue
from ultralytics import RTDETR, YOLO


def cuda_export(model, im, output_dir, metadata=None, prefix='', calibration_dataset=None):
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
    from executorch.extension.export_util.utils import save_pte_program
    from ultralytics.utils import YAML

    name = 'model'
    out = Path(str(output_dir).replace('_executorch_model', '_et_cuda')).resolve()
    model, im = model.cuda(), im.cuda()
    print('torch.export ...', flush=True)
    ep = torch.export.export(model, (im,))
    print('CUDA 파티셔닝/AOTInductor 컴파일 ...', flush=True)
    from executorch.exir.backend.compile_spec_schema import CompileSpec
    specs = [CudaBackend.generate_method_name_compile_spec(name)]
    if 'noautotune' in sys.argv[3:]:  # Triton max_autotune 끄기: 메모리·시간 절약 (8GB 보드에서 OOM 회피)
        specs.append(CompileSpec('max_autotune', b'OFF'))
    if 'lowmem' in sys.argv[3:]:
        specs.append(CompileSpec('low_memory_mode', b'ON'))
    part = CudaPartitioner(specs)
    prog = to_edge_transform_and_lower(
        ep, partitioner=[part],
        compile_config=EdgeCompileConfig(_check_ir_validity=False, _skip_dim_order=True),
    ).to_executorch()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    save_pte_program(prog, name, str(out))
    if metadata is not None:
        YAML.save(out / 'metadata.yaml', metadata)
    return str(out)


ue.torch2executorch = cuda_export
pt, imgsz = sys.argv[1], int(sys.argv[2])
Net = RTDETR if 'rtdetr' in pt.lower() else YOLO  # RT-DETR 은 전용 클래스로 열어야 한다
print('EXPORTED:', Net(pt).export(format='executorch', imgsz=imgsz, device='cpu'))
