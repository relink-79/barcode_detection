"""ultralytics의 ExecuTorch 로더를 CUDA 백엔드 모델(.pte + .ptd)용으로 덧씌운다.

기본 로더는 load_program(pte)만 호출해서 외부 가중치(.ptd)를 못 읽는다.
모델 경로에 'et_cuda'가 들어 있으면 bench_yolo.py / sustained.py가 이 모듈을 import한다.
"""
from pathlib import Path

from ultralytics.nn.backends import executorch as eb
from ultralytics.utils.checks import check_executorch_requirements


def load_model(self, weight):
    check_executorch_requirements()
    from executorch.runtime import Runtime

    w = Path(weight)
    pte = next(w.rglob('*.pte'))
    ptd = next(w.rglob('*.ptd'), None)
    kw = {'data_path': str(ptd)} if ptd else {}
    self.model = Runtime.get().load_program(str(pte), **kw).load_method('forward')
    self.apply_metadata(self.read_metadata(w))


def forward(self, im):
    return self.model.execute([im.cpu().contiguous()])  # 델리게이트가 호스트↔GPU 복사를 처리


eb.ExecuTorchBackend.load_model = load_model
eb.ExecuTorchBackend.forward = forward
