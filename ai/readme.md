# YGOFinder AI

덱 리스트 이미지에서 카드를 찾아내는 모델을 학습하는 모듈입니다.
세 가지 학습이 순서대로 이어지며, 최종 결과물은 **카드 위치 검출과 임베딩을 한 번에 하는 student 모델**입니다.

```
① detector     덱 이미지 → 카드 위치 (ultralytics YOLOv8n)          ─┐
                                                                     ├─▶ ③ distillation
② embedding    카드 일러스트 → 256차원 임베딩 (teacher)              ─┘     student = detector + 임베딩 head
                                                                            (①의 가중치로 초기화, ②의 임베딩을 정답으로 학습)
```

서비스에서는 student 모델이 Chrome 확장 프로그램(frontend)에서 실행되고, backend는 임베딩으로 벡터 검색만 합니다.
카드 인덱스(Chroma)는 **teacher 임베딩**으로 만들기 때문에, student는 teacher와 같은 임베딩 공간을 따라가도록 학습됩니다.

## 실행 방법

모든 명령은 **저장소 루트**(`YGOFinder-ai/`)에서 `python -m`으로 실행합니다. 코드가 `ai.` 접두어로 import하기 때문입니다.

```bash
pip install -r ai/requirements.txt
pip install -r ai/requirements-tf.txt        # distillation / legacy_tf를 쓸 때만 (TF는 Python 3.11 이하)

python -m ai.scripts.download_images         # 카드 일러스트 다운로드 (중단해도 이어받기 가능)

python -m ai.scripts.make_split              # train / valid / test CSV 생성 (이미지 다운로드 후)

python -m ai.tasks.detector.train            # ① detector
python -m ai.tasks.embedding.train           # ② embedding   (--help로 옵션 확인)
python -m ai.tasks.distillation.train        # ③ distillation
python -m ai.tasks.distillation.evaluate     #    student top-1 / top-5 정확도

python -m ai.scripts.predict -i deck.png -m ai/runs/distillation/best.pt
```

## 폴더 구조와 역할

```
ai/
├── paths.py          경로 상수 (datasets, weights, runs, .env)
├── .env              IMAGE_DOWNLOAD_URL 등 설정 (git 제외)
├── requirements.txt  PyTorch 기반 의존성
├── requirements-tf.txt  legacy TF 의존성
│
├── tasks/            실행 진입점: 학습 하나당 폴더 하나
├── models/           모델 정의
├── data/             데이터셋, 변환, 이미지 다운로드
├── losses/           손실 함수
├── engine/           학습 공통 부품 (mining, scheduler, logger)
├── inference/        추론과 후처리
├── scripts/          학습이 아닌 단발성 작업
├── legacy_tf/        TensorFlow 코드 (삭제 예정)
│
├── datasets/         학습 데이터 (CSV만 git 추적)
├── weights/          입력으로 쓰는 사전학습/참조 가중치
└── runs/             학습 결과 (git 제외)
```

### `tasks/` — 실행 진입점

학습 하나당 폴더 하나이며, `train.py`(학습)와 `evaluate.py`(평가)를 둡니다.
여기에는 부품을 **조립하는 코드만** 두고, 재사용할 로직은 아래 폴더로 뺍니다.

| 파일 | 역할 |
|---|---|
| `detector/train.py` | ultralytics YOLOv8n으로 카드 검출기 학습. 결과는 `runs/detector/` |
| `embedding/train.py` | teacher 임베딩 모델 학습 (contrastive loss + hard negative mining). 결과는 `runs/embedding/` |
| `distillation/train.py` | teacher 임베딩을 student `Detector`로 증류. 결과는 `runs/distillation/` |
| `distillation/evaluate.py` | 합성 덱 이미지에서 student의 top-1 / top-5 정확도 측정 |

### `models/` — 모델 정의

| 파일 | 역할 |
|---|---|
| `embedding.py` | `EmbeddingModel` (teacher): EfficientNetV2-B0(timm) → MLP(512→256) → L2 정규화. 입력은 0~1 RGB |
| `detector.py` | `Detector` (student): YOLOv8n 구조 + 임베딩 출력. 박스와 256차원 임베딩을 함께 출력 |
| `heads.py` | 임베딩 출력을 추가한 YOLO `Detect` head |

`from models import Detector`는 필요할 때만 ultralytics를 불러옵니다. 그래서 임베딩 학습은 ultralytics 없이도 돌아갑니다.

### `data/` — 데이터

| 경로 | 역할 |
|---|---|
| `datasets/embedding.py` | `EmbeddingDataset`: 카드 이미지에서 일러스트 영역을 잘라 `(이미지, 인덱스)` 반환 |
| `datasets/deck.py` | `DecklistDataset`: 카드 여러 장을 이어 붙여 합성 덱 이미지와 정답 박스 생성 (distillation용) |
| `transforms/embedding.py` | 임베딩 학습용 GPU augmentation (pixelate, 대비, 밝기, 이동) |
| `transforms/pixelate.py` | 축소 후 다시 확대해서 저해상도 카드를 흉내 내는 `RandomPixelate` |
| `transforms/deck.py` | 덱 합성용 numpy 변환 (pixelate, zoom, 정사각형 letterbox, 덱 이미지 합성) |
| `transforms/preprocess.py` | detector 입력 전처리 (HWC uint8 → CHW 0~1 텐서) |
| `download.py` | `download_card_image(card_id)`: `IMAGE_DOWNLOAD_URL`에서 카드 이미지를 받아 `datasets/images/{id}.jpg`에 저장. 파일이 이미 있으면 재사용 |
| `io.py` | 이미지 읽기(`ImageLoader`), 파일 이름 처리 등 공용 함수 |

### `losses/` — 손실 함수

| 파일 | 역할 |
|---|---|
| `embedding.py` | cosine distance, contrastive loss, triplet loss |
| `detection.py` | `v8DetectionLoss`: YOLO 박스·분류 손실에 임베딩 증류 손실을 더한 student 학습 손실 |
| `distillation.py` | `kd_loss`(teacher 임베딩과의 거리), `rkd_loss`(임베딩 사이 관계 보존) |
| `assigner.py` | `TaskAlignedAssigner`: 예측 anchor와 정답 박스를 짝짓는 YOLOv8 방식 |

### `engine/` — 학습 공통 부품

| 파일 | 역할 |
|---|---|
| `mining.py` | `EmbeddingMatrix`: 전체 카드 임베딩을 들고 있다가 hard / random negative를 골라줌 |
| `scheduler.py` | `warmup_cosine_scheduler`: 선형 warmup 후 cosine decay (step 단위) |
| `logger.py` | `TrainLogger`: 실행한 폴더에 `train_<시각>.log` 파일 기록 |
| `grad_norm.py` | 여러 손실의 가중치를 자동 조절하는 GradNorm (현재 사용하지 않음) |

### `inference/` — 추론

| 파일 | 역할 |
|---|---|
| `predictor.py` | `Predictor`: 덱 이미지 → 카드 박스와 임베딩. DB에 접근하지 않음 |
| `postprocess.py` | NMS 등 YOLO 출력 후처리 |
| `result.py` | `DetectionResult`: 박스, 임베딩, 카드 이름을 담고 결과 이미지를 저장 |

### `scripts/` — 단발성 작업

| 파일 | 역할 |
|---|---|
| `download_images.py` | `CARD_LIST_URL`의 전체 카드 일러스트를 `datasets/images/`에 저장. 이미 받은 파일은 건너뜀 |
| `make_split.py` | 학습 가능한 카드를 골라 `train.csv` / `valid.csv` / `test.csv`로 7:2:1 분할 |
| `predict.py` | 이미지 한 장에서 카드를 찾아 Chroma에서 검색하고 결과 이미지 저장 (데모용) |

### `legacy_tf/` — TensorFlow 코드 (삭제 예정)

예전 TF 버전 teacher와 관련 코드입니다. **distillation이 아직 TF teacher(`weights/tf_embedding/best.h5`)를 쓰기 때문에** 남겨두었습니다.
PyTorch teacher(`tasks/embedding`)로 다시 학습한 뒤 distillation의 teacher를 바꾸면 폴더째 삭제합니다.

| 파일 | 역할 |
|---|---|
| `models.py` / `dataset.py` / `augmentation.py` / `random_pixelate.py` / `preprocess.py` / `losses.py` / `mining.py` | TF 버전 모델, 데이터, 손실 |
| `evaluate_embedding.py` | TF teacher 정확도 측정 |
| `convert_tflite.py` | TF 모델을 TFLite로 변환 (현재 동작하지 않음: 없는 메서드와 경로를 사용) |

### 데이터와 결과물 폴더

| 경로 | 내용 | git |
|---|---|---|
| `datasets/*.csv` | 카드 목록(`card_data.csv`)과 train/valid/test 분할 | 추적 |
| `datasets/images/` | crop된 일러스트 (`data/download.py`로 받음) | 제외 |
| `datasets/card_images_small/` | crop 전 카드 전체 이미지 (현재 데이터셋이 사용) | 제외 |
| `datasets/detector_dataset/` | detector 학습용 YOLO 형식 데이터 (`data.yaml`) | 제외 |
| `weights/yolov8n_detector.pt` | 사전학습된 detector | 추적 |
| `weights/tf_embedding/` | TF teacher 가중치 (`best.h5`, `last.h5`) | 추적 |
| `weights/student_init.pt` | distillation student의 초기 가중치 (예전 `save/best.pt` 위치) | — |
| `runs/{detector,embedding,distillation}/` | 학습 결과 `best.pt`, `last.pt` | 제외 |

## 규칙

- **경로는 `ai/paths.py` 상수를 씁니다.** 상대 경로(`"datasets/..."`)를 쓰면 실행 위치에 따라 깨집니다.
- **ai는 backend 코드를 import하지 않는 것이 목표입니다.** 지금은 `tasks/distillation/evaluate.py`와 `scripts/predict.py`만 예외로 `backend.db`를 씁니다(아래 TODO).
- 새 학습을 추가할 때는 `tasks/<이름>/train.py`를 만들고, 재사용할 부품은 `models/`, `data/`, `losses/`, `engine/`에 둡니다.

## 예정 작업 (TODO)

- [ ] `configs/`: 하이퍼파라미터를 YAML로 분리 (`detector.yaml`, `embedding.yaml`, `distillation.yaml`)
- [ ] `scripts/export_onnx.py`: student를 ONNX로 변환 (확장 프로그램용). onnxruntime 결과가 PyTorch와 같은지 검증
- [ ] `scripts/build_index.py`: teacher로 카드 임베딩을 만들어 `release/{model_version}/`에 `manifest.json`과 함께 저장. backend가 이 파일을 Chroma에 적재
- [ ] `evaluate.py`와 `predict.py`에서 `backend.db` 의존 제거 (위 인덱스 파일로 검색)
- [ ] `tasks/embedding/evaluate.py`: PyTorch teacher 정확도 측정
- [ ] distillation teacher를 PyTorch 모델로 교체한 뒤 `legacy_tf/` 삭제
- [ ] 데이터셋을 crop된 이미지(`datasets/images/`)로 전환하고 crop 좌표 로직 제거
- [ ] `tests/`: 전처리 일치, ONNX와 PyTorch 결과 일치 테스트
- [ ] `DecklistDataset`: `ImageLoader`가 스레드가 끝난 순서대로 이미지를 돌려줘서 `is_pendulum`과 순서가 어긋나는 버그 수정
