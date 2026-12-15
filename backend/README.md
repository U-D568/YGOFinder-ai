# backend

카드 일러스트의 임베딩으로 카드를 찾아 주는 API입니다(FastAPI).

```
임베딩 → ChromaDB에서 가까운 벡터들의 konami_id와 유사도 → MySQL에서 카드와 텍스트 조회
```

## API

### `POST /cards/search`

```json
{ "embedding": [0.012, -0.034, ...], "limit": 3 }
```

`embedding`은 숫자 256개입니다. `limit`(1~10, 생략하면 3)개의 후보를 가까운 순서로 반환합니다.

```json
{
  "results": [
    {
      "similarity": 0.993,
      "card": {
        "id": 46986420, "konami_id": 4041,
        "type": "Normal Monster", "frame_type": "normal", "race": "Spellcaster", "archetype": "Dark Magician",
        "attribute": "DARK", "level": 7, "atk": 2500, "def": 2100, "link_value": null, "pendulum_scale": null,
        "texts": [
          { "lang": "ko", "name": "블랙 매지션", "effect": "...", "pendulum_effect": null }
        ]
      }
    }
  ]
}
```

`similarity`는 일러스트 임베딩의 cosine 유사도입니다(1이면 같음). 확률이 아니어서 후보들의 합이 1이 되지 않습니다.
같은 일러스트는 0.7~1.0, 관계없는 이미지는 0.5 안팎이 나옵니다.

| 상태 코드 | 의미 |
|---|---|
| 200 | 검색함. 저장된 벡터가 없으면 `results`가 비어 있음 |
| 422 | 임베딩이 숫자 256개가 아니거나 `limit`이 범위를 벗어남 |

가장 가까운 카드를 항상 반환하므로, 카드가 아닌 이미지의 임베딩을 보내도 결과가 나옵니다. 유사도로 판단합니다.

## 실행

`synchronizer`와 `embedder`를 먼저 실행해 데이터를 채워야 합니다. `CHROMA_COLLECTION`이 없으면 서버가 시작되지 않습니다.

```powershell
wsl docker compose up -d --build backend    # deploy/에서 실행
```

API 문서는 http://127.0.0.1:8080/docs 에서 볼 수 있습니다.

직접 실행할 때는 `.env.example`을 참고해 `.env`에 값을 추가하고 이 폴더에서 실행합니다.

```powershell
uvicorn main:app --reload --port 8080
```

## 구조

| 파일 | 역할 |
|---|---|
| `main.py` | 연결 생성, API 경로 |
| `schemas.py` | 요청과 응답 형식 |
| `service.py` | 검색 순서 |
| `repository.py` | ChromaDB, MySQL 조회 |
| `db/` | 이전 코드. `ai/`의 스크립트가 아직 사용하며 API와는 무관 |

테이블 모델은 공용 패키지 [card_db](../database/README.md)를 사용합니다.
